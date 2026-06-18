"""TrafficStream - live traffic-camera vehicle detection (smooth, freeze-proof).

Rewritten so it can NEVER freeze the machine AND so the video plays at real time
even when the live HLS feed is spotty. The original handed the live HLS URL to a
grabber that kept only the newest decoded frame; because OpenCV's FFmpeg backend
delivers HLS in bursts (measured: ~6.7s of video decoded in 0.1s, ~55x realtime,
then a stall until the next segment), the picture fast-forwarded through a segment
and then froze -- "way quicker than real time, then stops for 3-4s, then super
fast again."

Smoothness / pacing design:
  * Math-library threads (OMP/MKL/OpenBLAS/NumExpr) are capped BEFORE torch is
    imported, and again via torch.set_num_threads / cv2.setNumThreads at runtime.
    We always reserve at least one core for the OS/UI.
  * A background grabber thread reads frames as fast as FFmpeg delivers them and
    pushes each one -- tagged with its presentation timestamp (PTS) and JPEG-
    encoded to keep memory bounded at any resolution -- into a jitter buffer
    (PacedCamera).
  * A wall-clock presentation clock (PlayoutClock) starts playback a fixed
    --latency behind the live edge and hands the display loop "the frame due now",
    so content advances at 1x regardless of bursty delivery. A short network
    hiccup is absorbed by the buffer; a long outage resyncs to the live edge with
    a single jump-cut instead of fast-forwarding through the backlog.
  * Inference is decoupled from display: it is throttled (--vid-stride / --max-fps)
    and the most recent detections are CACHED as box geometry and re-drawn on every
    displayed frame, so the window stays fluid even when the model is slow.

Startup note: OpenCV/FFmpeg opens these HLS feeds behind the live edge and floods
~20s of buffered backlog over the first ~20-30s (measured ~1.4-2x realtime) before
settling to exactly 1x. During that window the viewer skips forward a few times to
stay near live (correct for a live monitor); after it, playback is smooth 1x and
stays ~--latency behind live. Raise --resync-threshold for fewer/larger skips.

Model:
  * Default 'yolo26x.pt' (extra-large, most accurate) -- ideal on a CUDA GPU.
    On CPU-only machines pass --model yolo26n.pt (nano) to stay smooth.
  * Other options: 'yolo26m.pt', 'yolo26n.pt', or 'yolo11n.pt' if your installed
    ultralytics predates YOLO26.

Tuning hints (printed at startup):
  * Too far behind live? Lower --latency.  Choppy network? Raise it.
  * Still heavy?  Lower --imgsz (e.g. 320), raise --vid-stride, set --max-fps 10.
  * GPU is auto-detected (half precision auto-enables); the resolved device name
    is printed at startup so you can confirm it.
"""

import argparse
import os
import time
from collections import Counter, deque

# Cap math-library threads BEFORE numpy/torch import so a weak CPU keeps headroom.
# Leaving at least one core for the OS/UI is the primary anti-freeze guard.
_TOTAL = os.cpu_count() or 2
_SAFE = max(1, _TOTAL - 1)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
	os.environ.setdefault(_v, str(_SAFE))

import cv2
from threading import Thread, Lock

from check_cam_online import CheckCamOnline

# COCO class indices for the four vehicle types we identify.
CLASS_MAP = {1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus'}
VEHICLE_CLASSES = list(CLASS_MAP.keys())

# Default model -- weights auto-download on first run.
#   'yolo26x.pt'  extra-large (default, most accurate; great on a GPU)
#   'yolo26m.pt'  medium      (balanced)
#   'yolo26n.pt'  nano        (fastest; use this on CPU-only machines)
#   'yolo11n.pt'  fallback if your ultralytics predates YOLO26
DEFAULT_MODEL = 'yolo26x.pt'

SITE_URL = "https://trafficvid.lexingtonky.gov/publicmap/"

CONF_THRES = 0.50

# Buffered frames are JPEG-encoded so memory stays bounded regardless of stream
# resolution (raw 1920x2560 BGR is ~15 MB/frame; a few seconds would be gigabytes).
_JPEG_QUALITY = 85
# Tolerances for the presentation-timestamp (PTS) clock, in milliseconds.
_PTS_BACK_TOL_MS = 50.0      # tolerate tiny backward PTS jitter (clamp forward)
_PTS_GAP_TOL_MS = 10000.0    # a jump bigger than this => treat as a stream reset


class PlayoutClock:
	"""Wall-clock presentation clock for real-time playout.

	Playback is pinned a fixed `latency` behind the live edge and advances at 1x:
	the frame whose timestamp is `playback_pts(now)` is the one due on screen at
	wall time `now`. Anchoring to the live edge (newest buffered PTS) means a burst
	of buffered frames just fills the buffer -- it never fast-forwards the picture,
	because frames newer than the playback point are withheld until their time. If
	we drift more than `resync` seconds behind live (a long outage / a burst we
	can't absorb), we re-anchor to live with a single jump-cut.
	"""

	def __init__(self, latency_s, resync_s):
		self.latency_ms = max(0.0, latency_s) * 1000.0
		self.resync_ms = resync_s * 1000.0
		self.wall0 = None
		self.pts0 = None
		self.generation = -1

	@property
	def anchored(self):
		return self.wall0 is not None

	def anchor_to_live(self, newest_pts_ms, now, generation):
		"""Start playback `latency` behind the live edge, playing forward at 1x."""
		self.pts0 = newest_pts_ms - self.latency_ms
		self.wall0 = now
		self.generation = generation

	def playback_pts(self, now):
		"""Content timestamp (ms) that should be on screen at wall time `now`."""
		return self.pts0 + (now - self.wall0) * 1000.0

	def lag_ms(self, newest_pts_ms, now):
		"""How far (ms) playback currently trails the live edge."""
		return newest_pts_ms - self.playback_pts(now)


class PacedCamera:
	"""Background capture that buffers timestamped frames for real-time playout.

	The grabber thread reads frames as fast as FFmpeg delivers them (HLS arrives
	in bursts), JPEG-encodes them, and pushes (pts_ms, seq, jpeg) into a bounded
	jitter buffer. The consumer pulls "the frame due now" via next_frame(), driven
	by a PlayoutClock, so the displayed video advances at wall-clock speed instead
	of at decode speed.

	This replaces the old "keep only the newest frame" grabber, which decimated
	frames but never paced them -- that caused playback to fast-forward through a
	freshly decoded segment and then freeze until the next one arrived.

	Decode stays on the CPU (trivial for one low-res stream); the GPU is used for
	YOLO inference only. Handles dropped/None reads and reconnects a dead stream.
	"""

	def __init__(self, source, buffer_cap_s=11.0, clock_mode='auto'):
		self.source = source
		self.buffer_cap_s = max(1.0, buffer_cap_s)
		# 'auto' tries real PTS and silently falls back per-frame if unavailable.
		self.clock_mode = 'pts' if clock_mode == 'auto' else clock_mode
		self.lock = Lock()
		self.buf = deque()          # (pts_ms, seq, jpeg_bytes), oldest on the left
		self.seq = 0
		self.ok = False
		self.running = True
		self.generation = 0
		self.nominal_fps = 30.0
		# Private to the grabber thread (no lock needed):
		self._epoch = 0.0           # exposed_pts = _epoch + raw_pts
		self._exposed = 0.0         # last exposed (monotonic) pts
		self._last_raw = None       # last raw CAP_PROP_POS_MSEC
		self.capture = self._open()
		self.thread = Thread(target=self._update, daemon=True)
		self.thread.start()

	def _open(self):
		cap = cv2.VideoCapture(self.source)
		try:
			# Keep the internal buffer tiny; not honored by the FFmpeg HLS backend,
			# but harmless. Our jitter buffer is what actually paces playback.
			cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
		except Exception:
			pass
		fps = 0.0
		try:
			fps = float(cap.get(cv2.CAP_PROP_FPS))
		except Exception:
			fps = 0.0
		self.nominal_fps = fps if 1.0 <= fps <= 120.0 else 30.0
		return cap

	def _next_pts(self, cap):
		"""Monotonic presentation timestamp (ms) for the frame just read.

		Uses the container PTS (CAP_PROP_POS_MSEC) when usable -- measured reliable
		on these feeds (it just reads 0 on the very first frame). Otherwise, or for
		--clock fps/legacy, synthesizes one from the nominal frame rate. A private
		epoch keeps timestamps monotonic across small backward jitter and stream
		resets (which restart POS_MSEC near zero).
		"""
		step = 1000.0 / self.nominal_fps
		if self.clock_mode in ('fps', 'legacy'):
			self._exposed += step
			return self._exposed
		try:
			raw = float(cap.get(cv2.CAP_PROP_POS_MSEC))
		except Exception:
			raw = 0.0
		if not (raw > 0.0):  # 0, negative, or NaN -> synthesize this one
			self._exposed += step
			return self._exposed
		if self._last_raw is not None:
			delta = raw - self._last_raw
			if delta < -_PTS_BACK_TOL_MS or delta > _PTS_GAP_TOL_MS:
				# Stream reset / discontinuity: re-base onto our own clock.
				self._epoch = (self._exposed + step) - raw
		self._last_raw = raw
		candidate = self._epoch + raw
		if candidate <= self._exposed:
			candidate = self._exposed + step  # enforce strict monotonicity
		self._exposed = candidate
		return candidate

	def _encode(self, frame):
		try:
			ok, enc = cv2.imencode('.jpg', frame,
			                       [int(cv2.IMWRITE_JPEG_QUALITY), _JPEG_QUALITY])
			if ok:
				return enc
		except Exception:
			pass
		return frame  # fallback: store raw (still correct, just heavier)

	def _decode(self, item):
		if item is None:
			return None
		if getattr(item, 'ndim', 0) == 3:   # stored raw (encode fallback)
			return item.copy()
		return cv2.imdecode(item, cv2.IMREAD_COLOR)

	def _update(self):
		fails = 0
		while self.running:
			cap = self.capture
			if cap is None or not cap.isOpened():
				self._reconnect()
				fails = 0
				continue
			ok, frame = cap.read()
			if not ok or frame is None:
				fails += 1
				# A few misses are normal on HLS; many means the stream died.
				if fails >= 30:
					self._reconnect()
					fails = 0
				else:
					time.sleep(0.05)
				continue
			fails = 0
			pts = self._next_pts(cap)
			enc = self._encode(frame)
			cap_frames = max(8, int(self.buffer_cap_s * self.nominal_fps))
			with self.lock:
				self.buf.append((pts, self.seq, enc))
				self.seq += 1
				self.ok = True
				# Bound memory: drop oldest beyond the hard cap. The consumer only
				# needs the most recent ~latency seconds; older frames are surplus.
				while len(self.buf) > cap_frames:
					self.buf.popleft()
			# Tiny yield so this grabber never pins a core by itself.
			time.sleep(0.001)

	def _reconnect(self):
		if not self.running:
			return
		print("Stream stalled - attempting to reconnect...")
		try:
			if self.capture is not None:
				self.capture.release()
		except Exception:
			pass
		with self.lock:
			self.ok = False
			self.buf.clear()
			self.generation += 1
		# Reset the grabber's private PTS state for the fresh connection.
		self._epoch = 0.0
		self._exposed = 0.0
		self._last_raw = None
		time.sleep(1.0)
		self.capture = self._open()

	def next_frame(self, clock, now):
		"""Select the frame to display at wall time `now`, pacing to `clock`.

		Returns (status, seq, frame) where frame is a freshly decoded BGR image:
		  'DUE'   -> a fresh frame whose scheduled time has arrived
		  'WAIT'  -> frames buffered but none due yet (hold the last frame)
		  'EMPTY' -> buffer underflow / not yet connected
		May (re)anchor `clock` on the first frame, on reconnect, or after drifting
		too far behind live. Thread-safe; selection happens under the lock and the
		JPEG decode happens outside it so the grabber is never blocked on decode.
		"""
		enc = None
		seq = None
		with self.lock:
			if not self.ok or not self.buf:
				return ('EMPTY', None, None)

			# --clock legacy: no pacing -- behave like the old "newest frame" loop.
			if self.clock_mode == 'legacy':
				_pts, seq, enc = self.buf[-1]
				self.buf.clear()
				return ('DUE', seq, self._decode(enc))

			gen = self.generation
			newest_pts = self.buf[-1][0]
			if not clock.anchored or clock.generation != gen:
				# First frame, or a reconnect: pin playback `latency` behind live.
				clock.anchor_to_live(newest_pts, now, gen)
			elif clock.lag_ms(newest_pts, now) > clock.resync_ms:
				# Drifted too far behind the live edge (long outage, or a burst the
				# buffer can't absorb): jump to live with a single cut.
				clock.anchor_to_live(newest_pts, now, gen)

			# Show the frame whose scheduled time has arrived; discard older due
			# frames. Frames newer than the playback point stay buffered, so we
			# never display a frame before its time (no fast-forward) and never
			# block (smooth UI).
			target = clock.playback_pts(now)
			chosen = None
			while self.buf and self.buf[0][0] <= target:
				chosen = self.buf.popleft()
			if chosen is None:
				return ('WAIT', None, None)
			_pts, seq, enc = chosen

		return ('DUE', seq, self._decode(enc))

	def has_frame(self):
		with self.lock:
			return self.ok and len(self.buf) > 0

	def peek_latest(self):
		"""Newest buffered frame (decoded) for display during pre-buffer / stalls."""
		with self.lock:
			enc = self.buf[-1][2] if self.buf else None
		return self._decode(enc)

	def release(self):
		self.running = False
		try:
			self.thread.join(timeout=1.0)
		except Exception:
			pass
		try:
			if self.capture is not None:
				self.capture.release()
		except Exception:
			pass


def pick_camera(query):
	"""Return the camera dict matching `query` (substring of its description)."""
	cams = CheckCamOnline(SITE_URL).cameras_info
	if query is None:
		return cams[0]
	matches = [c for c in cams if query.lower() in c['description'].lower()]
	if not matches:
		print(f"No camera matches '{query}'. Use --list to see options.")
		return None
	if len(matches) > 1:
		print(f"{len(matches)} cameras match '{query}', using: {matches[0]['description']}")
	return matches[0]


def list_cameras():
	for cam in CheckCamOnline(SITE_URL).cameras_info:
		print(cam['description'])


def select_device(requested):
	"""Resolve --device into (device_str, use_half). Half precision only on GPU."""
	try:
		import torch
	except Exception:
		return ('cpu', False)

	if requested is not None and str(requested).lower() != 'auto':
		dev = str(requested)
		is_gpu = not dev.startswith('cpu')
		# Explicit GPU request that can't be honored: fail loud rather than
		# silently crawling on the CPU (the "is it really using my GPU?" trap).
		if is_gpu and not torch.cuda.is_available():
			raise SystemExit(
				f"Requested GPU device '{dev}' but CUDA is unavailable. Install a "
				f"CUDA build of PyTorch, or pass --device cpu (or --device auto).")
		return (dev, is_gpu)

	if torch.cuda.is_available():
		return ('0', True)
	return ('cpu', False)


def gpu_label(device):
	"""Human-readable CUDA device name + VRAM, e.g. 'cuda:0 NVIDIA ... (12.0 GB)'."""
	try:
		import torch
		tail = str(device).split(':')[-1]
		idx = int(tail) if tail.isdigit() else 0
		name = torch.cuda.get_device_name(idx)
		vram = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
		return f"cuda:{idx} {name} ({vram:.1f} GB)"
	except Exception:
		return str(device)


def draw_overlay(frame, counts, total, disp_fps, infer_ms, device, model_name):
	lines = [f"Total vehicles: {total}"]
	lines += [f"  {label}: {counts.get(label, 0)}" for label in CLASS_MAP.values()]
	lines.append(f"FPS: {disp_fps:4.1f}   infer: {infer_ms:5.1f} ms   [{device}]")
	lines.append(f"model: {model_name}")
	for i, text in enumerate(lines):
		y = 30 + i * 28
		cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
		cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 1, cv2.LINE_AA)
	return frame


def stream(source, title, args):
	"""Run live YOLO detection on `source` and display annotated frames."""
	from ultralytics import YOLO

	# Cap PyTorch / OpenCV intra-op threads so inference can't starve the OS/UI.
	try:
		import torch
		torch.set_num_threads(_SAFE)
	except Exception:
		pass
	try:
		cv2.setNumThreads(_SAFE)
	except Exception:
		pass

	device, use_half = select_device(args.device)
	dev_label = gpu_label(device) if use_half else device

	print("\n=== TrafficStream ===")
	print(f"Camera : {title}")
	print(f"Model  : {args.model}   imgsz={args.imgsz}   conf={CONF_THRES}")
	print(f"Device : {dev_label}   half={use_half}")
	print(f"Threads: capped at {_SAFE}/{_TOTAL} cores (OS/UI headroom reserved)")
	print(f"Pacing : latency={args.latency:.1f}s behind live   resync@{args.resync:.1f}s   clock={args.clock}")
	print(f"vid_stride={args.vid_stride}   max_fps={args.max_fps or 'uncapped'}")
	print("Tuning : too far behind live -> lower --latency; choppy network -> raise it.")
	print("         If heavy -> lower --imgsz (e.g. 320), raise --vid-stride, --max-fps 10.")
	print("         Press 'q' in the window to quit.\n")

	model = YOLO(args.model)

	# Warm up the GPU so the first real frame doesn't hitch on lazy CUDA/cuDNN
	# init, and prove the model actually lands on the GPU.
	if use_half:
		try:
			import torch
			import numpy as np
			# Autotune conv kernels for the fixed inference size (imgsz is constant).
			torch.backends.cudnn.benchmark = True
			_warm = np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8)
			model.predict(source=_warm, imgsz=args.imgsz, conf=CONF_THRES,
			              classes=VEHICLE_CLASSES, max_det=args.max_det,
			              device=device, half=use_half, verbose=False)
			torch.cuda.synchronize()
			print("GPU warmup complete.\n")
		except Exception as e:
			print(f"(GPU warmup skipped: {e})\n")

	window = f"TrafficStream - {title} (press q to quit)"
	cv2.namedWindow(window, cv2.WINDOW_NORMAL)

	cam = PacedCamera(source, buffer_cap_s=args.buffer_cap, clock_mode=args.clock)
	clock = PlayoutClock(args.latency, args.resync)

	# Warm up: wait briefly for the first frame so we don't show a blank window.
	t0 = time.time()
	got = False
	while time.time() - t0 < 10.0:
		if cam.has_frame():
			got = True
			break
		time.sleep(0.1)
	if not got:
		print("Could not get a frame from the stream within 10s. Exiting.")
		cam.release()
		return

	min_period = (1.0 / args.max_fps) if args.max_fps else 0.0
	last_infer_seq = -1
	# Cached detection geometry, redrawn on every displayed frame so skipped
	# frames still show boxes (no flicker) without re-running the model.
	cached_boxes = []   # list of ((x1, y1, x2, y2), label)
	cached_counts = Counter()
	cached_total = 0
	infer_count = 0
	infer_ms = 0.0
	disp_fps = 0.0
	last_t = time.time()
	prev_annotated = None

	try:
		while True:
			loop_start = time.time()
			status, seq, frame = cam.next_frame(clock, loop_start)
			if status != 'DUE' or frame is None:
				# Pre-buffering, a stall, or a reconnect: hold the last displayed
				# frame (or the freshest available one) and keep the UI alive. We
				# do NOT advance content here -- that's what stops the fast-forward.
				show = prev_annotated if prev_annotated is not None else cam.peek_latest()
				if show is not None:
					cv2.imshow(window, show)
				if cv2.waitKey(30) & 0xFF == ord('q'):
					break
				if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
					break
				continue

			# Throttle how often inference fires (every Nth displayed frame); the
			# display still shows every due frame with the latest cached boxes.
			infer_count += 1
			run_inference = (seq != last_infer_seq) and \
				(infer_count % max(1, args.vid_stride) == 0)

			if run_inference:
				t_inf = time.time()
				# Single-frame predict on one BGR ndarray -> list of Results.
				results = model.predict(
					source=frame,
					imgsz=args.imgsz,
					conf=CONF_THRES,
					classes=VEHICLE_CLASSES,
					max_det=args.max_det,
					device=device,
					half=use_half,
					verbose=False,
				)
				infer_ms = (time.time() - t_inf) * 1000.0
				last_infer_seq = seq
				boxes = results[0].boxes
				new_boxes = []
				new_counts = Counter()
				if boxes is not None and len(boxes) > 0:
					xyxy = boxes.xyxy.cpu().numpy()
					cls_ids = boxes.cls.int().tolist()
					confs = boxes.conf.cpu().numpy()
					for (x1, y1, x2, y2), c, cf in zip(xyxy, cls_ids, confs):
						label = CLASS_MAP.get(c)
						if label is None:
							continue
						new_boxes.append(((int(x1), int(y1), int(x2), int(y2)),
						                  f"{label} {cf:.2f}"))
						new_counts[label] += 1
				cached_boxes = new_boxes
				cached_counts = new_counts
				cached_total = len(new_boxes)

			# Draw cached detections on this due frame (no flicker on skips).
			annotated = frame  # already a freshly decoded private image
			for (x1, y1, x2, y2), label in cached_boxes:
				cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
				yt = max(0, y1 - 6)
				cv2.putText(annotated, label, (x1, yt), cv2.FONT_HERSHEY_SIMPLEX,
				            0.5, (0, 0, 0), 3, cv2.LINE_AA)
				cv2.putText(annotated, label, (x1, yt), cv2.FONT_HERSHEY_SIMPLEX,
				            0.5, (0, 255, 0), 1, cv2.LINE_AA)

			# Smooth the displayed FPS estimate (EMA).
			now = time.time()
			dt = now - last_t
			last_t = now
			if dt > 0:
				inst = 1.0 / dt
				disp_fps = inst if disp_fps == 0 else (disp_fps * 0.9 + inst * 0.1)

			draw_overlay(annotated, cached_counts, cached_total, disp_fps,
			             infer_ms, device, args.model)

			prev_annotated = annotated
			cv2.imshow(window, annotated)
			if cv2.waitKey(1) & 0xFF == ord('q'):
				break
			if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
				break

			# Throttle to --max-fps so the pipeline never burns the whole CPU.
			if min_period:
				spare = min_period - (time.time() - loop_start)
				if spare > 0:
					time.sleep(spare)
	finally:
		cam.release()
		cv2.destroyAllWindows()


if __name__ == '__main__':
	parser = argparse.ArgumentParser(
		description="Stream a Lexington traffic camera through YOLO (smooth, GPU-ready).")
	parser.add_argument('camera', nargs='?', help="Camera name (or part of it) to stream.")
	parser.add_argument('--url', help="Stream a direct HLS/RTSP/video URL instead of a named camera.")
	parser.add_argument('--list', action='store_true', help="List available cameras and exit.")

	# Performance flags.
	parser.add_argument('--model', default=DEFAULT_MODEL,
	                    help="Model weights. Default yolo26x.pt (extra-large, most "
	                         "accurate; ideal on a GPU). Use yolo26n.pt on CPU-only machines.")
	parser.add_argument('--imgsz', type=int, default=480,
	                    help="Inference image size (smaller = faster). Default 480.")
	parser.add_argument('--vid-stride', dest='vid_stride', type=int, default=2,
	                    help="Run inference every Nth displayed frame (display stays fresh). Default 2.")
	parser.add_argument('--max-det', dest='max_det', type=int, default=50,
	                    help="Max detections per frame (caps NMS/draw cost). Default 50.")
	parser.add_argument('--max-fps', dest='max_fps', type=float, default=15.0,
	                    help="Throttle the whole pipeline to this FPS (0 = uncapped). Default 15.")
	parser.add_argument('--device', default='auto',
	                    help="Compute device: 'auto' (GPU if available else CPU), 'cpu', '0', 'cuda:0'.")

	# Real-time pacing flags.
	parser.add_argument('--latency', type=float, default=3.0,
	                    help="Seconds to sit behind the live edge (the jitter-buffer depth). "
	                         "Larger rides through choppier networks. Default 3.0.")
	parser.add_argument('--resync-threshold', dest='resync', type=float, default=None,
	                    help="Jump to live with one cut if playback drifts this many seconds "
	                         "behind the live edge. Lower = stay closer to live but skip "
	                         "forward more often while catching up; higher = fewer skips, "
	                         "more lag. Default --latency + 4.0.")
	parser.add_argument('--buffer-cap', dest='buffer_cap', type=float, default=None,
	                    help="Hard cap on buffered seconds (memory bound). Default --latency + 8.0.")
	parser.add_argument('--clock', choices=['auto', 'pts', 'fps', 'legacy'], default='auto',
	                    help="Pacing clock source: auto/pts (timestamp-driven), fps (nominal "
	                         "frame rate), legacy (no pacing, old behavior). Default auto.")
	args = parser.parse_args()

	if args.max_fps is not None and args.max_fps <= 0:
		args.max_fps = 0.0

	# Resolve pacing defaults / guards.
	if args.latency < 0:
		args.latency = 0.0
	if args.resync is None:
		args.resync = args.latency + 4.0
	if args.resync <= args.latency:
		args.resync = args.latency + 1.0
		print(f"--resync-threshold must exceed --latency; using {args.resync:.1f}s.")
	if args.buffer_cap is None:
		args.buffer_cap = args.latency + 8.0

	if args.list:
		list_cameras()
	elif args.url:
		stream(args.url, args.url, args)
	else:
		cam = pick_camera(args.camera)
		if cam is not None:
			print("Streaming: " + cam['description'])
			stream(cam['hls'], cam['description'], args)
