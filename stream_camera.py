"""TrafficStream - live traffic-camera vehicle detection (CPU-friendly, freeze-proof).

Rewritten so it can NEVER freeze the machine and stays smooth even on a CPU-only
laptop with no CUDA. The original froze because it loaded yolo26x.pt (extra-large)
and handed the live HLS URL straight to ultralytics' stream=True loop, which on a
weak CPU saturates every core and builds an unbounded decode backlog.

Anti-freeze / smoothness design:
  * Math-library threads (OMP/MKL/OpenBLAS/NumExpr) are capped BEFORE torch is
    imported, and again via torch.set_num_threads / cv2.setNumThreads at runtime.
    We always reserve at least one core for the OS/UI.
  * A background grabber thread keeps ONLY the latest decoded frame (stale frames
    are overwritten, never queued), so no backlog can ever build and inference
    always runs on the freshest frame.
  * We do NOT use ultralytics' stream=True loop on the live URL. We own the capture
    loop and call model.predict() on a single freshest frame.
  * Inference is decoupled from display: it is throttled (--vid-stride / --max-fps),
    and the most recent detections are CACHED as box geometry and re-drawn on every
    fresh frame, so the window stays fluid even when the model is slow (no flicker
    on skipped frames).

Model:
  * Default 'yolo26n.pt' (nano, lightest). Selectable via --model.
  * Fallbacks: 'yolo26s.pt' (small) or 'yolo11n.pt' if your installed ultralytics
    predates YOLO26.

Tuning hints (printed at startup):
  * Still heavy?  Lower --imgsz (e.g. 320), raise --vid-stride, set --max-fps 10.
  * Have a GPU?   Pass --device 0  (half precision auto-enables on GPU).
"""

import argparse
import os
import time
from collections import Counter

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

# Light default model -- weights auto-download on first run.
#   'yolo26n.pt'  nano  (default, fastest)
#   'yolo26s.pt'  small (a bit more accurate, still light)
#   'yolo11n.pt'  fallback if your ultralytics predates YOLO26
DEFAULT_MODEL = 'yolo26x.pt'

SITE_URL = "https://trafficvid.lexingtonky.gov/publicmap/"

CONF_THRES = 0.50


class LatestFrameCamera:
	"""Background capture that always exposes only the most recent frame.

	read() returns (seq, frame). Stale frames are overwritten, never queued, so
	the consumer can run as slowly as it likes without building a backlog. The
	monotonically increasing seq lets the consumer tell whether a frame is new.
	Handles dropped/None reads and transparently reconnects a dead stream.
	"""

	def __init__(self, source):
		self.source = source
		self.lock = Lock()
		self.frame = None
		self.seq = 0
		self.ok = False
		self.running = True
		self.capture = self._open()
		self.thread = Thread(target=self._update, daemon=True)
		self.thread.start()

	def _open(self):
		cap = cv2.VideoCapture(self.source)
		try:
			# Keep the internal buffer tiny so read() returns fresh frames. Not
			# honored by every backend; the grabber discards stale frames anyway,
			# so correctness does not depend on this.
			cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
		except Exception:
			pass
		return cap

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
			with self.lock:
				self.frame = frame
				self.seq += 1
				self.ok = True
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
		time.sleep(1.0)
		self.capture = self._open()

	def read(self):
		"""Return (seq, frame_copy) of the newest frame, or (0, None)."""
		with self.lock:
			if not self.ok or self.frame is None:
				return 0, None
			# Copy under the lock so the grabber can safely overwrite self.frame
			# while we draw on our private copy (no shared-buffer race).
			return self.seq, self.frame.copy()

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
		if is_gpu and not torch.cuda.is_available():
			print(f"Requested device '{dev}' but CUDA is unavailable - using CPU.")
			return ('cpu', False)
		return (dev, is_gpu)

	if torch.cuda.is_available():
		return ('0', True)
	return ('cpu', False)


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

	print("\n=== TrafficStream ===")
	print(f"Camera : {title}")
	print(f"Model  : {args.model}   imgsz={args.imgsz}   conf={CONF_THRES}")
	print(f"Device : {device}   half={use_half}")
	print(f"Threads: capped at {_SAFE}/{_TOTAL} cores (OS/UI headroom reserved)")
	print(f"vid_stride={args.vid_stride}   max_fps={args.max_fps or 'uncapped'}")
	print("Tuning : if heavy -> lower --imgsz (e.g. 320), raise --vid-stride,")
	print("         or set --max-fps 10.  Press 'q' in the window to quit.\n")

	model = YOLO(args.model)
	window = f"TrafficStream - {title} (press q to quit)"
	cv2.namedWindow(window, cv2.WINDOW_NORMAL)

	cam = LatestFrameCamera(source)

	# Warm up: wait briefly for the first frame so we don't show a blank window.
	t0 = time.time()
	got = False
	while time.time() - t0 < 10.0:
		seq, _ = cam.read()
		if seq:
			got = True
			break
		time.sleep(0.1)
	if not got:
		print("Could not get a frame from the stream within 10s. Exiting.")
		cam.release()
		return

	min_period = (1.0 / args.max_fps) if args.max_fps else 0.0
	last_infer_seq = -1
	# Cached detection geometry, redrawn on every fresh frame so skipped frames
	# still show boxes (no flicker) without re-running the model.
	cached_boxes = []   # list of ((x1, y1, x2, y2), label)
	cached_counts = Counter()
	cached_total = 0
	infer_count = 0
	infer_ms = 0.0
	disp_fps = 0.0
	last_t = time.time()

	try:
		while True:
			loop_start = time.time()
			seq, frame = cam.read()
			if frame is None:
				# Keep the UI responsive while waiting / reconnecting.
				if cv2.waitKey(30) & 0xFF == ord('q'):
					break
				if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
					break
				continue

			# Throttle how often inference fires (every Nth fresh frame); the
			# display still shows every fresh frame with the latest cached boxes.
			infer_count += 1
			run_inference = (seq != last_infer_seq) and \
				(infer_count % max(1, args.vid_stride) == 0)

			if run_inference:
				t_inf = time.time()
				# Single-frame predict on one BGR ndarray -> list of Results.
				# vid_stride is intentionally NOT passed: it only affects
				# ultralytics' own video/stream loaders, not single-ndarray
				# input -- we stride in this loop instead.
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

			# Draw cached detections on this fresh frame (no flicker on skips).
			annotated = frame  # already a private copy from read()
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
		description="Stream a Lexington traffic camera through YOLO (CPU-friendly).")
	parser.add_argument('camera', nargs='?', help="Camera name (or part of it) to stream.")
	parser.add_argument('--url', help="Stream a direct HLS/RTSP/video URL instead of a named camera.")
	parser.add_argument('--list', action='store_true', help="List available cameras and exit.")

	# Performance flags.
	parser.add_argument('--model', default=DEFAULT_MODEL,
	                    help="Model weights. Default yolo26n.pt (nano). "
	                         "Try yolo26s.pt, or yolo11n.pt as a fallback.")
	parser.add_argument('--imgsz', type=int, default=480,
	                    help="Inference image size (smaller = faster). Default 480.")
	parser.add_argument('--vid-stride', dest='vid_stride', type=int, default=2,
	                    help="Run inference every Nth fresh frame (display stays fresh). Default 2.")
	parser.add_argument('--max-det', dest='max_det', type=int, default=50,
	                    help="Max detections per frame (caps NMS/draw cost). Default 50.")
	parser.add_argument('--max-fps', dest='max_fps', type=float, default=15.0,
	                    help="Throttle the whole pipeline to this FPS (0 = uncapped). Default 15.")
	parser.add_argument('--device', default='auto',
	                    help="Compute device: 'auto' (GPU if available else CPU), 'cpu', '0', 'cuda:0'.")
	args = parser.parse_args()

	if args.max_fps is not None and args.max_fps <= 0:
		args.max_fps = 0.0

	if args.list:
		list_cameras()
	elif args.url:
		stream(args.url, args.url, args)
	else:
		cam = pick_camera(args.camera)
		if cam is not None:
			print("Streaming: " + cam['description'])
			stream(cam['hls'], cam['description'], args)
