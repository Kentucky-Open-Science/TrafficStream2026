"""Batch-classify every image in images/ with the LARGEST YOLO model.

Offline counterpart to the live stream_camera.py: it runs the heavy, most
accurate model (yolo26x.pt, extra-large) over a folder of stills and reports
what it finds per image plus a grand-total summary. Because this is a finite
batch that runs once and exits (not a real-time loop), the large model is the
right call here -- accuracy matters more than frame rate.

By default it counts the four traffic vehicle types (bicycle, car, motorcycle,
bus); pass --all-classes to detect every COCO class instead. Annotated copies
are written to runs/detect/ (gitignored) unless --no-save is given.

Examples:
  python classify_images.py                       # largest model, vehicles only
  python classify_images.py --all-classes         # detect every COCO class
  python classify_images.py --imgsz 1280          # better on small/distant cars
  python classify_images.py --source some/dir --conf 0.3
"""

import argparse
import os
from collections import Counter

# Cap math-library threads BEFORE torch import so the heavy model leaves the OS/UI
# a free core during the (potentially long) batch run. Same guard as stream_camera.
_TOTAL = os.cpu_count() or 2
_SAFE = max(1, _TOTAL - 1)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
	os.environ.setdefault(_v, str(_SAFE))

# COCO class indices for the four vehicle types we count by default.
CLASS_MAP = {1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus'}
VEHICLE_CLASSES = list(CLASS_MAP.keys())

# Largest / most accurate model -- weights auto-download on first run.
# Fallback: 'yolo11x.pt' if your installed ultralytics predates YOLO26.
DEFAULT_MODEL = 'yolo26x.pt'

IMAGES_DIR = 'images'
CONF_THRES = 0.30
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')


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


def count_images(source):
	"""Return the number of image files directly in `source` (or 1 if it's a file)."""
	if os.path.isfile(source):
		return 1
	if os.path.isdir(source):
		return sum(1 for f in os.listdir(source) if f.lower().endswith(IMG_EXTS))
	return 0


def main():
	parser = argparse.ArgumentParser(
		description="Classify all images in a folder with the largest YOLO model.")
	parser.add_argument('--source', default=IMAGES_DIR,
	                    help=f"Image file or directory to classify. Default '{IMAGES_DIR}'.")
	parser.add_argument('--model', default=DEFAULT_MODEL,
	                    help="Model weights. Default yolo26x.pt (largest). "
	                         "Use yolo11x.pt as a fallback.")
	parser.add_argument('--all-classes', dest='all_classes', action='store_true',
	                    help="Detect every COCO class, not just the four vehicle types.")
	parser.add_argument('--conf', type=float, default=CONF_THRES,
	                    help=f"Confidence threshold. Default {CONF_THRES}.")
	parser.add_argument('--imgsz', type=int, default=640,
	                    help="Inference image size. Raise to 1280 for small/distant objects. Default 640.")
	parser.add_argument('--no-save', dest='no_save', action='store_true',
	                    help="Do not write annotated images to runs/detect/.")
	parser.add_argument('--device', default='auto',
	                    help="Compute device: 'auto' (GPU if available else CPU), 'cpu', '0', 'cuda:0'.")
	args = parser.parse_args()

	n = count_images(args.source)
	if not os.path.exists(args.source):
		print(f"Source '{args.source}' does not exist. Run download_cams.py first to populate images/.")
		return
	if n == 0:
		print(f"No images found in '{args.source}'. Run download_cams.py first to populate it.")
		return

	from ultralytics import YOLO
	try:
		import torch
		torch.set_num_threads(_SAFE)
	except Exception:
		pass

	device, use_half = select_device(args.device)
	classes = None if args.all_classes else VEHICLE_CLASSES

	print("\n=== TrafficStream batch classify ===")
	print(f"Source : {args.source}  ({n} image(s))")
	print(f"Model  : {args.model}   imgsz={args.imgsz}   conf={args.conf}")
	print(f"Classes: {'all COCO classes' if args.all_classes else 'vehicles (bicycle, car, motorcycle, bus)'}")
	print(f"Device : {device}   half={use_half}")
	print(f"Threads: capped at {_SAFE}/{_TOTAL} cores (OS/UI headroom reserved)\n")

	model = YOLO(args.model)
	results = model.predict(
		source=args.source,
		conf=args.conf,
		classes=classes,
		imgsz=args.imgsz,
		device=device,
		half=use_half,
		save=not args.no_save,
		stream=True,
		verbose=False,
	)

	grand = Counter()
	processed = 0
	save_dir = None
	for result in results:
		processed += 1
		save_dir = getattr(result, 'save_dir', save_dir)
		name = os.path.basename(result.path)
		counts = Counter()
		boxes = result.boxes
		if boxes is not None and len(boxes) > 0:
			for c in boxes.cls.int().tolist():
				counts[result.names.get(c, str(c))] += 1
		grand.update(counts)
		total = sum(counts.values())
		breakdown = ", ".join(f"{cnt} {label}" for label, cnt in counts.most_common()) or "nothing"
		print(f"  {name}: {total} detection(s) [{breakdown}]")

	print("\n=== Summary ===")
	print(f"Images processed : {processed}")
	print(f"Total detections : {sum(grand.values())}")
	for label, cnt in grand.most_common():
		print(f"  {label:<12}: {cnt}")
	if save_dir and not args.no_save:
		print(f"\nAnnotated images saved to: {save_dir}")


if __name__ == '__main__':
	main()
