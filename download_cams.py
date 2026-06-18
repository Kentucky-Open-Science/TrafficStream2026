import os
import cv2
from collections import Counter
from check_cam_online import CheckCamOnline
from ultralytics import YOLO

# COCO class indices for the vehicle types we count
CLASS_MAP = {1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus'}
VEHICLE_CLASSES = list(CLASS_MAP.keys())

# Latest YOLO model — weights auto-download on first run.
# Swap to 'yolo11x.pt' if your installed ultralytics predates YOLO26.
MODEL_WEIGHTS = 'yolo26x.pt'

if __name__ == '__main__':
	SITE_URL = "https://trafficvid.lexingtonky.gov/publicmap/"

	cam_check = CheckCamOnline(SITE_URL)  # downloads the cam list and checks which are online

	if not os.path.isdir("images"):
		os.makedirs("images")

	for stream in cam_check.cameras_info:
		print("Reading: " + stream['description'])

		cap = cv2.VideoCapture(stream['hls'])
		if cap.isOpened() == False:
			continue

		_, image = cap.read()
		cap.release()
		if image is None:
			print("No frame for: " + stream['description'])
			continue

		path = os.path.join("images", stream['description'] + ".jpg").replace("/", "+")
		save_success = cv2.imwrite(path, image)
		if save_success:
			print("Saved: " + path)
		else:
			print("Failed to save: " + path)

	# see options at https://docs.ultralytics.com/modes/predict
	model = YOLO(MODEL_WEIGHTS)
	results = model.predict(
		source='./images',
		classes=VEHICLE_CLASSES,
		conf=0.50,
		save=False,
		verbose=False,
	)

	for result in results:
		name = os.path.splitext(os.path.basename(result.path))[0].replace("+", "/")
		class_ids = result.boxes.cls.int().tolist()
		counts = Counter(CLASS_MAP[c] for c in class_ids if c in CLASS_MAP)
		breakdown = ", ".join(f"{n} {label}" for label, n in counts.items()) or "no vehicles"
		print(f"Traffic Density @ {name}: {len(class_ids)} vehicle(s) [{breakdown}]")
