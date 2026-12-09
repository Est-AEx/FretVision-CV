
from pathlib import Path
import json
import cv2
import numpy as np

def calibrate_camera(image_dir, board_size=(9, 6), square_size_m=0.025):
    folder = Path(image_dir)
    paths = sorted([p for ext in ("*.png", "*.jpg", "*.jpeg") for p in folder.glob(ext)])
    if not paths:
        raise FileNotFoundError(f"No calibration images in {folder}")
    obj = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2) * square_size_m
    objects, images, size = [], [], None
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        size = (gray.shape[1], gray.shape[0])
        ok, corners = cv2.findChessboardCorners(gray, board_size)
        if ok:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            objects.append(obj)
            images.append(corners)
    if len(objects) < 8:
        raise ValueError(f"Only {len(objects)} valid boards; collect 15–25 varied views")
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(objects, images, size, None, None)
    return {"rms": float(rms), "camera_matrix": matrix.tolist(),
            "distortion": distortion.tolist(), "views": len(objects), "image_size": list(size)}

def save_calibration(result, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
