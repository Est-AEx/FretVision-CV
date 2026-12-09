"""Calibración estéreo para cámaras que observan el mismo tablero."""
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class StereoCalibrationResult:
    rms: float
    camera_matrix_a: np.ndarray
    distortion_a: np.ndarray
    camera_matrix_b: np.ndarray
    distortion_b: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    essential: np.ndarray
    fundamental: np.ndarray

def calibrate_stereo(object_points, image_points_a, image_points_b,
                     camera_matrix_a, distortion_a, camera_matrix_b,
                     distortion_b, image_size):
    n = len(object_points)
    if n < 5:
        raise ValueError("se recomiendan al menos 5 pares de vistas")
    if len(image_points_a) != n or len(image_points_b) != n:
        raise ValueError("las listas deben tener igual longitud")
    obj = [np.asarray(p, np.float32).reshape(-1,3) for p in object_points]
    ia = [np.asarray(p, np.float32).reshape(-1,2) for p in image_points_a]
    ib = [np.asarray(p, np.float32).reshape(-1,2) for p in image_points_b]
    for i,(o,a,b) in enumerate(zip(obj,ia,ib)):
        if not (len(o)==len(a)==len(b)):
            raise ValueError(f"cantidad de puntos distinta en vista {i}")
    result = cv2.stereoCalibrate(
        obj, ia, ib,
        np.asarray(camera_matrix_a, np.float64), np.asarray(distortion_a, np.float64),
        np.asarray(camera_matrix_b, np.float64), np.asarray(distortion_b, np.float64),
        tuple(map(int,image_size)), flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,100,1e-6))
    rms,k1,d1,k2,d2,r,t,e,f = result
    return StereoCalibrationResult(float(rms),k1,d1,k2,d2,r,t,e,f)
