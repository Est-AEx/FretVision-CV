"""
finger_tracker.py  (v3)

Detecta las marcas verdes colocadas en los dedos mediante segmentación HSV.

Pasos: BGR -> HSV -> cv2.inRange -> apertura/cierre morfológico -> contornos
-> centroides.  Opcionalmente se limita a una ROI (el diapasón) para ignorar
cualquier objeto verde fuera del instrumento.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class FingerMark:
    x: float                          # centroide, píxeles
    y: float
    area: float
    bbox: Tuple[int, int, int, int]   # x, y, w, h
    nx: float = 0.0                   # coordenadas normalizadas (0..1)
    ny: float = 0.0


class FingerTracker:
    def __init__(
        self,
        hsv_lower: Sequence[int] = (35, 80, 60),
        hsv_upper: Sequence[int] = (85, 255, 255),
        min_area: float = 40.0,
        max_area: float = 6000.0,
        open_kernel: int = 3,
        close_kernel: int = 5,
        roi_mask: Optional[np.ndarray] = None,
    ):
        self.hsv_lower = np.array(hsv_lower, np.uint8)
        self.hsv_upper = np.array(hsv_upper, np.uint8)
        self.min_area = float(min_area)
        self.max_area = float(max_area)
        self.open_kernel = int(open_kernel)
        self.close_kernel = int(close_kernel)
        self.roi_mask = roi_mask

    @classmethod
    def from_config(cls, cfg: dict, roi_mask: Optional[np.ndarray] = None) -> "FingerTracker":
        c = cfg or {}
        return cls(
            hsv_lower=c.get("hsv_lower", (35, 80, 60)),
            hsv_upper=c.get("hsv_upper", (85, 255, 255)),
            min_area=c.get("min_area", 40),
            max_area=c.get("max_area", 6000),
            open_kernel=c.get("open_kernel", 3),
            close_kernel=c.get("close_kernel", 5),
            roi_mask=roi_mask,
        )

    def set_roi(self, mask: Optional[np.ndarray]) -> None:
        self.roi_mask = mask

    def mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame_bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)
        if self.roi_mask is not None:
            roi = self.roi_mask
            if roi.shape[:2] != m.shape[:2]:
                roi = cv2.resize(roi, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST)
            m = cv2.bitwise_and(m, roi)
        if self.open_kernel > 1:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.open_kernel,) * 2)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        if self.close_kernel > 1:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (self.close_kernel,) * 2)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
        return m

    def detect(self, frame_bgr: np.ndarray) -> List[FingerMark]:
        h, w = frame_bgr.shape[:2]
        m = self.mask(frame_bgr)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        marks: List[FingerMark] = []
        for c in contours:
            area = cv2.contourArea(c)
            if not (self.min_area <= area <= self.max_area):
                continue
            M = cv2.moments(c)
            if M["m00"] <= 0:
                continue
            cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
            marks.append(FingerMark(x=cx, y=cy, area=float(area),
                                    bbox=tuple(int(v) for v in cv2.boundingRect(c)),
                                    nx=cx / w, ny=cy / h))
        marks.sort(key=lambda mk: mk.x)
        return marks


def draw_marks(frame: np.ndarray, marks: List[FingerMark], color=(0, 255, 0), labels=None) -> np.ndarray:
    for i, mk in enumerate(marks):
        x, y, bw, bh = mk.bbox
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 1)
        cv2.circle(frame, (int(mk.x), int(mk.y)), 3, (0, 0, 255), -1)
        if labels and i < len(labels) and labels[i]:
            cv2.putText(frame, labels[i], (x, max(10, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.putText(frame, labels[i], (x, max(10, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return frame
