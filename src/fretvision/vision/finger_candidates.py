"""Candidatos visuales de mano/dedos mediante segmentación HSV (heurístico)."""
from dataclasses import dataclass
from typing import List, Tuple
import cv2
import numpy as np

@dataclass
class Candidate:
    x: int
    y: int
    w: int
    h: int
    area: float
    center: Tuple[float, float]

@dataclass
class HSVConfig:
    lower: Tuple[int, int, int] = (0, 25, 50)
    upper: Tuple[int, int, int] = (25, 255, 255)
    min_area: int = 180
    max_area: int = 30000

class FingerCandidateDetector:
    def __init__(self, config=None):
        self.config = config or HSVConfig()

    def detect(self, frame, roi=None):
        if frame is None or frame.size == 0:
            raise ValueError("frame vacio")
        ox = oy = 0
        view = frame
        if roi is not None:
            x, y, w, h = map(int, roi)
            view = frame[y:y+h, x:x+w]
            ox, oy = x, y
            if view.size == 0:
                raise ValueError("ROI fuera de la imagen")
        hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(self.config.lower, np.uint8),
                           np.array(self.config.upper, np.uint8))
        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        _, mask = cv2.threshold(mask, 40, 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        found: List[Candidate] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if not self.config.min_area <= area <= self.config.max_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            m = cv2.moments(contour)
            cx = m["m10"] / m["m00"] if m["m00"] else x + w/2
            cy = m["m01"] / m["m00"] if m["m00"] else y + h/2
            found.append(Candidate(x+ox, y+oy, w, h, area, (cx+ox, cy+oy)))
        return mask, sorted(found, key=lambda c: c.area, reverse=True)

    @staticmethod
    def draw(frame, candidates):
        out = frame.copy()
        for c in candidates:
            cv2.rectangle(out, (c.x, c.y), (c.x+c.w, c.y+c.h), (0,255,0), 2)
            cv2.circle(out, tuple(map(int, c.center)), 4, (0,0,255), -1)
        return out
