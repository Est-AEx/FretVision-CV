"""Detección de segmentos rectos candidatos a cuerdas en la vista del clavijero."""
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class ImageLine:
    a: float
    b: float
    c: float
    p1: tuple
    p2: tuple
    length: float

def detect_string_candidates(frame, canny_low=45, canny_high=140,
                             min_length=35, max_gap=12):
    if frame is None or frame.size == 0:
        raise ValueError("frame vacio")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5,5), 0), canny_low, canny_high)
    segments = cv2.HoughLinesP(edges, 1, np.pi/180, 35,
                               minLineLength=min_length, maxLineGap=max_gap)
    lines = []
    if segments is None:
        return lines
    for s in segments[:,0,:]:
        x1,y1,x2,y2 = map(int,s)
        dx,dy = x2-x1,y2-y1
        length = float(np.hypot(dx,dy))
        norm = float(np.hypot(dx,dy))
        if norm == 0:
            continue
        a,b = -dy/norm, dx/norm
        c = -(a*x1+b*y1)
        lines.append(ImageLine(a,b,c,(x1,y1),(x2,y2),length))
    return sorted(lines, key=lambda item: item.length, reverse=True)

def draw_lines(frame, lines):
    out = frame.copy()
    for line in lines:
        cv2.line(out, line.p1, line.p2, (0,220,255), 2)
    return out
