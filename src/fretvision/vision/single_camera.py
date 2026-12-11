# Visión clásica: Canny, Hough y segmentación HSV.
import cv2
import numpy as np
from dataclasses import dataclass

@dataclass
class Candidate:
    x: int
    y: int
    w: int
    h: int
    area: float
    center: tuple

def roi_pixels(frame, roi):
    h,w = frame.shape[:2]
    x,y,rw,rh = roi
    x1,y1 = max(0,int(x*w)),max(0,int(y*h))
    x2,y2 = min(w,int((x+rw)*w)),min(h,int((y+rh)*h))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("ROI invalida")
    return x1,y1,x2-x1,y2-y1

def detect(frame, cfg):
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray,(5,5),0)
    edges = cv2.Canny(gray,cfg["canny_low"],cfg["canny_high"])
    seg = cv2.HoughLinesP(edges,1,np.pi/180,35,
        minLineLength=cfg["min_line_length"],maxLineGap=cfg["max_line_gap"])
    if seg is None:
       lines = []
    else:
       seg = seg.reshape(-1, 4)
       lines = seg.tolist()
    hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,np.array(cfg["hsv_lower"],np.uint8),
                      np.array(cfg["hsv_upper"],np.uint8))
    mask = cv2.GaussianBlur(mask,(5,5),0)
    _,mask = cv2.threshold(mask,40,255,cv2.THRESH_BINARY)
    kernel = np.ones((5,5),np.uint8)
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for contour in contours:
        area=float(cv2.contourArea(contour))
        if not cfg["min_candidate_area"] <= area <= cfg["max_candidate_area"]:
            continue
        x,y,w,h=cv2.boundingRect(contour)
        m=cv2.moments(contour)
        cx=m["m10"]/m["m00"] if m["m00"] else x+w/2
        cy=m["m01"]/m["m00"] if m["m00"] else y+h/2
        candidates.append(Candidate(x,y,w,h,area,(cx,cy)))
    return edges,lines,sorted(candidates,key=lambda c:c.area,reverse=True)

def annotate(frame,lines,candidates,roi_box=None):
    out=frame.copy()
    for x1,y1,x2,y2 in lines:
        cv2.line(out,(int(x1),int(y1)),(int(x2),int(y2)),(0,220,255),2)
    for c in candidates:
        cv2.rectangle(out,(c.x,c.y),(c.x+c.w,c.y+c.h),(0,255,0),2)
        cv2.circle(out,tuple(map(int,c.center)),4,(0,0,255),-1)
    if roi_box:
        x,y,w,h=roi_box
        cv2.rectangle(out,(x,y),(x+w,y+h),(255,100,0),2)
    return out
