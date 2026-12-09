
import cv2

def edges(frame, low=60, high=160):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray, low, high)

def line_segments(frame, low=60, high=160, threshold=70, min_length_ratio=0.08):
    edge_map = edges(frame, low, high)
    min_len = max(20, int(frame.shape[1] * min_length_ratio))
    lines = cv2.HoughLinesP(edge_map, 1, 3.141592653589793 / 180,
                            threshold, minLineLength=min_len, maxLineGap=18)
    return [] if lines is None else [tuple(map(int, line)) for line in lines[:, 0]]
