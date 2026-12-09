
import cv2

def scan_cameras(max_index=10):
    found = []
    for index in range(max_index):
        cap = cv2.VideoCapture(index)
        item = {"index": index, "opened": cap.isOpened()}
        if cap.isOpened():
            ok, frame = cap.read()
            item.update(frame_ok=bool(ok),
                        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                        fps=float(cap.get(cv2.CAP_PROP_FPS)),
                        shape=tuple(frame.shape) if ok and frame is not None else None)
        cap.release()
        found.append(item)
    return found
