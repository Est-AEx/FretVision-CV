
import logging
import cv2
from fretvision.cameras.capture import DualCameraRig
from fretvision.vision.preprocess import line_segments

log = logging.getLogger("fretvision")

def run_preview(config):
    cam_cfg = config.get("cameras", {})
    runtime = config.get("runtime", {})
    vision = config.get("vision", {})
    show = bool(runtime.get("show_windows", True))
    max_skew = float(runtime.get("max_pair_skew_ms_warning", 50))
    with DualCameraRig(cam_cfg) as rig:
        try:
            while True:
                front, head = rig.read_pair(timeout=2)
                skew = abs(front.timestamp_ns - head.timestamp_ns) / 1e6
                view = front.frame.copy()
                segments = line_segments(front.frame,
                    int(vision.get("canny_low", 60)), int(vision.get("canny_high", 160)),
                    int(vision.get("hough_threshold", 70)),
                    float(vision.get("min_line_length_ratio", 0.08)))
                for x1, y1, x2, y2 in segments:
                    cv2.line(view, (x1,y1), (x2,y2), (0,255,0), 1)
                label = f"software timestamp skew {skew:.1f} ms"
                if skew > max_skew:
                    label += " WARNING"
                cv2.putText(view, label, (10,25), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,255,255), 2)
                if show:
                    cv2.imshow("FretVision - Front", view)
                    cv2.imshow("FretVision - Headstock", head.frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                else:
                    log.info("seq=%s/%s skew_ms=%.1f lines=%d",
                             front.sequence, head.sequence, skew, len(segments))
        finally:
            cv2.destroyAllWindows()
            log.info("Capture diagnostics: %s", rig.diagnostics())
