#!/usr/bin/env python3
"""
tune_hsv.py

Ajusta el rango HSV de las marcas verdes con barras deslizantes sobre la cámara
o sobre una imagen.  Teclas:  s = guardar en config/fretvision.yaml,  q = salir.
Sin entorno gráfico usa --image y --print (imprime la proporción detectada).
"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from fretvision.core.camera_source import open_capture, resolve_camera
from fretvision.tracking.finger_tracker import FingerTracker, draw_marks
from fretvision.vision.preprocess import FramePreprocessor


def save_to_config(path, lo, hi):
    p = Path(path)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
    cfg = cfg or {}
    cfg.setdefault("tracker", {})
    cfg["tracker"]["hsv_lower"] = [int(v) for v in lo]
    cfg["tracker"]["hsv_upper"] = [int(v) for v in hi]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Guardado en {p}: lower={list(lo)} upper={list(hi)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None)
    ap.add_argument("--camera-config", default="config/single_camera.yaml")
    ap.add_argument("--active", default=None)
    ap.add_argument("--config", default="config/fretvision.yaml")
    ap.add_argument("--print", dest="print_only", action="store_true")
    ap.add_argument("--video", default=None, help="usar un vídeo grabado en vez de la cámara")
    ap.add_argument("--profile", default=None, help="perfil de preprocesado")
    args = ap.parse_args()

    lo, hi = [35, 80, 60], [85, 255, 255]
    if args.config and Path(args.config).exists():
        t = (yaml.safe_load(Path(args.config).read_text()) or {}).get("tracker", {})
        lo, hi = t.get("hsv_lower", lo), t.get("hsv_upper", hi)

    cap = None
    static = None
    fvcfg = (yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) if Path(args.config).exists() else {}) or {}
    cam_name = None
    if args.image:
        static = cv2.imread(args.image)
        if static is None:
            raise SystemExit("No se pudo leer la imagen.")
    elif args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        dev, w, h, cam_name = resolve_camera(args.camera_config, args.active)
        cap = open_capture(dev, w, h)
    pre = FramePreprocessor.from_config(fvcfg, "camera" if (cap is not None and not args.video) else "video",
                                        cam_name, args.profile)
    print("Preprocesado:", pre.describe(), "(el HSV se ajusta sobre la imagen ya filtrada)")

    if args.print_only:
        frame = pre.apply(static if static is not None else cap.read()[1])
        trk = FingerTracker(lo, hi)
        m = trk.mask(frame)
        print(f"píxeles verdes: {int((m > 0).sum())}  marcas: {len(trk.detect(frame))}")
        return

    win = "HSV"
    cv2.namedWindow(win)
    for name, val, mx in (("H min", lo[0], 179), ("H max", hi[0], 179), ("S min", lo[1], 255),
                          ("S max", hi[1], 255), ("V min", lo[2], 255), ("V max", hi[2], 255)):
        cv2.createTrackbar(name, win, int(val), mx, lambda v: None)
    while True:
        frame = static.copy() if static is not None else cap.read()[1]
        if frame is None:
            if args.video:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break
        frame = pre.apply(frame)
        g = lambda n: cv2.getTrackbarPos(n, win)
        lo = [g("H min"), g("S min"), g("V min")]
        hi = [g("H max"), g("S max"), g("V max")]
        trk = FingerTracker(lo, hi)
        mask = trk.mask(frame)
        marks = trk.detect(frame)
        vis = draw_marks(frame.copy(), marks)
        both = np.hstack([vis, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
        scale = min(1.0, 1600 / both.shape[1])
        cv2.imshow(win, cv2.resize(both, None, fx=scale, fy=scale))
        k = cv2.waitKey(30) & 0xFF
        if k == ord("s"):
            save_to_config(args.config, lo, hi)
        if k == ord("q"):
            break
    if cap:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
