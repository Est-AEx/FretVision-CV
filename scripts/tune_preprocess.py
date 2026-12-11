#!/usr/bin/env python3
"""
tune_preprocess.py

Ajusta los filtros de imagen (brillo, gamma, CLAHE, ...) viendo el resultado en
directo, sobre una cámara o un vídeo grabado.

  python scripts/tune_preprocess.py --video data/videos/toma.mp4 --profile video
  python scripts/tune_preprocess.py --active external              # cámara en vivo
  python scripts/tune_preprocess.py --image frame.png --profile external --print

Teclas:  s = guardar el perfil en config/fretvision.yaml   q = salir
(Sin entorno gráfico usa --print para ver el resultado numérico.)
"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from fretvision.core.camera_source import open_capture, resolve_camera
from fretvision.vision.preprocess import FramePreprocessor, resolve_profile, choose_profile_name


def save_profile(path, name, prof):
    p = Path(path)
    cfg = (yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}) or {}
    pp = cfg.setdefault("preprocess", {})
    pp.setdefault("profile", "auto")
    pp.setdefault("profiles", {})[name] = prof
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Perfil '{name}' guardado en {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None)
    ap.add_argument("--image", default=None)
    ap.add_argument("--active", default=None, help="cámara en vivo: external | hp")
    ap.add_argument("--camera-config", default="config/single_camera.yaml")
    ap.add_argument("--config", default="config/fretvision.yaml")
    ap.add_argument("--profile", default=None, help="perfil a editar/guardar (por defecto según la fuente)")
    ap.add_argument("--print", dest="print_only", action="store_true")
    args = ap.parse_args()

    cfg = (yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) if Path(args.config).exists() else {}) or {}
    cap, static, cam_name = None, None, None
    if args.image:
        static = cv2.imread(args.image)
        source = "video"
    elif args.video:
        cap = cv2.VideoCapture(args.video)
        source = "video"
    else:
        dev, w, h, cam_name = resolve_camera(args.camera_config, args.active)
        cap = open_capture(dev, w, h)
        source = "camera"
    name = choose_profile_name(cfg, source, cam_name, args.profile)
    prof = resolve_profile(cfg, name)
    print(f"Editando el perfil '{name}'")

    def grab():
        if static is not None:
            return static.copy()
        ok, f = cap.read()
        if not ok and args.video:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = cap.read()
        return f if ok else None

    if args.print_only:
        f = grab()
        pre = FramePreprocessor(prof, name)
        out = pre.apply(f)
        g0 = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean()
        g1 = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).mean()
        print(f"{pre.describe()}\nbrillo medio: {g0:.1f} -> {g1:.1f}")
        return

    win = "Preprocesado (izq: original | der: filtrado)"
    cv2.namedWindow(win)
    ae = prof["auto_exposure"]
    cl = prof["clahe"]
    tb = [("auto_exp (0/1)", int(ae["enabled"]), 1), ("objetivo", int(ae["target"]), 255),
          ("max_gain x10", int(ae["max_gain"] * 10), 120), ("gain x100", int(prof["gain"] * 100), 600),
          ("offset+100", int(prof["offset"]) + 100, 200), ("gamma x100", int(prof["gamma"] * 100), 300),
          ("clahe (0/1)", int(cl["enabled"]), 1), ("clip x10", int(cl["clip_limit"] * 10), 80),
          ("satur x100", int(prof["saturation"] * 100), 300), ("denoise", int(prof["denoise"]), 15),
          ("sharpen x10", int(prof["sharpen"] * 10), 20)]
    for n_, v, m in tb:
        cv2.createTrackbar(n_, win, v, m, lambda _: None)
    g = lambda n_: cv2.getTrackbarPos(n_, win)
    while True:
        f = grab()
        if f is None:
            break
        prof["auto_exposure"].update(enabled=bool(g("auto_exp (0/1)")), target=max(1, g("objetivo")),
                                     max_gain=max(1.0, g("max_gain x10") / 10.0))
        prof["gain"] = max(0.05, g("gain x100") / 100.0)
        prof["offset"] = g("offset+100") - 100
        prof["gamma"] = max(0.1, g("gamma x100") / 100.0)
        prof["clahe"].update(enabled=bool(g("clahe (0/1)")), clip_limit=max(0.1, g("clip x10") / 10.0))
        prof["saturation"] = g("satur x100") / 100.0
        prof["denoise"] = g("denoise")
        prof["sharpen"] = g("sharpen x10") / 10.0
        pre = FramePreprocessor(prof, name)
        out = pre.apply(f)
        both = np.hstack([f, out])
        sc = min(1.0, 1500 / both.shape[1])
        cv2.imshow(win, cv2.resize(both, None, fx=sc, fy=sc))
        k = cv2.waitKey(30) & 0xFF
        if k == ord("s"):
            save_profile(args.config, name, prof)
        if k == ord("q"):
            break
    if cap:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
