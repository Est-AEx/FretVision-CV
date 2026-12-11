#!/usr/bin/env python3
"""
calibrate_from_camera.py

Captura UN fotograma de la cámara activa (o usa --image) y calibra el diapasón.
Genera:
  data/calibration/fretboard_<cámara>.json        <- lo que lee el modelo
  data/calibration/fretboard_<cámara>_frame.png   <- fotograma usado
  data/calibration/fretboard_<cámara>_diagnostic.png

Calibra con la MISMA cámara, resolución y posición que usarás tocando.
Si mueves el bajo o la cámara, repite la calibración.

  python scripts/calibrate_from_camera.py                    # cámara de single_camera.yaml
  python scripts/calibrate_from_camera.py --active hp
  python scripts/calibrate_from_camera.py --no-preview       # captura automática
  python scripts/calibrate_from_camera.py --image foto.png --active external
"""
import _bootstrap  # noqa: F401
import argparse
import json
import time
from pathlib import Path

import cv2

import yaml

from fretvision.core.camera_source import open_capture, resolve_camera
from fretvision.vision.preprocess import FramePreprocessor
from fretvision.vision.fretboard_calibrator import calibrate_fretboard, draw_calibration


def grab(args):
    dev, w, h, act = resolve_camera(args.config, args.active)
    if args.device:
        dev = args.device
    print(f"Cámara '{act}': {dev}  ({w}x{h})")
    cap = open_capture(dev, w, h)
    try:
        for _ in range(args.warmup):
            cap.read()
        frame = None
        if not args.no_preview:
            try:
                print("Vista previa: ESPACIO = capturar, q = salir")
                while True:
                    ok, f = cap.read()
                    if not ok:
                        continue
                    cv2.imshow("Calibracion - ESPACIO para capturar", f)
                    k = cv2.waitKey(1) & 0xFF
                    if k == ord(" "):
                        frame = f
                        break
                    if k == ord("q"):
                        break
                cv2.destroyAllWindows()
            except cv2.error:
                print("No hay entorno gráfico; se captura automáticamente.")
        if frame is None:
            time.sleep(0.3)
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("No se pudo leer un fotograma.")
    finally:
        cap.release()
    return frame, act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/single_camera.yaml")
    ap.add_argument("--active", default=None, help="external | hp (por defecto, el de single_camera.yaml)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--image", default=None, help="usar esta imagen en vez de la cámara")
    ap.add_argument("--out-dir", default="data/calibration")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--fv-config", default="config/fretvision.yaml", help="YAML con el preprocesado")
    ap.add_argument("--profile", default=None, help="perfil de preprocesado (por defecto el de la cámara)")
    args = ap.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"No se pudo leer {args.image}")
        act = args.active or "external"
    else:
        frame, act = grab(args)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fv = (yaml.safe_load(Path(args.fv_config).read_text(encoding="utf-8"))
          if Path(args.fv_config).exists() else {}) or {}
    pre = FramePreprocessor.from_config(fv, "camera" if not args.image else "video", act, args.profile)
    print("Preprocesado:", pre.describe())
    cv2.imwrite(str(out / f"fretboard_{act}_frame_raw.png"), frame)
    frame = pre.apply(frame)
    cv2.imwrite(str(out / f"fretboard_{act}_frame.png"), frame)
    calib = calibrate_fretboard(frame)
    cv2.imwrite(str(out / f"fretboard_{act}_diagnostic.png"), draw_calibration(calib))
    jpath = out / f"fretboard_{act}.json"
    jpath.write_text(json.dumps(calib.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Estado: {calib.status.upper()}  cuerdas={len(calib.strings)}  "
          f"trastes observados={sum(w.observed for w in calib.wires)}  numeración={'sí' if calib.numbering_ok else 'NO'}")
    for m in calib.markers:
        print(f"  marcador {m.kind} -> traste {m.fret_space}")
    for msg in calib.warnings:
        print("  AVISO:", msg)
    print(f"JSON: {jpath}")
    print(f"Revisa visualmente: {out / f'fretboard_{act}_diagnostic.png'}")
    if calib.status != "ok":
        print("La calibración no es completa: reencuadra para que se vea el marcador doble (traste 12).")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
