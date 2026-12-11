#!/usr/bin/env python3
"""
run_fretvision.py   (cámara EN VIVO)

  python scripts/run_fretvision.py                 # cámara de config/single_camera.yaml + micrófono
  python scripts/run_fretvision.py --no-audio      # sin micrófono: tecla 'o' simula un onset

Muestra el diapasón con los contactos (puntos rojos) y escribe la tablatura por
criterio visual.  Para vídeos grabados, con detección de la nota por frecuencia,
MIDI y vídeo anotado, usa scripts/process_video.py (si pasas --video aquí se
redirige allí).

Teclas: q salir y guardar | c limpiar tablatura | o simular onset | s guardar
"""
import _bootstrap  # noqa: F401
import argparse
import sys
import time
from pathlib import Path

import cv2
import yaml

from fretvision.audio.audio_input import AudioInput
from fretvision.audio.onset_detector import Onset
from fretvision.core.camera_source import open_capture, resolve_camera
from fretvision.core.overlay import OverlayRenderer
from fretvision.core.pipeline import FretVisionPipeline, load_config


def save_tab(pipe, cfg, out=None):
    path = out or (cfg.get("tablature", {}) or {}).get("output", "data/output/tab.txt")
    print(f"Tablatura guardada en {pipe.tab.save(path)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/fretvision.yaml")
    ap.add_argument("--camera-config", default="config/single_camera.yaml")
    ap.add_argument("--active", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--profile", default=None, help="perfil de preprocesado")
    ap.add_argument("--video", default=None, help="(redirige a process_video.py)")
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.video:
        sys.argv = [sys.argv[0], args.video, "--config", args.config]
        import process_video
        return process_video.main()

    cfg = load_config(args.config)
    dev, w, h, act = resolve_camera(args.camera_config, args.active)
    if args.device:
        dev = args.device
    controls = (cfg.get("camera_controls", {}) or {}).get(act) or None
    cap = open_capture(dev, w, h, controls=controls)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("No se pudo leer de la cámara.")
    h, w = frame.shape[:2]
    cal = args.calibration or (cfg.get("calibration", {}) or {}).get("json") or f"data/calibration/fretboard_{act}.json"
    pipe = FretVisionPipeline.from_config(cfg, cal, (w, h), camera_name=act, profile=args.profile)
    if not pipe.model.is_ready:
        raise SystemExit("La calibración no está completa. Ejecuta scripts/calibrate_from_camera.py")
    print("Preprocesado:", pipe.preproc.describe())
    renderer = OverlayRenderer(pipe.model, (h, w), cfg.get("output", {}))

    audio = None
    if not args.no_audio:
        a = cfg.get("audio", {}) or {}
        try:
            audio = AudioInput(int(a.get("sample_rate", 44100)), int(a.get("block_size", 512)),
                               a.get("device"), float(a.get("latency_offset", 0.0)))
            audio.start()
        except Exception as exc:
            print(f"Micrófono no disponible ({exc}). Sigo sin audio: tecla 'o' simula un onset.")
    print(f"Cámara {act} {w}x{h}. q = salir y guardar.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            t = time.monotonic()
            pipe.process_frame(frame, t)
            if audio is not None:
                for tb, block in audio.drain():
                    pipe.process_audio_block(block, tb)
            for ev in pipe.flush(t):
                print(f"{ev['positions']}{'  !' if ev['multiple_detection'] else ''}")
            if not args.no_window:
                img = pipe.last_frame.copy()
                renderer.draw(img, pipe.last_contacts, None, None)
                cv2.imshow("FretVision", img)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("c"):
                    pipe.tab.clear()
                if k == ord("o"):
                    pipe.pending.append(Onset(t, 1.0, 1.0))
                if k == ord("s"):
                    save_tab(pipe, cfg, args.out)
    finally:
        if audio:
            audio.stop()
        cap.release()
        cv2.destroyAllWindows()
    print("\n" + pipe.tab.render())
    save_tab(pipe, cfg, args.out)


if __name__ == "__main__":
    main()
