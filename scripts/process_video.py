#!/usr/bin/env python3
"""
process_video.py   <- SCRIPT PRINCIPAL para vídeos ya grabados

  python scripts/process_video.py data/videos/toma.mp4
  python scripts/process_video.py data/videos/toma.MTS --out-dir data/output --profile video
  python scripts/process_video.py toma.mp4 --max-seconds 20        # prueba rápida
  python scripts/process_video.py toma.mp4 --recalibrate            # repetir la calibración
  python scripts/process_video.py toma.mp4 --av-offset -0.08        # audio adelantado/atrasado

Salidas (en --out-dir, por defecto data/output/<nombre>/):
  <nombre>_fretvision.mp4  <nombre>_tab.txt  <nombre>.mid  <nombre>_events.csv
  <nombre>_calibration.json  <nombre>_calibration_diagnostic.png
"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

from fretvision.core.pipeline import load_config
from fretvision.core.video_processor import VideoProcessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--config", default="config/fretvision.yaml")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--profile", default=None, help="perfil de preprocesado (por defecto 'video')")
    ap.add_argument("--calibration", default=None, help="JSON de calibración ya hecho")
    ap.add_argument("--recalibrate", action="store_true")
    ap.add_argument("--av-offset", type=float, default=0.0,
                    help="s que se suman al audio (positivo = el audio llega más tarde que el vídeo)")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--no-video", action="store_true", help="solo tablatura/MIDI, sin escribir el vídeo")
    ap.add_argument("--show", action="store_true", help="ver el vídeo mientras se dibuja (q para salir)")
    args = ap.parse_args()

    cfg = load_config(args.config) if Path(args.config).exists() else {}
    out_dir = args.out_dir or str(Path("data/output") / Path(args.video).stem)
    vp = VideoProcessor(cfg, profile=args.profile)
    vp.run(args.video, out_dir, calibration_json=args.calibration or (cfg.get("calibration", {}) or {}).get("json"),
           recalibrate=args.recalibrate, av_offset=args.av_offset, max_seconds=args.max_seconds,
           write_video=not args.no_video, show=args.show)


if __name__ == "__main__":
    main()