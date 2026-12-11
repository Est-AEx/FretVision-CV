#!/usr/bin/env python3
"""
calibrate_audio.py

Ayuda a fijar threshold / min_delta / cooldown del detector de actividad.

Modos:
  --noise silencio.wav --play tocando.wav     (recomendado en WSL2)
  --record 8 --out-dir data/audio              (graba del micrófono: silencio y tocando)
Genera un PNG con la curva RMS, los umbrales y los onsets detectados, e imprime
los valores sugeridos para config/fretvision.yaml.
"""
import _bootstrap  # noqa: F401
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from fretvision.audio.audio_input import AudioInput, list_devices, read_wav, write_wav
from fretvision.audio.onset_detector import OnsetDetector


def record(seconds, sr, device):
    ai = AudioInput(sr, 512, device)
    ai.start()
    t_end = time.monotonic() + seconds
    chunks = []
    while time.monotonic() < t_end:
        for _, b in ai.drain():
            chunks.append(b)
        time.sleep(0.01)
    ai.stop()
    return np.concatenate(chunks) if chunks else np.zeros(1, np.float32)


def plot(curve, det, onsets, out):
    H, W = 300, 1400
    img = np.full((H, W, 3), 255, np.uint8)
    top = max(float(curve.max()), det.threshold * 1.5, 1e-3)
    xs = np.linspace(0, W - 1, len(curve)).astype(int)
    pts = np.stack([xs, (H - 20 - curve / top * (H - 40)).astype(int)], axis=1).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], False, (180, 80, 0), 1)
    ty = int(H - 20 - det.threshold / top * (H - 40))
    cv2.line(img, (0, ty), (W, ty), (0, 0, 255), 1)
    cv2.putText(img, f"threshold={det.threshold:.3f}", (5, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    total = len(curve) * det.block_size / det.sample_rate
    for o in onsets:
        x = int(o.time / total * (W - 1))
        cv2.line(img, (x, 10), (x, H - 10), (0, 160, 0), 1)
    cv2.imwrite(str(out), img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", default=None)
    ap.add_argument("--play", default=None)
    ap.add_argument("--record", type=float, default=None, help="segundos a grabar para cada toma")
    ap.add_argument("--out-dir", default="data/audio")
    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--device", default=None)
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.025)
    ap.add_argument("--min-delta", type=float, default=0.012)
    ap.add_argument("--cooldown", type=float, default=0.12)
    args = ap.parse_args()

    if args.list_devices:
        print(list_devices())
        return

    sr = args.sr
    if args.record:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        input(f"Silencio ({args.record}s): pulsa ENTER y no toques...")
        noise = record(args.record, sr, args.device)
        write_wav(str(out / "silencio.wav"), noise, sr)
        input(f"Tocando ({args.record}s): pulsa ENTER y toca notas sueltas...")
        play = record(args.record, sr, args.device)
        write_wav(str(out / "tocando.wav"), play, sr)
    else:
        if not (args.noise or args.play):
            raise SystemExit("Indica --noise/--play (wav) o --record SEGUNDOS.")
        noise = read_wav(args.noise)[0] if args.noise else None
        play = None
        if args.play:
            play, sr = read_wav(args.play)

    sug = OnsetDetector.suggest_thresholds(noise if noise is not None else np.zeros(1024, np.float32), play)
    print("Sugerencia:", {k: round(v, 4) for k, v in sug.items()})
    thr = args.threshold if args.threshold != 0.025 else sug["threshold"]
    mdl = args.min_delta if args.min_delta != 0.012 else sug["min_delta"]
    det = OnsetDetector(sr, thr, mdl, args.cooldown)
    if play is not None:
        onsets = det.process_signal(play)
        print(f"Onsets detectados con threshold={thr:.4f} min_delta={mdl:.4f} cooldown={args.cooldown}: {len(onsets)}")
        for o in onsets:
            print(f"  t={o.time:6.3f}s  rms={o.rms:.3f}  delta={o.delta:.3f}")
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        plot(det.rms_curve(play), det, onsets, out / "audio_onsets.png")
        print(f"Gráfica: {out / 'audio_onsets.png'}")
    print("\nCopia en config/fretvision.yaml -> audio:")
    print(f"  threshold: {thr:.4f}\n  min_delta: {mdl:.4f}\n  cooldown: {args.cooldown}")


if __name__ == "__main__":
    main()
