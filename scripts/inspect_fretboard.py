#!/usr/bin/env python3
"""
inspect_fretboard.py  (v3)

Carga una fotografía del diapasón, ejecuta el calibrador y genera:
  * una imagen de diagnóstico (por defecto junto a la foto, *_diagnostic.png)
  * (opcional) un JSON con la calibración         --json
  * (opcional) imágenes intermedias de depuración --debug

Colores del diagnóstico
  Verde     : cuerdas ajustadas (S1 = la más alta de la imagen)
  Rojo      : trastes detectados (con número real si hay anclaje)
  Naranja   : trastes inferidos por el modelo (no vistos en la imagen)
  Gris      : candidatos a traste descartados por no encajar en el modelo
  Azul      : marcador simple      Amarillo: marcador doble (traste 12)

Uso
  python scripts/inspect_fretboard.py data/calibration/bass_reference.webp
  python scripts/inspect_fretboard.py foto.webp --json calib.json --debug
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fretvision.vision.fretboard_calibrator import (  # noqa: E402
    CalibratorParams,
    calibrate_fretboard,
    draw_calibration,
)


def load_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is not None:
        return img
    try:  # algunos builds de OpenCV no leen .webp
        from PIL import Image

        pil = Image.open(path).convert("RGB")
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"No se pudo leer la imagen {path}: {exc}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Inspección de la calibración del diapasón")
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="imagen de diagnóstico de salida")
    ap.add_argument("--json", type=Path, default=None, help="guardar calibración en JSON")
    ap.add_argument("--debug", action="store_true", help="guardar imágenes intermedias")
    ap.add_argument("--max-width", type=int, default=None)
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--no-band", action="store_true", help="no recortar la banda de madera")
    ap.add_argument("--string-polarity", choices=["auto", "bright", "dark"], default=None)
    ap.add_argument("--marker-polarity", choices=["bright", "dark"], default=None)
    ap.add_argument("--marker-rmin", type=float, default=None,
                    help="radio mínimo del marcador / separación entre cuerdas (def. 0.12)")
    ap.add_argument("--marker-rmax", type=float, default=None,
                    help="radio máximo del marcador / separación entre cuerdas (def. 0.36)")
    ap.add_argument("--fret-min-dist", type=float, default=None,
                    help="distancia mínima entre trastes / ancho de imagen (def. 0.015)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if not args.image.exists():
        print(f"No existe: {args.image}")
        return 2

    p = CalibratorParams()
    if args.max_width:
        p.max_width = args.max_width
    if args.no_deskew:
        p.deskew_enabled = False
    if args.no_band:
        p.use_band = False
    if args.string_polarity:
        p.string_polarity = args.string_polarity
    if args.marker_polarity:
        p.marker_polarity = args.marker_polarity
    if args.marker_rmin:
        p.marker_r_min_frac = args.marker_rmin
    if args.marker_rmax:
        p.marker_r_max_frac = args.marker_rmax
    if args.fret_min_dist:
        p.fret_min_dist_frac = args.fret_min_dist

    img = load_image(args.image)
    print(f"Imagen: {args.image}  ({img.shape[1]}x{img.shape[0]})")
    calib = calibrate_fretboard(img, p)
    h, w = calib.work_image.shape[:2]

    print(f"Marco de trabajo: {w}x{h}  escala={calib.scale:.3f}  "
          f"inclinación corregida={calib.angle_deg:+.2f}°  banda de madera={calib.band}")

    print(f"\nCUERDAS: {len(calib.strings)} (esperadas 4)   separación media = {calib.string_spacing:.1f} px")
    for s in calib.strings:
        print(f"  S{s.index + 1}: y(0)={s.y_at(0):.1f}  y({w})={s.y_at(w):.1f}  "
              f"pendiente={s.m:+.4f}")

    print(f"\nTRASTES: {len(calib.fret_candidates)} candidatos, "
          f"{sum(1 for x in calib.wires if x.observed)} observados, "
          f"{sum(1 for x in calib.wires if not x.observed)} inferidos, "
          f"{len(calib.rejected_candidates)} descartados")
    if calib.lattice is not None:
        lat = calib.lattice
        sentido = "puente a la derecha" if lat.bridge_right else "puente a la izquierda"
        print(f"  Modelo: {sentido}; residuo={lat.residual_px:.2f} px; "
              f"razón de separaciones={lat.spacing_ratio:.3f} (ideal 1.059); c={lat.c:+.2e}")
    for wire in calib.wires:
        tag = "obs" if wire.observed else "inf"
        n = "?" if wire.n is None else str(wire.n)
        print(f"  x={wire.x:8.1f}  traste={n:>2}  [{tag}]")
    if calib.rejected_candidates:
        print("  descartados:", ", ".join(f"{x:.0f}" for x in calib.rejected_candidates))

    print(f"\nMARCADORES: {len(calib.markers)}")
    for m in calib.markers:
        fs = "?" if m.fret_space is None else m.fret_space
        print(f"  {m.kind:6s} x={m.x:7.1f} y={m.y:6.1f} r={m.r:4.1f}  -> traste {fs}")

    print("\nNUMERACIÓN:",
          "no determinada" if calib.n0 is None
          else f"anclada con {calib.anchor_source}"
               + ("" if calib.anchor_consistency is None
                  else f" (simples consistentes: {calib.anchor_consistency:.0%})"))
    for msg in calib.warnings:
        print("  AVISO:", msg)
    print(f"\nESTADO: {calib.status.upper()}")

    out = args.out or args.image.with_name(args.image.stem + "_diagnostic.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), draw_calibration(calib))
    print(f"Diagnóstico guardado en: {out}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(calib.to_dict(), indent=2, ensure_ascii=False))
        print(f"Calibración guardada en: {args.json}")

    if args.debug:
        dbg = out.with_name(out.stem + "_debug")
        dbg.mkdir(parents=True, exist_ok=True)
        for name, arr in calib.debug.items():
            if arr.ndim == 2 and arr.shape[0] > 1:
                cv2.imwrite(str(dbg / f"{name}.png"), arr)
            else:  # perfiles 1D -> CSV
                np.savetxt(dbg / f"{name}.csv", np.asarray(arr), fmt="%.4f")
        cv2.imwrite(str(dbg / "work_image.png"), calib.work_image)
        print(f"Imágenes de depuración en: {dbg}")

    return 0 if calib.status != "fallo" else 1


if __name__ == "__main__":
    raise SystemExit(main())
