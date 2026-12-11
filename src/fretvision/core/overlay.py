"""
overlay.py

Dibujo sobre el vídeo:
  * cuerdas (verde), trastes (azul claro, con su número), marcadores de referencia (naranja / doble amarillo)
  * punto ROJO en el centro del segmento del traste donde hay un dedo
  * CIRCUNFERENCIA blanca alrededor del punto cuando audio+visión confirman que esa es la nota que suena
  * leyenda arriba a la derecha: nota, cuerda, traste (cambia con cada nota nueva)
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from fretvision.vision.fretboard_model import FretboardModel, FretPosition

C_STRING = (0, 200, 0)
C_WIRE = (255, 200, 0)
C_MARKER = (0, 165, 255)
C_DOUBLE = (0, 215, 255)
C_DOT = (0, 0, 255)
C_RING = (255, 255, 255)


class OverlayRenderer:
    def __init__(self, model: FretboardModel, frame_shape, cfg: Optional[dict] = None):
        c = cfg or {}
        self.model = model
        self.h, self.w = frame_shape[:2]
        self.draw_strings = bool(c.get("draw_strings", True))
        self.draw_wires = bool(c.get("draw_wires", True))
        self.draw_markers = bool(c.get("draw_markers", True))
        self.draw_numbers = bool(c.get("draw_fret_numbers", True))
        self.legend_scale = float(c.get("legend_scale", 1.0))
        sp = model.frame_string_spacing()
        self.dot_r = max(3, int(round(float(c.get("dot_radius_frac", 0.14)) * sp)))
        self.ring_r = max(self.dot_r + 3, int(round(float(c.get("ring_radius_frac", 0.30)) * sp)))
        self.th = max(1, int(round(self.w / 1200)))
        self.base_mask, self.base_layer = self._build_static_layer()

    # ------------------------------------------------------------- capa fija
    def _build_static_layer(self):
        layer = np.zeros((self.h, self.w, 3), np.uint8)
        t = self.th
        fs = max(0.35, self.w / 3200.0)
        if self.draw_wires:
            for x0, y0, x1, y1, n, obs in self.model.wire_segments_frame():
                col = C_WIRE if obs else tuple(int(v * 0.6) for v in C_WIRE)
                cv2.line(layer, (int(x0), int(y0)), (int(x1), int(y1)), col, t, cv2.LINE_AA)
                if self.draw_numbers and n is not None:
                    cv2.putText(layer, str(n), (int(x1) + 2, int(y1) + int(16 * fs / 0.5)),
                                cv2.FONT_HERSHEY_SIMPLEX, fs, col, max(1, t), cv2.LINE_AA)
        if self.draw_strings:
            for x0, y0, x1, y1, i in self.model.string_segments_frame():
                cv2.line(layer, (int(x0), int(y0)), (int(x1), int(y1)), C_STRING, t, cv2.LINE_AA)
        if self.draw_markers:
            for kind, x, y, r, q, fs_ in self.model.markers_frame():
                col = C_DOUBLE if kind == "double" else C_MARKER
                rr = max(4, int(r) + 3)
                cv2.circle(layer, (int(x), int(y)), rr, col, t + 1, cv2.LINE_AA)
                if q is not None:
                    cv2.circle(layer, (int(q[0]), int(q[1])), rr, col, t + 1, cv2.LINE_AA)
                    cv2.line(layer, (int(x), int(y)), (int(q[0]), int(q[1])), col, 1, cv2.LINE_AA)
        mask = (layer.sum(axis=2) > 0)
        return mask, layer

    # ----------------------------------------------------------------- cuadro
    def draw(self, frame: np.ndarray, contacts: List[FretPosition],
             active_note=None, legend_note=None, legend_active: bool = False) -> np.ndarray:
        """
        contacts      : contactos activos (puntos rojos)
        active_note   : ResolvedNote que está sonando AHORA (anillo) o None
        legend_note   : última nota detectada (leyenda); legend_active=True si aún suena
        """
        out = frame
        out[self.base_mask] = self.base_layer[self.base_mask]
        for p in contacts:
            c = self.model.fret_cell_center(p.string_index, p.fret)
            if c is not None:
                cv2.circle(out, (int(c[0]), int(c[1])), self.dot_r, C_DOT, -1, cv2.LINE_AA)
        if active_note is not None and active_note.string is not None:
            si = (4 - active_note.string) if self.model.flip_strings else (active_note.string - 1)
            if active_note.fret and active_note.fret >= 1:
                c = self.model.fret_cell_center(si, active_note.fret)
            else:
                c = self.model.open_string_point(si)
            if c is not None:
                cv2.circle(out, (int(c[0]), int(c[1])), self.ring_r, C_RING, self.th + 1, cv2.LINE_AA)
        self._legend(out, legend_note, legend_active)
        return out

    def _legend(self, img, note, active: bool) -> None:
        s = self.legend_scale * max(0.6, self.w / 1600.0)
        lines = []
        if note is None:
            lines = ["NOTA: -"]
        else:
            lines.append(f"NOTA: {note.name}")
            if note.string is not None:
                fret = "0 (al aire)" if note.fret == 0 else str(note.fret)
                lines.append(f"Cuerda {note.string}  Traste {fret}")
            else:
                lines.append("(sin posicion fiable)")
            if note.freq_measured:
                err = "" if note.cents_error is None else f" ({note.cents_error:+.0f} c)"
                lines.append(f"{note.freq_measured:.1f} Hz{err}")
        font = cv2.FONT_HERSHEY_SIMPLEX
        th = max(1, int(round(s * 2)))
        sizes = [cv2.getTextSize(l, font, 0.7 * s, th)[0] for l in lines]
        bw = max(sz[0] for sz in sizes) + int(24 * s)
        lh = int(30 * s)
        bh = lh * len(lines) + int(14 * s)
        x1 = self.w - int(12 * s)
        x0 = x1 - bw
        y0 = int(12 * s)
        roi = img[y0:y0 + bh, x0:x1]
        if roi.size:
            dark = np.zeros_like(roi)
            cv2.addWeighted(dark, 0.55, roi, 0.45, 0, roi)
        col = (255, 255, 255) if active or note is None else (170, 170, 170)
        for i, l in enumerate(lines):
            cv2.putText(img, l, (x0 + int(12 * s), y0 + int(10 * s) + lh * (i + 1) - int(6 * s)),
                        font, 0.7 * s, col, th, cv2.LINE_AA)
