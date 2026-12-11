"""
fretboard_model.py  (v3)

Modelo geométrico del diapasón construido a partir del JSON que genera
`fretboard_calibrator.py` (scripts/inspect_fretboard.py --json  o
scripts/calibrate_from_camera.py).

Responsabilidades
-----------------
* Convertir píxeles del fotograma de la cámara al "marco de trabajo" de la
  calibración (reescala + enderezado) y viceversa.
* Localizar (cuerda, traste) de un punto del fotograma.
* Dar una región de interés (ROI) del diapasón para que el seguimiento de
  marcas verdes ignore todo lo que quede fuera.
* Dibujar la calibración sobre el vídeo en vivo.

La numeración de trastes es la REAL (la de los marcadores del diapasón): se
conserva aunque la cejuela no aparezca en la imagen.

Numeración de cuerdas de tablatura (1..4)
-----------------------------------------
Por defecto la cuerda más alta de la imagen es la 1.  Si en la tablatura
aparecen invertidas (porque tu cámara ve el bajo al revés) usa
`flip_strings=True` (o `calibration.flip_strings: true` en el YAML).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from fretvision.vision.fretboard_calibrator import (
    MAX_FRET,
    Lattice,
    StringLine,
    _n_of_k,
)


@dataclass
class FretPosition:
    string: int          # cuerda de tablatura (1..4)
    fret: int            # traste real
    x: float             # píxel X del fotograma (entrada)
    y: float             # píxel Y del fotograma (entrada)
    string_index: int    # 0 = cuerda más alta de la imagen
    dist_px: float       # distancia vertical a la cuerda (marco de trabajo)


class FretboardModel:
    def __init__(self, data: dict, flip_strings: bool = False):
        self.data = data
        self.flip_strings = bool(flip_strings)

        self.scale = float(data.get("scale", 1.0))
        self.rot = np.array(data["rot_matrix"], float)
        self.rot_inv = cv2.invertAffineTransform(self.rot)
        self.work_size = tuple(int(v) for v in data["image_size_work"])  # (w, h)
        src = data.get("source_size")
        self.source_size = tuple(int(v) for v in src) if src and src[0] else None

        self.strings: List[StringLine] = [
            StringLine(index=int(s["index"]), m=float(s["m"]), b=float(s["b"]))
            for s in data["strings"]
        ]
        self.string_spacing = float(data["string_spacing"])
        lat = data.get("lattice")
        self.lattice: Optional[Lattice] = None
        if lat:
            self.lattice = Lattice(
                x0=float(lat["x0"]), s=float(lat["s"]), c=float(lat.get("c", 0.0)),
                rho=float(lat["rho"]), bridge_right=bool(lat["bridge_right"]),
            )
        self.n0: Optional[int] = data.get("n0")
        self.wires = data.get("wires", [])
        self.markers = data.get("markers", [])

        # factor entre el fotograma en vivo y la imagen con la que se calibró
        self._fx = 1.0
        self._fy = 1.0
        self.frame_size: Optional[Tuple[int, int]] = None
        self.warnings: List[str] = []

    # ------------------------------------------------------------------ carga
    @classmethod
    def from_json(cls, path: Union[str, Path], flip_strings: bool = False) -> "FretboardModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data, flip_strings=flip_strings)

    @property
    def is_ready(self) -> bool:
        """True si hay 4 cuerdas, red de trastes y numeración absoluta."""
        return len(self.strings) == 4 and self.lattice is not None and self.n0 is not None

    # ----------------------------------------------------------- coordenadas
    def set_frame_size(self, width: int, height: int) -> None:
        """Indica el tamaño del fotograma en vivo para escalar la calibración."""
        self.frame_size = (int(width), int(height))
        self._fx = self._fy = 1.0
        if self.source_size:
            sw, sh = self.source_size
            self._fx = sw / float(width)
            self._fy = sh / float(height)
            if abs(self._fx - self._fy) > 0.02 * max(self._fx, self._fy):
                self.warnings.append(
                    "El fotograma tiene distinta proporción que la imagen de calibración "
                    f"({width}x{height} vs {sw}x{sh}); calibra con la cámara real."
                )

    def frame_to_work(self, x: float, y: float) -> Tuple[float, float]:
        xs, ys = x * self._fx * self.scale, y * self._fy * self.scale
        xw = self.rot[0, 0] * xs + self.rot[0, 1] * ys + self.rot[0, 2]
        yw = self.rot[1, 0] * xs + self.rot[1, 1] * ys + self.rot[1, 2]
        return float(xw), float(yw)

    def work_to_frame(self, xw: float, yw: float) -> Tuple[float, float]:
        xs = self.rot_inv[0, 0] * xw + self.rot_inv[0, 1] * yw + self.rot_inv[0, 2]
        ys = self.rot_inv[1, 0] * xw + self.rot_inv[1, 1] * yw + self.rot_inv[1, 2]
        return float(xs / self.scale / self._fx), float(ys / self.scale / self._fy)

    # ------------------------------------------------------------ localizar
    def string_at(self, xw: float, yw: float, max_dist_frac: float = 0.6):
        """(índice de cuerda desde arriba, distancia) o (None, dist)."""
        d = [abs(yw - s.y_at(xw)) for s in self.strings]
        i = int(np.argmin(d))
        if d[i] > max_dist_frac * self.string_spacing:
            return None, d[i]
        return i, d[i]

    def fret_at_work(self, xw: float) -> Optional[int]:
        if self.lattice is None or self.n0 is None:
            return None
        kf = self.lattice.k_float(xw)
        if kf is None:
            return None
        ka = math.floor(kf)
        kb = ka + 1 if self.lattice.bridge_right else ka
        n = _n_of_k(self.lattice, kb, self.n0)
        return n if 1 <= n <= MAX_FRET else None

    def string_number(self, string_index: int) -> int:
        return (4 - string_index) if self.flip_strings else (string_index + 1)

    def locate(self, x: float, y: float) -> Optional[FretPosition]:
        """(cuerda, traste) de un punto del fotograma, o None si no es fiable."""
        if not self.is_ready:
            return None
        xw, yw = self.frame_to_work(x, y)
        si, dist = self.string_at(xw, yw)
        if si is None:
            return None
        fret = self.fret_at_work(xw)
        if fret is None:
            return None
        return FretPosition(string=self.string_number(si), fret=fret, x=float(x), y=float(y),
                            string_index=si, dist_px=float(dist))

    # ------------------------------------------------- geometría para dibujar
    def _string_point_frame(self, string_index: int, xw: float) -> Tuple[float, float]:
        return self.work_to_frame(xw, self.strings[string_index].y_at(xw))

    def _k_of_fret(self, fret: int) -> int:
        """k de la red cuyo alambre lleva el número `fret`."""
        return (fret - self.n0) if self.lattice.bridge_right else (self.n0 - fret)

    def wire_x_work(self, fret: int) -> Optional[float]:
        if not self.is_ready:
            return None
        return self.lattice.x_of(self._k_of_fret(fret))

    def fret_cell_center(self, string_index: int, fret: int) -> Optional[Tuple[float, float]]:
        """Centro (en píxeles del fotograma) del segmento del traste `fret` sobre la cuerda.

        Es el punto medio del tramo de la cuerda entre el alambre fret-1 y el alambre fret.
        """
        if not self.is_ready or fret < 1:
            return None
        xa = self.wire_x_work(fret - 1)
        xb = self.wire_x_work(fret)
        pa = self._string_point_frame(string_index, xa)
        pb = self._string_point_frame(string_index, xb)
        return 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])

    def open_string_point(self, string_index: int) -> Optional[Tuple[float, float]]:
        """Punto de la cuerda sobre el alambre 0 (cejuela) si cae dentro de la imagen."""
        xw = self.wire_x_work(0)
        if xw is None or not (0 <= xw < self.work_size[0]):
            return None
        return self._string_point_frame(string_index, xw)

    def frame_string_spacing(self) -> float:
        """Separación media entre cuerdas en píxeles del fotograma."""
        xm = self.work_size[0] / 2
        pts = [self._string_point_frame(i, xm) for i in range(len(self.strings))]
        d = [np.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
        return float(np.mean(d)) if d else 20.0

    def wire_segments_frame(self):
        """[(x0,y0,x1,y1, n, observed)] de cada alambre en píxeles del fotograma."""
        out = []
        m = 0.5 * self.string_spacing
        for wire in self.wires:
            xw = wire["x"]
            a = self.work_to_frame(xw, self.strings[0].y_at(xw) - m)
            b = self.work_to_frame(xw, self.strings[-1].y_at(xw) + m)
            out.append((a[0], a[1], b[0], b[1], wire.get("n"), wire.get("observed", True)))
        return out

    def string_segments_frame(self):
        w = self.work_size[0]
        out = []
        for i, s in enumerate(self.strings):
            a = self.work_to_frame(0, s.y_at(0))
            b = self.work_to_frame(w, s.y_at(w))
            out.append((a[0], a[1], b[0], b[1], i))
        return out

    def markers_frame(self):
        """[(kind, x, y, r, y2x, y2y, fret_space)] en píxeles del fotograma."""
        out = []
        for m in self.markers:
            p = self.work_to_frame(m["x"], m["y"])
            q = self.work_to_frame(m["x"], m["y2"]) if m.get("y2") is not None else None
            r = m["r"] / self.scale / self._fx
            out.append((m["kind"], p[0], p[1], r, q, m.get("fret_space")))
        return out

    # ------------------------------------------------------------------ ROI
    def roi_polygon(self, margin_frac: float = 0.6) -> np.ndarray:
        """Polígono del diapasón en coordenadas del fotograma (Nx2, int32)."""
        w = self.work_size[0]
        m = margin_frac * self.string_spacing
        top, bot = self.strings[0], self.strings[-1]
        pts_w = [(0, top.y_at(0) - m), (w, top.y_at(w) - m),
                 (w, bot.y_at(w) + m), (0, bot.y_at(0) + m)]
        return np.array([self.work_to_frame(x, y) for x, y in pts_w], np.int32)

    def roi_mask(self, frame_shape, margin_frac: float = 0.6) -> np.ndarray:
        h, w = frame_shape[:2]
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [self.roi_polygon(margin_frac)], 255)
        return mask

    # ------------------------------------------------------------- dibujo
    def draw_overlay(self, frame: np.ndarray, show_numbers: bool = True) -> np.ndarray:
        """Dibuja cuerdas (verde) y trastes (rojo) sobre el fotograma."""
        out = frame
        w = self.work_size[0]
        for s in self.strings:
            p1 = self.work_to_frame(0, s.y_at(0))
            p2 = self.work_to_frame(w, s.y_at(w))
            cv2.line(out, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 200, 0), 1)
        m = 0.5 * self.string_spacing
        for wire in self.wires:
            xw = wire["x"]
            ya = self.strings[0].y_at(xw) - m
            yb = self.strings[-1].y_at(xw) + m
            a = self.work_to_frame(xw, ya)
            b = self.work_to_frame(xw, yb)
            col = (0, 0, 255) if wire.get("observed", True) else (0, 140, 255)
            cv2.line(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), col, 1)
            if show_numbers and wire.get("n") is not None:
                cv2.putText(out, str(wire["n"]), (int(b[0]) + 2, int(b[1]) + 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
        return out
