"""Modelo geometrico del diapason: regla del 18 / temperamento igual.

Distancia acumulada del traste n desde la cejuela:
    d(n, L) = L * (1 - 2**(-n/12))

Uso: fit_fret_grid() ajusta L y purga falsos positivos de Hough;
build_grid() construye el FretboardGrid con cuerdas equiespaciadas.
"""
from __future__ import annotations

import itertools
import numpy as np

from ..types import FretboardGrid


def fret_positions_mm(scale_mm: float, n_frets: int) -> np.ndarray:
    """Distancias teoricas d(n, L) para trastes 1..n_frets (en mm)."""
    n = np.arange(1, n_frets + 1)
    return scale_mm * (1.0 - 2.0 ** (-n / 12.0))


def _fit_single(x_sorted: np.ndarray, start_fret: int) -> tuple[float, float]:
    """Ajusta L minimizando |x_obs - d(n, L)| para n consecutivos desde start_fret.
    Devuelve (L_px, rmse_px)."""
    n = np.arange(start_fret, start_fret + len(x_sorted))
    # d(n, L) = L * k_n  es lineal en L -> minimo cuadrado cerrado:
    k = 1.0 - 2.0 ** (-n / 12.0)
    L = float(np.dot(k, x_sorted) / np.dot(k, k))
    resid = x_sorted - L * k
    return L, float(np.sqrt(np.mean(resid ** 2)))


def fit_fret_grid(detected_x: list[float], n_frets: int,
                  tolerance_px: float = 4.0) -> tuple[np.ndarray, float] | None:
    """Depura detecciones de Hough contra el modelo geometrico.

    Recibe posiciones x de lineas candidatas (ordenadas, en px, imagen
    rectificada) y devuelve (posiciones aceptadas, L_px) o None si ningun
    ajuste supera la tolerancia.

    Estrategia: probar todo inicio consecutivo de secuencia; el traste 0
    (cejuela) debe estar en el extremo bajo de x. TODO(m2): RANSAC si Hough
    produce muchas lineas espurias.
    """
    x = np.sort(np.asarray(detected_x, dtype=float))
    best: tuple[np.ndarray, float, float] | None = None  # (residuo, x_fit, L)
    max_len = min(n_frets, len(x))
    for length in range(max_len, 2, -1):          # secuencias mas largas primero
        for start in range(0, len(x) - length + 1):
            seg = x[start:start + length]
            for sf in (1, 2):                     # puede faltar el traste 1
                if sf + length - 1 > n_frets:
                    continue
                L, rmse = _fit_single(seg, sf)
                if rmse < tolerance_px and (best is None or rmse < best[0]):
                    best = (rmse, seg, L)
        if best is not None:
            break
    if best is None:
        return None
    return best[1], best[2]


def build_grid(fret_x: np.ndarray, L_px: float, config: dict) -> FretboardGrid:
    """Construye la reticula final: trastes aceptados + cuerdas equiespaciadas.

    TODO(m2): las cuerdas provienen de los bordes del diapason detectados
    (vista cenital); aqui se asume el espaciado medio del instrumento.
    """
    n_strings = int(config["strings"])
    string_y = np.linspace(config["string_top_px"], config["string_bottom_px"],
                           n_strings).tolist()
    return FretboardGrid(
        fret_x=fret_x.tolist(),
        string_y=string_y,
        tuning_hz=list(config["tuning_hz"]),
        scale_mm=float(config["scale_mm"]),
        fret_range=tuple(config.get("fret_range", (0, 12))),
    )
