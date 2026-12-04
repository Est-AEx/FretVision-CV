"""Utilidades geometricas: interpolacion entre lineas, distancia punto-segmento."""
import numpy as np


def index_between_lines(y: float, ys: list[float]) -> int:
    """Indice de la banda (0-based) en la que cae y, dado un listado ordenado
    de lineas equiespaciadas (para cuerdas). Extrapola en extremos."""
    ys_arr = np.asarray(ys)
    if len(ys_arr) < 2:
        return 0
    step = float(np.mean(np.diff(ys_arr)))
    if step == 0:
        return 0
    return int(np.clip(round((y - ys_arr[0]) / step), 0, len(ys_arr) - 1)


def next_line_behind(x: float, xs: list[float]) -> int | None:
    """Indice del primer traste cuya linea queda DETRAS del punto x
    (x mayor, hacia el puente). None si esta antes de todos."""
    for i, xv in enumerate(xs):
        if x <= xv:
            return i          # traste i: su limite de sonorizacion
    return None
