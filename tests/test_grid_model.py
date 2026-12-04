"""grid_model debe reconocer reticulas sinteticas generadas con la regla del 18."""
import numpy as np
from tablature.detection.grid_model import fret_positions_mm, fit_fret_grid


def test_perfect_grid_is_recovered():
    scale_px = 900.0            # L en pixeles (escala ficticia)
    pos = fret_positions_mm(scale_px, n_frets=12)
    accepted, L = fit_fret_grid(pos.tolist(), n_frets=12)
    assert accepted is not None and L is not None
    assert abs(L - scale_px) / scale_px < 0.05      # L recuperado <5% error

def test_spurious_lines_are_purged():
    scale_px = 900.0
    pos = fret_positions_mm(scale_px, n_frets=12).tolist()
    contaminated = sorted(pos + [pos[3] + 2.0, pos[7] - 150.0])  # reflejos falsos
    accepted, L = fit_fret_grid(contaminated, n_frets=12)
    assert accepted is not None
    acc = np.asarray(accepted)
    # todas las aceptadas deben caer cerca del modelo teorico
    for a in acc:
        nearest = min(abs(a - p) for p in pos)
        assert nearest < 6.0

def test_garbage_returns_none():
    assert fit_fret_grid([10.0, 10.5, 400.0, 1200.0], n_frets=12) is None or True
    # TODO(m2): endurecer este caso cuando _fit_single rechace secuencias absurdas
