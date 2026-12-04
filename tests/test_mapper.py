"""(x, y) conocidos -> (cuerda, traste) esperados sobre una reticula fija."""
from tablature.utils.geometry import index_between_lines, next_line_behind
from tablature.types import FretboardGrid
from tablature.fusion.mapper import map_position  # TODO(m4): implementar

GRID = FretboardGrid(
    fret_x=[100 * i for i in range(1, 13)],
    string_y=[50 + 40 * i for i in range(4)],
    tuning_hz=[41.2, 55.0, 73.42, 98.0],
    scale_mm=863.6,
    fret_range=(0, 12),
)

def test_band_lookup():
    assert index_between_lines(51, GRID.string_y) == 0
    assert index_between_lines(95, GRID.string_y) == 1
    assert index_between_lines(171, GRID.string_y) == 3

def test_next_line_behind():
    xs = GRID.fret_x
    assert next_line_behind(150.0, xs) == 1
    assert next_line_behind(50.0, xs) == 0
    assert next_line_behind(1300.0, xs) is None

def test_expected_hz():
    assert abs(GRID.expected_hz(0, 12) - GRID.tuning_hz[0] * 2) < 1e-6
