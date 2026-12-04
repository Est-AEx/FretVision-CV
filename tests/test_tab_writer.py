"""El TabWriter debe acumular columnas correctamente."""
from tablature.types import NoteEvent
from tablature.notation.tab_writer import TabWriter

def test_two_notes_render():
    w = TabWriter(4, ["G", "D", "A", "E"])
    w.add(NoteEvent(t=0.0, string=0, fret=3, finger=0, measured_hz=123.5, confidence=.9))
    w.add(NoteEvent(t=0.5, string=2, fret=5, finger=1, measured_hz=110.0, confidence=.9))
    out = w.render()
    assert out.count("\n") == 3
    assert "3" in out.splitlines()[0]
