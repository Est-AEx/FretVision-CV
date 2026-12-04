"""Tablatura ASCII incremental: append de cada NoteEvent confirmado."""
from ..types import NoteEvent


class TabWriter:
    """Escribe la tab linea a linea conforme llegan notas confirmadas."""

    def __init__(self, n_strings: int, tuning_names: list[str]):
        self.n_strings = n_strings
        self.lines: list[list[str]] = [[] for _ in range(n_strings)]
        self.names = tuning_names

    def add(self, ev: NoteEvent, column_width: int = 3) -> None:
        col = max(len(l) for l in self.lines)
        for s in range(self.n_strings):
            cell = str(ev.fret).ljust(column_width) if s == ev.string else "-" * column_width
            self.lines[s].extend(["-" * (col - len(self.lines[s])), cell])

    def render(self) -> str:
        return "\n".join(f"{n}|{''.join(l)}" for n, l in zip(self.names, self.lines))
