"""
contact_tracker.py

Estabiliza los contactos dedo-diapasón entre fotogramas: un (cuerda, traste)
solo se considera "activo" tras `min_hits` apariciones y se mantiene hasta
`max_misses` fotogramas sin verse.  Evita parpadeos de la segmentación HSV.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from fretvision.vision.fretboard_model import FretPosition


class ContactTracker:
    def __init__(self, min_hits: int = 2, max_misses: int = 3):
        self.min_hits = int(min_hits)
        self.max_misses = int(max_misses)
        self._state: Dict[Tuple[int, int], list] = {}

    @classmethod
    def from_config(cls, cfg: dict) -> "ContactTracker":
        c = cfg or {}
        return cls(c.get("min_hits", 2), c.get("max_misses", 3))

    def reset(self) -> None:
        self._state.clear()

    def update(self, positions: List[FretPosition]) -> List[FretPosition]:
        seen: Dict[Tuple[int, int], FretPosition] = {}
        for p in positions:
            if p is not None:
                seen.setdefault((p.string, p.fret), p)
        for key, p in seen.items():
            st = self._state.setdefault(key, [0, 0, p])
            st[0] += 1
            st[1] = 0
            st[2] = p
        for key in list(self._state):
            if key not in seen:
                st = self._state[key]
                st[1] += 1
                if st[1] > self.max_misses:
                    del self._state[key]
        return [st[2] for st in self._state.values() if st[0] >= self.min_hits and st[1] <= self.max_misses]
