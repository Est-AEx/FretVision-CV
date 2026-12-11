"""
event_fusion.py  (v3)

Combina las detecciones visuales con la validación de audio.

Reglas
------
* Si el audio no valida la ejecución, NO se genera evento.
* Si el audio valida y hay posiciones visuales válidas, se genera un evento.
* Varios dedos sobre una misma cuerda -> prevalece el traste de MAYOR número.
* Varias cuerdas detectadas -> se conservan todas (multiple_detection=True);
  no se interpreta como polifonía confirmada.

Sincronía: la cámara y el audio tienen latencias distintas, así que las
posiciones visuales se guardan en un buffer temporal y, cuando llega un onset,
se consolida la ventana [t - window_before, t + window_after] (el dedo ya está
puesto cuando suena la nota).
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Deque, Dict, Iterable, List, Optional, Tuple


def reduce_positions(positions: Iterable) -> Dict[int, int]:
    """{cuerda: traste} dejando el traste más alto por cuerda.

    Acepta objetos con atributos .string/.fret o pares (cuerda, traste).
    """
    out: Dict[int, int] = {}
    for p in positions:
        s, f = (p.string, p.fret) if hasattr(p, "string") else (p[0], p[1])
        if s not in out or f > out[s]:
            out[s] = f
    return out


def fuse_frame(audio_valid: bool, positions: Iterable) -> Optional[dict]:
    """Regla inmediata (un fotograma + decisión de audio)."""
    if not audio_valid:
        return None
    pos = reduce_positions(positions)
    if not pos:
        return None
    return {"positions": dict(sorted(pos.items())), "multiple_detection": len(pos) >= 2}


class EventFusion:
    def __init__(self, window_before: float = 0.30, window_after: float = 0.06,
                 min_ratio: float = 0.5, max_buffer_s: float = 3.0):
        self.window_before = float(window_before)
        self.window_after = float(window_after)
        self.min_ratio = float(min_ratio)
        self.max_buffer_s = float(max_buffer_s)
        self._buf: Deque[Tuple[float, Dict[int, int]]] = deque()

    @classmethod
    def from_config(cls, cfg: dict) -> "EventFusion":
        c = cfg or {}
        return cls(window_before=c.get("window_before", 0.30), window_after=c.get("window_after", 0.06),
                   min_ratio=c.get("min_ratio", 0.5))

    def push_visual(self, t: float, positions: Dict[int, int]) -> None:
        """Guarda lo visto en un fotograma ({} si no hubo dedos válidos)."""
        self._buf.append((float(t), dict(positions)))
        while self._buf and t - self._buf[0][0] > self.max_buffer_s:
            self._buf.popleft()

    def window_positions(self, t_onset: float) -> Tuple[Dict[int, int], int]:
        """{cuerda: traste} consolidado en la ventana del onset y nº de fotogramas usados.

        Por cuerda se toma el traste más votado (empate -> el mayor) y se exige
        que aparezca en al menos `min_ratio` de los fotogramas de la ventana.
        """
        frames = [p for (t, p) in self._buf
                  if t_onset - self.window_before <= t <= t_onset + self.window_after]
        n = len(frames)
        if n == 0:
            return {}, 0
        votes: Dict[int, List[int]] = {}
        for p in frames:
            for s, f in p.items():
                votes.setdefault(s, []).append(f)
        pos: Dict[int, int] = {}
        for s, frets in votes.items():
            if len(frets) / n < self.min_ratio:
                continue
            cnt = Counter(frets)
            top = max(cnt.values())
            pos[s] = max(f for f, c in cnt.items() if c == top)   # empate -> traste mayor
        return dict(sorted(pos.items())), n

    def on_audio(self, t_onset: float) -> Optional[dict]:
        """Consolida la ventana visual alrededor de un onset de audio (modo solo visual)."""
        pos, n = self.window_positions(t_onset)
        if not pos:
            return None
        return {"positions": pos, "multiple_detection": len(pos) >= 2,
                "time": float(t_onset), "n_frames": n}
