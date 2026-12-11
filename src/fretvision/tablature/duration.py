"""
duration.py

Duración aproximada de cada nota a partir del tiempo que pasa hasta la
siguiente nota (intervalo entre ataques, IOI).  No se mide la duración real del
sonido: solo "cuánto tardó en sonar la siguiente".

    dur = min(IOI * legato, max_duration)      (mínimo min_duration)
    última nota -> last_duration
"""

from __future__ import annotations

from typing import List, Optional, Sequence


def assign_durations(times: Sequence[float], legato: float = 0.95, max_duration: float = 2.0,
                     min_duration: float = 0.06, last_duration: float = 0.5) -> List[float]:
    t = list(times)
    out: List[float] = []
    for i, ti in enumerate(t):
        if i + 1 < len(t):
            ioi = max(0.0, t[i + 1] - ti)
            d = min(ioi * legato, max_duration)
        else:
            d = last_duration
        out.append(max(min_duration, d))
    return out


def estimate_bpm(times: Sequence[float]) -> Optional[float]:
    """Tempo orientativo (BPM) tomando la mediana de los IOI como una corchea/negra razonable."""
    t = sorted(times)
    if len(t) < 3:
        return None
    iois = [b - a for a, b in zip(t[:-1], t[1:]) if b - a > 0.08]
    if not iois:
        return None
    iois.sort()
    med = iois[len(iois) // 2]
    bpm = 60.0 / med
    while bpm > 180:
        bpm /= 2
    while bpm < 60:
        bpm *= 2
    return round(bpm, 1)
