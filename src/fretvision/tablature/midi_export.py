"""
midi_export.py

Escritor MIDI mínimo (formato 0, una pista) sin dependencias externas.

notes: lista de (inicio_s, duracion_s, nota_midi, velocidad 1..127)
El tiempo se escribe en segundos reales usando un tempo fijo (por defecto 120 BPM):
1 negra = 0.5 s -> los tiempos del MIDI coinciden con los del vídeo.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import List, Sequence, Tuple, Union

TICKS_PER_BEAT = 480


def _vlq(n: int) -> bytes:
    n = max(0, int(n))
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def write_midi(path: Union[str, Path], notes: Sequence[Tuple[float, float, int, int]],
               tempo_bpm: float = 120.0, program: int = 33, track_name: str = "FretVision bass") -> Path:
    """program: nº GM 1..128 (33 = Electric Bass (finger), 34 = (pick), 35 = fretless)."""
    sec_to_tick = TICKS_PER_BEAT * tempo_bpm / 60.0
    events = []   # (tick, orden, bytes)
    for start, dur, note, vel in notes:
        a = int(round(start * sec_to_tick))
        b = max(a + 1, int(round((start + dur) * sec_to_tick)))
        note = int(max(0, min(127, note)))
        vel = int(max(1, min(127, vel)))
        events.append((a, 1, bytes([0x90, note, vel])))
        events.append((b, 0, bytes([0x80, note, 0])))
    events.sort(key=lambda e: (e[0], e[1]))      # note_off antes que note_on en el mismo tick

    trk = bytearray()
    name = track_name.encode("ascii", "ignore")
    trk += b"\x00\xFF\x03" + _vlq(len(name)) + name
    mpqn = int(round(60_000_000 / tempo_bpm))
    trk += b"\x00\xFF\x51\x03" + mpqn.to_bytes(3, "big")
    trk += b"\x00" + bytes([0xC0, max(0, min(127, program - 1))])
    last = 0
    for tick, _, data in events:
        trk += _vlq(tick - last) + data
        last = tick
    trk += b"\x00\xFF\x2F\x00"

    data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, TICKS_PER_BEAT) + b"MTrk" + struct.pack(">I", len(trk)) + bytes(trk)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def read_midi_notes(path: Union[str, Path]) -> List[Tuple[int, int, int]]:
    """Lector mínimo para verificación: [(tick_inicio, tick_fin, nota)]."""
    b = Path(path).read_bytes()
    assert b[:4] == b"MThd"
    i = 14
    assert b[i:i + 4] == b"MTrk"
    ln = struct.unpack(">I", b[i + 4:i + 8])[0]
    p, end, tick, running = i + 8, i + 8 + ln, 0, 0
    on, out = {}, []

    def vlq(p):
        v = 0
        while True:
            c = b[p]
            p += 1
            v = (v << 7) | (c & 0x7F)
            if not c & 0x80:
                return v, p

    while p < end:
        d, p = vlq(p)
        tick += d
        st = b[p]
        if st == 0xFF:
            ln2, p2 = vlq(p + 2)
            p = p2 + ln2
            continue
        if st & 0x80:
            running = st
            p += 1
        kind = running & 0xF0
        if kind in (0x80, 0x90):
            n, v = b[p], b[p + 1]
            p += 2
            if kind == 0x90 and v > 0:
                on[n] = tick
            elif n in on:
                out.append((on.pop(n), tick, n))
        elif kind in (0xC0, 0xD0):
            p += 1
        else:
            p += 2
    return out
