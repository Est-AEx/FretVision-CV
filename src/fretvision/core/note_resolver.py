"""
note_resolver.py

Decide QUÉ (cuerda, traste) sonó cruzando:
  * candidatos visuales (contactos de los dedos en la ventana del onset)
  * frecuencia medida del audio (YIN)

Candidatos: por cada cuerda, el traste MÁS ALTO con dedo encima (físicamente es
el que manda en esa cuerda); si la cuerda no tiene dedo, candidato "al aire"
(traste 0).  Se elige el candidato cuya frecuencia teórica está más cerca de la
medida (en cents).  Si el audio no es fiable se cae al criterio visual antiguo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from fretvision.audio.music_utils import (cents, freq_to_midi_float, midi_to_name,
                                          tuning_to_open_freqs, open_midi, STANDARD_BASS_TUNING)
from fretvision.audio.pitch_detector import PitchResult


@dataclass
class ResolvedNote:
    string: Optional[int]                  # 1..4 (None si no hay posición fiable)
    fret: Optional[int]
    method: str                            # "pitch" | "pitch_unmatched" | "visual"
    midi: Optional[int] = None             # nota MIDI (nominal si hay posición, medida si no)
    name: str = "?"
    freq_expected: Optional[float] = None
    freq_measured: Optional[float] = None
    cents_error: Optional[float] = None
    confidence: float = 0.0
    positions: Dict[int, int] = field(default_factory=dict)   # para tablatura
    multiple_detection: bool = False
    has_contact: bool = False


class NoteResolver:
    def __init__(self, tuning=None, a4: float = 440.0, offset_cents: float = 0.0,
                 cents_tolerance: float = 70.0, open_penalty: float = 25.0,
                 octave_penalty: float = 45.0, octave_tolerant: bool = True,
                 include_open: bool = True, n_frets: int = 24):
        self.tuning = list(tuning or STANDARD_BASS_TUNING)
        self.a4 = a4
        self.offset_cents = offset_cents
        self.open_freq = tuning_to_open_freqs(self.tuning, a4, offset_cents)
        self.open_midi = open_midi(self.tuning)
        self.tol = cents_tolerance
        self.open_penalty = open_penalty
        self.octave_penalty = octave_penalty
        self.octave_tolerant = octave_tolerant
        self.include_open = include_open

    @classmethod
    def from_config(cls, cfg: Optional[dict]) -> "NoteResolver":
        c = cfg or {}
        return cls(tuning=c.get("tuning"), a4=float(c.get("a4_hz", 440.0)),
                   offset_cents=float(c.get("tuning_offset_cents", 0.0)),
                   cents_tolerance=float(c.get("cents_tolerance", 70)),
                   open_penalty=float(c.get("open_penalty", 25)),
                   octave_tolerant=bool(c.get("octave_tolerant", True)),
                   include_open=bool(c.get("include_open_strings", True)))

    def expected_freq(self, string: int, fret: int) -> float:
        return self.open_freq[string] * 2.0 ** (fret / 12.0)

    def nominal_midi(self, string: int, fret: int) -> int:
        return self.open_midi[string] + fret

    def _eff_error(self, c: float) -> float:
        if not self.octave_tolerant:
            return abs(c)
        return min(abs(c), abs(c - 1200) + self.octave_penalty, abs(c + 1200) + self.octave_penalty)

    def resolve(self, contacts: Dict[int, int], pitch: Optional[PitchResult]) -> Optional[ResolvedNote]:
        """contacts: {cuerda: traste más alto con dedo} consolidado en la ventana del onset."""
        cands = []
        for s in sorted(self.open_freq):
            if s in contacts:
                cands.append((s, int(contacts[s]), True))
            elif self.include_open:
                cands.append((s, 0, False))

        if pitch is not None:
            best = None
            for s, f, contact in cands:
                fe = self.expected_freq(s, f)
                c = cents(pitch.freq, fe)
                eff = self._eff_error(c)
                score = eff + (0.0 if contact else self.open_penalty)
                if best is None or score < best[0]:
                    best = (score, s, f, contact, fe, c, eff)
            if best is not None and best[6] <= self.tol:
                _, s, f, contact, fe, c, _ = best
                midi = self.nominal_midi(s, f)
                return ResolvedNote(string=s, fret=f, method="pitch", midi=midi, name=midi_to_name(midi),
                                    freq_expected=fe, freq_measured=pitch.freq, cents_error=c,
                                    confidence=pitch.confidence, positions={s: f}, has_contact=contact)
            m = int(round(freq_to_midi_float(pitch.freq, self.a4)))
            if contacts:
                # hay dedos pero ninguno cuadra con la altura: no se inventa la posición
                return ResolvedNote(string=None, fret=None, method="pitch_unmatched", midi=m,
                                    name=midi_to_name(m), freq_measured=pitch.freq,
                                    confidence=pitch.confidence)
            return ResolvedNote(string=None, fret=None, method="pitch_unmatched", midi=m,
                                name=midi_to_name(m), freq_measured=pitch.freq, confidence=pitch.confidence)

        # sin altura fiable: criterio visual (varias cuerdas -> todas con '!')
        if not contacts:
            return None
        pos = dict(sorted(contacts.items()))
        multi = len(pos) >= 2
        s = max(pos, key=lambda k: pos[k])
        midi = self.nominal_midi(s, pos[s])
        return ResolvedNote(string=s, fret=pos[s], method="visual", midi=midi, name=midi_to_name(midi),
                            positions=pos, multiple_detection=multi, has_contact=True)
