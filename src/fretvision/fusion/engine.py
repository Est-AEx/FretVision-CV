
from dataclasses import dataclass
from fretvision.audio.pitch import frequency_to_midi

@dataclass
class NoteHypothesis:
    timestamp_ns: int
    frequency_hz: float | None
    confidence: float
    midi: int | None = None
    string_index: int | None = None
    fret: int | None = None

def fuse_observations(timestamp_ns, frequency_hz, confidence, visual_string_index=None):
    midi = None
    if frequency_hz is not None and confidence >= 0.2:
        midi = int(round(frequency_to_midi(frequency_hz)))
    return NoteHypothesis(timestamp_ns, frequency_hz, float(confidence),
                          midi=midi, string_index=visual_string_index)
