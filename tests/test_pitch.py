
import numpy as np
from fretvision.audio.pitch import yin_pitch, frequency_to_midi

def test_yin_detects_a440():
    sr = 44100
    t = np.arange(sr // 2) / sr
    pitch, confidence = yin_pitch(.7 * np.sin(2*np.pi*440*t), sr, 100, 800)
    assert pitch is not None and abs(pitch - 440) < 5
    assert confidence > .2

def test_a440_midi():
    assert abs(frequency_to_midi(440) - 69) < 1e-8
