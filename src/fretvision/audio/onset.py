
import numpy as np

def rms_energy(samples):
    x = np.asarray(samples, dtype=float)
    return float(np.sqrt(np.mean(x*x))) if x.size else 0.0

def detect_energy_onset(samples, previous_rms, ratio=2.5, floor=0.005):
    current = rms_energy(samples)
    return current > floor and current > max(floor, previous_rms * ratio)
