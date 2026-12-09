
import numpy as np

def yin_pitch(samples, sample_rate, min_frequency=65.0, max_frequency=1400.0, threshold=0.15):
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if len(x) < 32:
        return None, 0.0
    x -= x.mean()
    if np.max(np.abs(x)) < 1e-8:
        return None, 0.0
    min_tau = max(2, int(sample_rate / max_frequency))
    max_tau = min(len(x) // 2, int(sample_rate / min_frequency))
    if max_tau <= min_tau:
        return None, 0.0
    diff = np.zeros(max_tau + 1)
    for tau in range(1, max_tau + 1):
        delta = x[:-tau] - x[tau:]
        diff[tau] = np.dot(delta, delta)
    cmnd = np.ones_like(diff)
    running = 0.0
    for tau in range(1, max_tau + 1):
        running += diff[tau]
        cmnd[tau] = diff[tau] * tau / (running + 1e-12)
    candidates = np.where(cmnd[min_tau:max_tau+1] < threshold)[0]
    tau = int(candidates[0] + min_tau) if len(candidates) else int(np.argmin(cmnd[min_tau:max_tau+1]) + min_tau)
    while tau + 1 <= max_tau and cmnd[tau+1] < cmnd[tau]:
        tau += 1
    confidence = float(max(0, min(1, 1 - cmnd[tau])))
    if confidence < 0.2:
        return None, confidence
    return float(sample_rate / tau), confidence

def frequency_to_midi(freq):
    if freq <= 0:
        raise ValueError("Frequency must be positive")
    return float(69 + 12 * np.log2(freq / 440.0))
