"""
pitch_detector.py

Frecuencia fundamental de UNA nota de bajo (monofónico).

Método principal: YIN (diferencia normalizada en el dominio del tiempo,
calculada con FFT).  Es más rápido y preciso que una STFT para frecuencias tan
graves (con una STFT de 100 ms la resolución es de ~10 Hz, y entre dos trastes
del Mi grave solo hay 2.4 Hz).  Si YIN no es fiable se prueba un espectro
(HPS: producto de espectro armónico) como plan B.

Uso típico:  analyze_note(samples, sr, t_onset, next_onset)  -> PitchResult | None
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class PitchResult:
    freq: float          # Hz
    confidence: float    # 0..1 (1 - aperiodicidad YIN, o calidad del pico HPS)
    method: str          # "yin" | "hps"
    t_start: float = 0.0
    t_end: float = 0.0


def yin(frame: np.ndarray, sr: int, fmin: float = 35.0, fmax: float = 520.0,
        threshold: float = 0.15) -> Optional[PitchResult]:
    x = np.asarray(frame, np.float64)
    x = x - x.mean()
    tau_max = int(sr / fmin) + 1
    tau_min = max(2, int(sr / fmax))
    W = len(x) - tau_max
    if W < 2 * tau_min or W < 512:
        return None
    if float(np.max(np.abs(x))) < 1e-6:
        return None
    nfft = 1 << int(np.ceil(np.log2(len(x) + W)))
    a = np.fft.rfft(x[:W], nfft)
    b = np.fft.rfft(x, nfft)
    corr = np.fft.irfft(b * np.conj(a), nfft)[:tau_max + 1]
    cs = np.concatenate([[0.0], np.cumsum(x * x)])
    e0 = cs[W]
    taus = np.arange(tau_max + 1)
    e_tau = cs[taus + W] - cs[taus]
    d = e0 + e_tau - 2.0 * corr
    d[0] = 0.0
    cm = np.cumsum(d[1:])
    cmnd = np.ones_like(d)
    cmnd[1:] = d[1:] * taus[1:] / np.maximum(cm, 1e-12)
    # primer mínimo por debajo del umbral
    tau = None
    t = tau_min
    while t < tau_max:
        if cmnd[t] < threshold:
            while t + 1 < tau_max and cmnd[t + 1] < cmnd[t]:
                t += 1
            tau = t
            break
        t += 1
    if tau is None:
        tau = int(np.argmin(cmnd[tau_min:tau_max])) + tau_min
        if cmnd[tau] > 0.5:
            return None
    # interpolación parabólica
    if 1 <= tau < tau_max:
        y0, y1, y2 = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
        den = y0 - 2 * y1 + y2
        shift = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
        tau_f = tau + float(np.clip(shift, -1, 1))
    else:
        tau_f = float(tau)
    freq = sr / tau_f
    conf = float(np.clip(1.0 - cmnd[tau], 0.0, 1.0))
    return PitchResult(freq=float(freq), confidence=conf, method="yin")


def hps(frame: np.ndarray, sr: int, fmin: float = 35.0, fmax: float = 520.0,
        n_harm: int = 4) -> Optional[PitchResult]:
    x = np.asarray(frame, np.float64)
    if len(x) < 1024:
        return None
    x = (x - x.mean()) * np.hanning(len(x))
    nfft = 1 << int(np.ceil(np.log2(len(x) * 4)))
    spec = np.abs(np.fft.rfft(x, nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    prod = spec.copy()
    for h in range(2, n_harm + 1):
        dec = spec[::h]
        prod[:len(dec)] *= dec
        prod[len(dec):] = 0
    band = (freqs >= fmin) & (freqs <= fmax)
    if not band.any():
        return None
    idx = np.where(band)[0]
    i = idx[int(np.argmax(prod[idx]))]
    if prod[i] <= 0:
        return None
    if 1 <= i < len(prod) - 1:
        y0, y1, y2 = np.log(prod[i - 1] + 1e-30), np.log(prod[i] + 1e-30), np.log(prod[i + 1] + 1e-30)
        den = y0 - 2 * y1 + y2
        shift = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
    else:
        shift = 0.0
    f = float(freqs[i] + np.clip(shift, -1, 1) * (freqs[1] - freqs[0]))
    ratio = float(prod[i] / (np.median(prod[idx]) + 1e-30))
    conf = float(np.clip(np.log10(max(ratio, 1.0)) / 6.0, 0.0, 1.0))
    return PitchResult(freq=f, confidence=conf, method="hps")


def analyze_note(samples: np.ndarray, sr: int, t_onset: float, t_next_onset: Optional[float] = None,
                 skip: float = 0.04, window: float = 0.16, fmin: float = 35.0, fmax: float = 520.0,
                 min_confidence: float = 0.6) -> Optional[PitchResult]:
    """Estima la altura de la nota que empieza en `t_onset` (segundos del audio).

    Salta `skip` s de ataque y usa hasta `window` s, sin invadir la siguiente nota.
    """
    tau_max = int(sr / fmin) + 1
    start = int((t_onset + skip) * sr)
    want = tau_max + int(window * sr)
    end = start + want
    if t_next_onset is not None:
        end = min(end, int((t_next_onset - 0.005) * sr))
    end = min(end, len(samples))
    if start < 0 or end - start < tau_max + 600:
        return None
    seg = samples[start:end]
    res = yin(seg, sr, fmin, fmax)
    if res is None or res.confidence < min_confidence:
        alt = hps(seg, sr, fmin, fmax)
        if alt is not None and (res is None or alt.confidence > res.confidence):
            res = alt
    if res is None:
        return None
    res.t_start, res.t_end = start / sr, end / sr
    return res
