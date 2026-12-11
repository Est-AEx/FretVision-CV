"""
onset_detector.py  (v4)

Validación de ejecución por audio: SOLO decide si "sonó una nota".
No identifica notas ni posiciones (eso lo hace pitch_detector + note_resolver).

Criterio por bloque de audio:
    rms >= threshold  AND  (rms - rms_anterior) >= min_delta  AND  pasó el cooldown

El RMS se calcula sobre una VENTANA deslizante (por defecto 2048 muestras ~46 ms) que termina
en el bloque actual.  Con bloques de 512 muestras el RMS de un Mi grave (41 Hz, periodo 24 ms)
oscilaba entre bloques y generaba falsos ataques; con la ventana larga esa ondulación desaparece.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class Onset:
    time: float      # segundos (misma base de tiempo que se pase a process_block)
    rms: float
    delta: float


class OnsetDetector:
    def __init__(self, sample_rate: int = 44100, threshold: float = 0.025,
                 min_delta: float = 0.012, cooldown: float = 0.12, block_size: int = 512,
                 window: int = 2048):
        self.sample_rate = int(sample_rate)
        self.threshold = float(threshold)
        self.min_delta = float(min_delta)
        self.cooldown = float(cooldown)
        self.block_size = int(block_size)
        self.window = max(int(window), int(block_size))
        self.reset()

    @classmethod
    def from_config(cls, cfg: dict) -> "OnsetDetector":
        c = cfg or {}
        thr, dl = c.get("threshold", 0.025), c.get("min_delta", 0.012)
        thr = 0.025 if str(thr).lower() == "auto" else float(thr)
        dl = 0.012 if str(dl).lower() == "auto" else float(dl)
        return cls(sample_rate=c.get("sample_rate", 44100), threshold=thr, min_delta=dl,
                   cooldown=c.get("cooldown", 0.12), block_size=c.get("block_size", 512),
                   window=c.get("rms_window", 2048))

    def reset(self) -> None:
        self._prev_rms = 0.0
        self._last_onset = -1e9
        self.last_rms = 0.0
        self._buf = np.zeros(self.window, np.float32)

    @staticmethod
    def rms(block: np.ndarray) -> float:
        b = np.asarray(block, np.float32)
        if b.ndim > 1:
            b = b.mean(axis=1)
        return float(np.sqrt(np.mean(b * b))) if b.size else 0.0

    def _decide(self, r: float, t_start: float) -> Optional[Onset]:
        delta = r - self._prev_rms
        self._prev_rms = r
        self.last_rms = r
        if r >= self.threshold and delta >= self.min_delta and (t_start - self._last_onset) >= self.cooldown:
            self._last_onset = t_start
            return Onset(time=t_start, rms=r, delta=delta)
        return None

    def process_block(self, block: np.ndarray, t_start: float) -> Optional[Onset]:
        """Procesa un bloque en streaming. `t_start` = instante de su primera muestra."""
        b = np.asarray(block, np.float32)
        if b.ndim > 1:
            b = b.mean(axis=1)
        if len(b) >= self.window:
            self._buf = b[-self.window:].copy()
        else:
            self._buf = np.concatenate([self._buf[len(b):], b])
        r = float(np.sqrt(np.sum(self._buf * self._buf) / self.window))
        return self._decide(r, t_start)

    def rms_curve(self, samples: np.ndarray) -> np.ndarray:
        """RMS de la ventana que termina en cada bloque (mismo cálculo que process_block)."""
        x = np.asarray(samples, np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        bs = self.block_size
        n = len(x) // bs
        if n == 0:
            return np.zeros(0, np.float32)
        cs = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
        ends = (np.arange(n) + 1) * bs
        starts = np.maximum(0, ends - self.window)
        return np.sqrt((cs[ends] - cs[starts]) / self.window).astype(np.float32)

    def process_signal(self, samples: np.ndarray, t0: float = 0.0) -> List[Onset]:
        """Procesa una señal completa (offline) y devuelve todos los onsets."""
        self.reset()
        curve = self.rms_curve(samples)
        out: List[Onset] = []
        for i, r in enumerate(curve):
            o = self._decide(float(r), t0 + i * self.block_size / self.sample_rate)
            if o is not None:
                out.append(o)
        return out

    @staticmethod
    def suggest_thresholds(noise_samples: np.ndarray, play_samples: Optional[np.ndarray] = None,
                           block_size: int = 512) -> dict:
        """Sugiere umbrales a partir de una grabación de silencio (y otra tocando)."""
        det = OnsetDetector(block_size=block_size)
        noise = det.rms_curve(noise_samples)
        floor = float(np.percentile(noise, 95)) if noise.size else 0.0
        thr = max(0.01, 3.0 * floor)
        out = {"noise_p95": floor, "threshold": thr, "min_delta": max(0.005, 0.5 * thr)}
        if play_samples is not None:
            play = det.rms_curve(play_samples)
            if play.size:
                peak = float(np.percentile(play, 95))
                out["play_p95"] = peak
                out["threshold"] = float(min(thr, 0.5 * peak)) if peak > thr else thr
        return out
