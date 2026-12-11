"""
audio_input.py

Captura de micrófono en vivo con `sounddevice` (opcional).  Cada bloque se
entrega en una cola con su marca de tiempo (time.monotonic) para poder
alinearlo con los fotogramas de la cámara.

NOTA WSL2: el micrófono puede no estar disponible.  Alternativa fiable:
grabar un .wav en Windows y usar el modo offline (--video / --wav).
"""

from __future__ import annotations

import queue
import time
import wave
from typing import List, Optional, Tuple

import numpy as np

try:  # pragma: no cover
    import sounddevice as sd
except Exception:  # PortAudio ausente, etc.
    sd = None


def list_devices() -> str:
    if sd is None:
        return "sounddevice/PortAudio no disponible."
    return str(sd.query_devices())


def read_wav(path: str) -> Tuple[np.ndarray, int]:
    """Lee un WAV PCM (8/16/24/32 bits) y devuelve (mono float32 [-1,1], sample_rate)."""
    with wave.open(path, "rb") as wf:
        n_ch, sw, sr, n = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        raw = wf.readframes(n)
    if sw == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v & 0x800000, v - 0x1000000, v)
        x = v.astype(np.float32) / 8388608.0
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Ancho de muestra no soportado: {sw}")
    if n_ch > 1:
        x = x.reshape(-1, n_ch).mean(axis=1)
    return x, sr


def write_wav(path: str, samples: np.ndarray, sr: int) -> None:
    x = np.clip(np.asarray(samples, np.float32), -1, 1)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((x * 32767).astype("<i2").tobytes())


class AudioInput:
    """Flujo de micrófono -> cola de (t_inicio_bloque, bloque)."""

    def __init__(self, sample_rate: int = 44100, block_size: int = 512,
                 device: Optional[object] = None, latency_offset: float = 0.0):
        if sd is None:
            raise RuntimeError("sounddevice/PortAudio no disponible. Usa el modo offline con --wav.")
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.device = device
        self.latency_offset = latency_offset
        self.q: "queue.Queue[Tuple[float, np.ndarray]]" = queue.Queue(maxsize=2000)
        self._stream = None

    def _callback(self, indata, frames, time_info, status):  # pragma: no cover
        t_end = time.monotonic()
        t_start = t_end - frames / self.sample_rate - self.latency_offset
        try:
            self.q.put_nowait((t_start, indata[:, 0].copy()))
        except queue.Full:
            pass

    def start(self) -> None:  # pragma: no cover
        self._stream = sd.InputStream(samplerate=self.sample_rate, blocksize=self.block_size,
                                      channels=1, dtype="float32", device=self.device,
                                      callback=self._callback)
        self._stream.start()

    def stop(self) -> None:  # pragma: no cover
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def drain(self) -> List[Tuple[float, np.ndarray]]:
        out = []
        while True:
            try:
                out.append(self.q.get_nowait())
            except queue.Empty:
                return out
