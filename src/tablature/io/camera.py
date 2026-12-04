"""Captura de video en hilo propio con buffer acotado (politica drop-old).

TODO(m1): abrir dispositivo con cv2.VideoCapture(index, cv2.CAP_V4L2),
bajar a proc_width/proc_height, poner CAP_PROP_BUFFERSIZE=1,
leer en bucle en un threading.Thread y encolar solo el frame mas reciente
en una queue.Queue(maxsize=config.camera.thread_buffer).
Debe exponer: iterador de frames con timestamp perf_counter(), close().
Documentar WSL: acceso via usbipd-win (ver docs/setup.md).
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class FramePacket:
    t: float          # timestamp monotonic de captura
    image: np.ndarray  # BGR a resolucion de procesamiento
