"""
media_io.py

Entrada/salida de vídeo con ffmpeg:
  * localizar ffmpeg (sistema o paquete `imageio-ffmpeg`)
  * extraer el audio de mp4 / MTS / mov / mkv ... a un wav mono
  * comprobar que OpenCV puede leer el vídeo (y transcodificar si no, p. ej. algunos MTS)
  * pegar el audio original a la copia anotada del vídeo
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import cv2

FFMPEG_HELP = ("No se encontró ffmpeg. Instálalo con:  sudo apt install ffmpeg   "
               "o:  pip install imageio-ffmpeg")


def find_ffmpeg() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _run(cmd, timeout=None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)


def has_audio_stream(video: str) -> Optional[bool]:
    ff = find_ffmpeg()
    if ff is None:
        return None
    r = _run([ff, "-hide_banner", "-i", str(video)])
    return "Audio:" in (r.stderr or "")


def extract_audio(video: str, out_wav: str, sr: int = 44100) -> Path:
    """Extrae la primera pista de audio a wav mono PCM16."""
    ff = find_ffmpeg()
    if ff is None:
        raise RuntimeError(FFMPEG_HELP)
    Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
    r = _run([ff, "-y", "-v", "error", "-i", str(video), "-vn", "-map", "0:a:0", "-ac", "1",
              "-ar", str(sr), "-c:a", "pcm_s16le", str(out_wav)])
    if r.returncode != 0 or not Path(out_wav).exists():
        raise RuntimeError(f"No se pudo extraer el audio de {video}:\n{r.stderr[-600:]}")
    return Path(out_wav)


def video_info(video: str) -> Tuple[int, int, float, int]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV no puede abrir {video}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return w, h, fps, n


def ensure_readable(video: str, workdir: str) -> str:
    """Devuelve una ruta que OpenCV pueda leer (transcodifica con ffmpeg si hace falta)."""
    cap = cv2.VideoCapture(str(video))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if ok:
        return str(video)
    ff = find_ffmpeg()
    if ff is None:
        raise RuntimeError(f"OpenCV no puede leer {video} y no hay ffmpeg para transcodificar. {FFMPEG_HELP}")
    out = str(Path(workdir) / (Path(video).stem + "_transcoded.mp4"))
    Path(workdir).mkdir(parents=True, exist_ok=True)
    print(f"OpenCV no pudo leer {video}; transcodificando a {out} ...")
    r = _run([ff, "-y", "-v", "error", "-i", str(video), "-an", "-c:v", "libx264", "-preset", "veryfast",
              "-crf", "18", "-pix_fmt", "yuv420p", out])
    if r.returncode != 0:
        raise RuntimeError(f"Falló la transcodificación:\n{r.stderr[-600:]}")
    return out


def mux_audio(silent_video: str, source_media: str, out_path: str, crf: int = 20) -> bool:
    """Crea out_path = vídeo anotado + audio de source_media.  Devuelve True si hay audio."""
    ff = find_ffmpeg()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if ff is None:
        shutil.copyfile(silent_video, out_path)
        print("AVISO: sin ffmpeg el vídeo de salida queda sin audio. " + FFMPEG_HELP)
        return False
    base = [ff, "-y", "-v", "error", "-i", str(silent_video), "-i", str(source_media),
            "-map", "0:v:0", "-map", "1:a:0?"]
    r = _run(base + ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
                     "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_path)])
    if r.returncode != 0:
        r = _run(base + ["-c:v", "copy", "-c:a", "aac", "-shortest", str(out_path)])
    if r.returncode != 0:
        shutil.copyfile(silent_video, out_path)
        print("AVISO: no se pudo pegar el audio:", r.stderr[-300:])
        return False
    return bool(has_audio_stream(out_path))
