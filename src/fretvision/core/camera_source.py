"""
camera_source.py

Apertura de cámara SIN tocar `single_camera.py` ni su configuración.
Lee `camera.active` (external | hp) de config/single_camera.yaml y busca la
ruta del dispositivo; si no la encuentra usa las rutas conocidas del proyecto.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2

KNOWN_DEVICES = {
    "external": ("/dev/v4l/by-id/usb-Web_Cam_AC-933056_Web_Cam_AC-933056_SN0001-video-index0", 1920, 1080),
    "hp": ("/dev/v4l/by-id/usb-DPGJR0B5AKQC1B_HP_Wide_Vision_HD_Camera_0001-video-index0", 1280, 720),
}


def _find_device(node, active: str, depth: int = 0) -> Optional[str]:
    """Busca recursivamente una ruta /dev/... asociada a la clave `active`."""
    if depth > 6:
        return None
    if isinstance(node, dict):
        for k, v in node.items():
            if str(k) == active:
                if isinstance(v, str) and v.startswith("/dev/"):
                    return v
                if isinstance(v, dict):
                    for vv in v.values():
                        if isinstance(vv, str) and vv.startswith("/dev/"):
                            return vv
        for v in node.values():
            r = _find_device(v, active, depth + 1)
            if r:
                return r
    return None


def resolve_camera(config_path: Optional[str] = None, active: Optional[str] = None) -> Tuple[str, int, int, str]:
    """Devuelve (dispositivo, ancho, alto, nombre_activo)."""
    cfg = {}
    if config_path and Path(config_path).exists():
        try:
            import yaml
            cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
        except Exception:
            cfg = {}
    act = active or (cfg.get("camera", {}) or {}).get("active") or "external"
    dev = _find_device(cfg, act)
    kd, kw, kh = KNOWN_DEVICES.get(act, KNOWN_DEVICES["external"])
    return dev or kd, kw, kh, act


_PROPS = {
    "brightness": cv2.CAP_PROP_BRIGHTNESS, "contrast": cv2.CAP_PROP_CONTRAST,
    "saturation": cv2.CAP_PROP_SATURATION, "gain": cv2.CAP_PROP_GAIN,
    "exposure": cv2.CAP_PROP_EXPOSURE, "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE,
    "auto_wb": cv2.CAP_PROP_AUTO_WB, "wb_temperature": cv2.CAP_PROP_WB_TEMPERATURE,
    "sharpness": cv2.CAP_PROP_SHARPNESS, "backlight": cv2.CAP_PROP_BACKLIGHT,
}


def apply_controls(cap: cv2.VideoCapture, controls) -> None:
    """Aplica controles de hardware (brightness, gain, exposure, auto_exposure...)."""
    for name, val in (controls or {}).items():
        prop = _PROPS.get(str(name))
        if prop is None:
            print(f"AVISO: control de cámara desconocido: {name}")
            continue
        ok = cap.set(prop, float(val))
        print(f"  control {name}={val}: {'ok' if ok else 'la cámara no lo acepta'}")


def open_capture(device: str, width: int, height: int, fps: int = 30, controls=None) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2) if str(device).startswith("/dev/") else cv2.VideoCapture(device)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la cámara: {device}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if controls:
        apply_controls(cap, controls)
    return cap
