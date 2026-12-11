"""
preprocess.py

Cadena de filtros de imagen que se aplica a CADA fotograma antes de calibrar,
seguir las marcas verdes o dibujar (cámara en vivo o vídeo grabado).

Todos los valores viven en config/fretvision.yaml -> preprocess:
    preprocess:
      profile: auto          # auto = cámara activa (external/hp) o "video"
      profiles:
        default: {...}       # valores base para todos
        external: {...}      # solo lo que cambia respecto a default
        hp: {...}
        video: {...}

Orden de aplicación
  1. deinterlace   (MTS entrelazados: mezcla de campos)
  2. white_balance (gris-mundo)
  3. exposición    (auto_exposure + gain + offset + gamma, fusionados en una LUT)
  4. clahe         (contraste local sobre la luminancia)
  5. saturation
  6. denoise       (filtro bilateral, 0 = apagado)
  7. sharpen       (máscara de enfoque, 0 = apagado)
"""

from __future__ import annotations

import copy
from typing import Dict, Optional

import cv2
import numpy as np

DEFAULT_PROFILE = {
    "deinterlace": False,
    "white_balance": False,
    "auto_exposure": {"enabled": False, "target": 110.0, "max_gain": 6.0, "smoothing": 0.9},
    "gain": 1.0,
    "offset": 0.0,
    "gamma": 1.0,          # >1 aclara las sombras
    "clahe": {"enabled": False, "clip_limit": 2.0, "tile_grid": 8},
    "saturation": 1.0,
    "denoise": 0,          # fuerza del filtro bilateral (0 = off, típico 5-9)
    "sharpen": 0.0,        # 0 = off, típico 0.3-0.8
}


def _merge(base: dict, over: Optional[dict]) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def resolve_profile(cfg: Optional[dict], name: Optional[str]) -> dict:
    """Devuelve el perfil final (default + perfil `name`)."""
    pp = (cfg or {}).get("preprocess", {}) or {}
    profiles = pp.get("profiles", {}) or {}
    prof = _merge(DEFAULT_PROFILE, profiles.get("default"))
    if name and name in profiles:
        prof = _merge(prof, profiles[name])
    return prof


def choose_profile_name(cfg: Optional[dict], source: str, camera_name: Optional[str] = None,
                        override: Optional[str] = None) -> str:
    """Nombre del perfil a usar: --profile > preprocess.profile > cámara/vídeo."""
    if override:
        return override
    chosen = ((cfg or {}).get("preprocess", {}) or {}).get("profile", "auto")
    if chosen and chosen != "auto":
        return chosen
    return (camera_name or "default") if source == "camera" else "video"


class FramePreprocessor:
    def __init__(self, profile: Optional[dict] = None, name: str = "default"):
        self.name = name
        self.p = _merge(DEFAULT_PROFILE, profile)
        self._ae_gain: Optional[float] = None
        self._lut_cache: Dict[tuple, np.ndarray] = {}

    @classmethod
    def from_config(cls, cfg: Optional[dict], source: str = "video", camera_name: Optional[str] = None,
                    override: Optional[str] = None) -> "FramePreprocessor":
        name = choose_profile_name(cfg, source, camera_name, override)
        return cls(resolve_profile(cfg, name), name)

    def reset(self) -> None:
        self._ae_gain = None

    @property
    def is_identity(self) -> bool:
        p = self.p
        return (not p["deinterlace"] and not p["white_balance"] and not p["auto_exposure"]["enabled"]
                and p["gain"] == 1.0 and p["offset"] == 0 and p["gamma"] == 1.0
                and not p["clahe"]["enabled"] and p["saturation"] == 1.0
                and not p["denoise"] and not p["sharpen"])

    # ------------------------------------------------------------------ pasos
    @staticmethod
    def _deinterlace(img: np.ndarray) -> np.ndarray:
        out = img.copy()
        out[1:-1:2] = ((img[0:-2:2].astype(np.uint16) + img[2::2].astype(np.uint16)) // 2).astype(np.uint8)
        return out

    @staticmethod
    def _gray_world(img: np.ndarray) -> np.ndarray:
        means = img.reshape(-1, 3).mean(axis=0) + 1e-6
        k = means.mean() / means
        return np.clip(img.astype(np.float32) * k, 0, 255).astype(np.uint8)

    def _exposure_lut(self, gain: float) -> np.ndarray:
        p = self.p
        key = (round(gain, 3), p["offset"], p["gamma"])
        lut = self._lut_cache.get(key)
        if lut is None:
            x = np.arange(256, dtype=np.float32)
            y = np.clip(x * gain + float(p["offset"]), 0, 255) / 255.0
            g = max(0.05, float(p["gamma"]))
            y = np.power(y, 1.0 / g) * 255.0
            lut = np.clip(y, 0, 255).astype(np.uint8)
            if len(self._lut_cache) > 400:
                self._lut_cache.clear()
            self._lut_cache[key] = lut
        return lut

    def _auto_gain(self, img: np.ndarray) -> float:
        ae = self.p["auto_exposure"]
        small = cv2.resize(img, (160, max(1, int(160 * img.shape[0] / img.shape[1]))), interpolation=cv2.INTER_AREA)
        luma = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()) + 1e-3
        g = float(np.clip(ae["target"] / luma, 1.0, ae["max_gain"]))
        s = float(ae["smoothing"])
        self._ae_gain = g if self._ae_gain is None else s * self._ae_gain + (1 - s) * g
        return self._ae_gain

    def apply(self, frame: np.ndarray) -> np.ndarray:
        p = self.p
        if self.is_identity:
            return frame
        img = frame
        if p["deinterlace"]:
            img = self._deinterlace(img)
        if p["white_balance"]:
            img = self._gray_world(img)
        gain = float(p["gain"])
        if p["auto_exposure"]["enabled"]:
            gain *= self._auto_gain(img)
        if gain != 1.0 or p["offset"] != 0 or p["gamma"] != 1.0:
            img = cv2.LUT(img, self._exposure_lut(gain))
        cl = p["clahe"]
        if cl["enabled"]:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            c = cv2.createCLAHE(clipLimit=float(cl["clip_limit"]),
                                tileGridSize=(int(cl["tile_grid"]),) * 2)
            lab[:, :, 0] = c.apply(lab[:, :, 0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        if p["saturation"] != 1.0:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(p["saturation"]), 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        if p["denoise"]:
            d = int(p["denoise"])
            img = cv2.bilateralFilter(img, d, 20 + 4 * d, 5 + d)
        if p["sharpen"]:
            blur = cv2.GaussianBlur(img, (0, 0), 1.5)
            img = cv2.addWeighted(img, 1.0 + float(p["sharpen"]), blur, -float(p["sharpen"]), 0)
        return img

    def describe(self) -> str:
        p = self.p
        parts = [f"perfil '{self.name}'"]
        if p["deinterlace"]:
            parts.append("deinterlace")
        if p["white_balance"]:
            parts.append("balance de blancos")
        if p["auto_exposure"]["enabled"]:
            ae = p["auto_exposure"]
            parts.append(f"auto-exposición (objetivo {ae['target']}, ganancia máx {ae['max_gain']})")
        if p["gain"] != 1.0 or p["offset"]:
            parts.append(f"ganancia {p['gain']} offset {p['offset']}")
        if p["gamma"] != 1.0:
            parts.append(f"gamma {p['gamma']}")
        if p["clahe"]["enabled"]:
            parts.append(f"CLAHE {p['clahe']['clip_limit']}")
        if p["saturation"] != 1.0:
            parts.append(f"saturación x{p['saturation']}")
        if p["denoise"]:
            parts.append(f"denoise {p['denoise']}")
        if p["sharpen"]:
            parts.append(f"enfoque {p['sharpen']}")
        if len(parts) == 1:
            parts.append("sin filtros")
        return ", ".join(parts)
