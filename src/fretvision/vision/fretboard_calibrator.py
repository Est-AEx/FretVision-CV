"""
fretboard_calibrator.py  (v3)

Calibración geométrica clásica (sin redes neuronales) del diapasón de un bajo
de 4 cuerdas a partir de UNA fotografía.

Diferencias respecto a las versiones anteriores
-----------------------------------------------
* Ya NO se usan HoughLinesP / HoughCircles ni pares "todos con todos".
* Cuerdas   -> proyección por filas de una señal "línea fina horizontal" y
               elección del mejor subconjunto de 4 picos con espaciado regular.
* Trastes   -> proyección por columnas de una señal "línea fina vertical" y
               ajuste robusto de la red geométrica x_k = x0 + s * 2^(-k/12).
               Esto elimina duplicados, rellena trastes que faltan y descarta
               falsos positivos.
* Marcadores-> blobs claros y circulares (top-hat + filtros de área,
               circularidad y relleno) buscados solo donde pueden estar
               (entre cuerdas).  El doble marcador se valida por geometría.
* Numeración-> se ancla con el marcador doble (traste 12).  Si no hay doble,
               se intenta con el patrón de marcadores simples (3,5,7,9,15,...).
               Si no es concluyente NO se inventa numeración.

Nota importante: las posiciones de los trastes por sí solas NO determinan la
numeración absoluta (la red geométrica es la misma desplazada), por eso la
numeración depende de los marcadores del diapasón.

Todas las coordenadas del resultado están en el "marco de trabajo": la imagen
reescalada (si era muy ancha) y enderezada (deskew).  Usa
`calib.work_to_original()` para volver a píxeles de la imagen original.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

R_FRET = 2.0 ** (-1.0 / 12.0)
SINGLE_MARKER_FRETS = (3, 5, 7, 9, 15, 17, 19, 21)
DOUBLE_MARKER_FRET = 12
MAX_FRET = 27


# ----------------------------------------------------------------------------
# Parámetros
# ----------------------------------------------------------------------------
@dataclass
class CalibratorParams:
    # Preprocesado
    max_width: int = 2600                 # se reduce si la imagen es más ancha
    deskew_enabled: bool = True
    deskew_range_deg: float = 6.0
    use_band: bool = True                 # detectar la banda de madera
    band: Optional[Tuple[int, int]] = None  # (y0, y1) manual, opcional

    # Cuerdas
    n_strings: int = 4
    string_polarity: str = "auto"         # "bright" | "dark" | "auto"
    string_thickness_frac: float = 0.07   # grosor máx. de cuerda / alto de banda

    # Trastes
    fret_min_dist_frac: float = 0.015     # distancia mínima entre trastes / ancho
    fret_percentile: float = 35.0         # percentil por columna (continuidad vertical)
    fret_peak_rel: float = 0.20           # umbral relativo de picos
    lattice_tol_frac: float = 0.18        # tolerancia del ajuste / separación local
    extrapolate_frets: int = 3            # trastes inferidos fuera del rango observado

    # Marcadores
    marker_polarity: str = "bright"       # puntos claros sobre madera oscura
    marker_r_min_frac: float = 0.12       # radio mín. / separación entre cuerdas
    marker_r_max_frac: float = 0.36       # radio máx. / separación entre cuerdas
    marker_min_circularity: float = 0.65
    marker_min_fill: float = 0.70


# ----------------------------------------------------------------------------
# Estructuras de resultado
# ----------------------------------------------------------------------------
@dataclass
class StringLine:
    index: int          # 0 = la más alta en la imagen
    m: float            # y = m * x + b
    b: float
    strength: float = 0.0

    def y_at(self, x: float) -> float:
        return self.m * x + self.b


@dataclass
class FretWire:
    k: int                      # índice relativo en la red
    x: float
    observed: bool              # True: detectado; False: inferido por el modelo
    n: Optional[int] = None     # número de traste real (None si no hay anclaje)


@dataclass
class Marker:
    kind: str                   # "single" | "double"
    x: float
    y: float
    r: float
    score: float = 0.0
    y2: Optional[float] = None  # segunda posición (solo doble)
    fret_space: Optional[int] = None  # nº de traste (espacio) donde está


@dataclass
class Lattice:
    """Red de trastes  x(k) = (x0 + s * rho^k) / (1 + c * rho^k).

    c = 0  -> modelo afín ideal (separación decrece 2^(-1/12) por traste).
    c != 0 -> modelo proyectivo 1D: absorbe la perspectiva de la cámara.
    """
    x0: float
    s: float
    rho: float
    bridge_right: bool          # True: la distancia entre trastes disminuye hacia +x
    c: float = 0.0
    score: float = 0.0
    residual_px: float = 0.0
    spacing_ratio: float = 0.0  # razón media entre separaciones consecutivas observadas

    def x_of(self, k: float) -> float:
        t = self.rho ** k
        return (self.x0 + self.s * t) / (1.0 + self.c * t)

    def k_float(self, x: float) -> Optional[float]:
        den = x * self.c - self.s
        if abs(den) < 1e-12:
            return None
        t = (self.x0 - x) / den
        if t <= 0:
            return None
        return math.log(t) / math.log(self.rho)


@dataclass
class FretboardCalibration:
    work_image: np.ndarray
    scale: float
    angle_deg: float
    rot_matrix: np.ndarray
    band: Tuple[int, int]
    strings: List[StringLine] = field(default_factory=list)
    string_spacing: float = 0.0
    wires: List[FretWire] = field(default_factory=list)
    fret_candidates: List[float] = field(default_factory=list)
    rejected_candidates: List[float] = field(default_factory=list)
    lattice: Optional[Lattice] = None
    markers: List[Marker] = field(default_factory=list)
    n0: Optional[int] = None
    anchor_source: Optional[str] = None     # "double_12" | "pattern" | None
    anchor_consistency: Optional[float] = None
    status: str = "fallo"                   # "ok" | "parcial" | "fallo"
    warnings: List[str] = field(default_factory=list)
    debug: Dict[str, np.ndarray] = field(default_factory=dict)
    source_size: Tuple[int, int] = (0, 0)   # (ancho, alto) de la imagen original

    # ---- propiedades de conveniencia -------------------------------------
    @property
    def strings_ok(self) -> bool:
        return len(self.strings) == 4

    @property
    def numbering_ok(self) -> bool:
        return self.n0 is not None

    # ---- consultas geométricas -------------------------------------------
    def string_at(self, x: float, y: float, max_dist_frac: float = 0.6) -> Optional[int]:
        """Índice de cuerda (0 = la más alta de la imagen) más cercana a (x, y)."""
        if not self.strings:
            return None
        d = [abs(y - s.y_at(x)) for s in self.strings]
        i = int(np.argmin(d))
        if self.string_spacing > 0 and d[i] > max_dist_frac * self.string_spacing:
            return None
        return i

    def fret_at(self, x: float) -> Optional[int]:
        """Número de traste (espacio entre dos alambres) en la coordenada x.

        Devuelve None si no hay calibración o numeración fiable.
        """
        if self.lattice is None or self.n0 is None:
            return None
        kf = self.lattice.k_float(x)
        if kf is None:
            return None
        ka = math.floor(kf)
        kb = ka + 1 if self.lattice.bridge_right else ka
        n = _n_of_k(self.lattice, kb, self.n0)
        return n if 1 <= n <= MAX_FRET else None

    def work_to_original(self, x: float, y: float) -> Tuple[float, float]:
        inv = cv2.invertAffineTransform(self.rot_matrix)
        xo = inv[0, 0] * x + inv[0, 1] * y + inv[0, 2]
        yo = inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]
        return xo / self.scale, yo / self.scale

    def to_dict(self) -> dict:
        lat = self.lattice
        return {
            "status": self.status,
            "scale": float(self.scale),
            "source_size": [int(self.source_size[0]), int(self.source_size[1])],
            "angle_deg": float(self.angle_deg),
            "rot_matrix": np.asarray(self.rot_matrix, float).tolist(),
            "image_size_work": [int(self.work_image.shape[1]), int(self.work_image.shape[0])],
            "band": [int(self.band[0]), int(self.band[1])],
            "string_spacing": float(self.string_spacing),
            "strings": [
                {"index": s.index, "m": float(s.m), "b": float(s.b)} for s in self.strings
            ],
            "lattice": None if lat is None else {
                "x0": float(lat.x0), "s": float(lat.s), "c": float(lat.c), "rho": float(lat.rho),
                "bridge_right": bool(lat.bridge_right),
                "residual_px": float(lat.residual_px),
                "spacing_ratio": float(lat.spacing_ratio),
            },
            "wires": [
                {"k": w.k, "x": float(w.x), "observed": bool(w.observed), "n": w.n}
                for w in self.wires
            ],
            "markers": [
                {"kind": m.kind, "x": float(m.x), "y": float(m.y), "r": float(m.r),
                 "y2": None if m.y2 is None else float(m.y2),
                 "fret_space": m.fret_space}
                for m in self.markers
            ],
            "n0": self.n0,
            "anchor_source": self.anchor_source,
            "anchor_consistency": self.anchor_consistency,
            "warnings": list(self.warnings),
        }


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
def _odd(n: float) -> int:
    n = int(round(n))
    return n if n % 2 == 1 else n + 1


def _smooth1d(a, sigma: float) -> np.ndarray:
    a = np.asarray(a, np.float32).reshape(1, -1)
    k = _odd(max(3, 6 * sigma))
    out = cv2.GaussianBlur(a, (k, 1), sigma, borderType=cv2.BORDER_REPLICATE)
    return out.reshape(-1)


def _peaks(profile: np.ndarray, min_dist: int, min_height: float, edge: int = 2) -> List[int]:
    p = np.asarray(profile, np.float32)
    if len(p) < 5:
        return []
    idx = np.where((p[1:-1] >= p[:-2]) & (p[1:-1] > p[2:]))[0] + 1
    idx = idx[(p[idx] >= min_height) & (idx >= edge) & (idx < len(p) - edge)]
    order = idx[np.argsort(-p[idx])]
    chosen: List[int] = []
    for i in order:
        if all(abs(int(i) - j) >= min_dist for j in chosen):
            chosen.append(int(i))
    return sorted(chosen)


def _longest_run(mask: np.ndarray) -> Tuple[int, int]:
    best = (0, 0)
    start = None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


# ----------------------------------------------------------------------------
# 1) Preprocesado: inclinación y banda de madera
# ----------------------------------------------------------------------------
def _estimate_skew(gray: np.ndarray, rng_deg: float) -> float:
    """Ángulo (grados) de las estructuras casi horizontales (las cuerdas).

    Histograma de orientaciones de borde ponderado por la magnitud del gradiente.
    Devuelve el ángulo con el que hay que rotar la imagen (cv2: positivo =
    antihorario) para dejar las cuerdas horizontales.
    """
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    thr = np.percentile(mag, 85)
    sel = mag > max(thr, 1e-3)
    phi = np.degrees(np.arctan2(gx[sel], -gy[sel]))        # dirección del borde
    phi = (phi + 90.0) % 180.0 - 90.0                       # a (-90, 90]
    w = mag[sel] ** 2
    keep = np.abs(phi) <= rng_deg
    if keep.sum() < 200:
        return 0.0
    bins = np.arange(-rng_deg, rng_deg + 0.25, 0.25)
    hist, edges = np.histogram(phi[keep], bins=bins, weights=w[keep])
    hist = _smooth1d(hist, 2.0)
    i = int(np.argmax(hist))
    return float(0.5 * (edges[i] + edges[i + 1]))


def _detect_band(gray: np.ndarray) -> Tuple[int, int]:
    """Banda vertical ocupada por la madera del diapasón (la zona 'de fondo' se descarta)."""
    h, w = gray.shape
    full = (0, h)
    x0, x1 = int(0.05 * w), int(0.95 * w)
    row_med = np.median(gray[:, x0:x1], axis=1)
    thr, _ = cv2.threshold(np.clip(row_med, 0, 255).astype(np.uint8).reshape(-1, 1),
                           0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = row_med <= thr
    if dark.all() or (~dark).all():
        return full
    if abs(row_med[dark].mean() - row_med[~dark].mean()) < 20:
        return full
    # las cuerdas (filas claras muy finas) parten la banda oscura: se cierran esos huecos
    gap = _odd(max(5, 0.05 * h))
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (1, gap))
    for mask in (dark, ~dark):
        closed = cv2.morphologyEx(mask.astype(np.uint8).reshape(-1, 1) * 255, cv2.MORPH_CLOSE, ker)
        a, b = _longest_run(closed.reshape(-1) > 0)
        if 0.25 * h <= (b - a) <= 0.98 * h:
            m = int(0.015 * h)
            return (a + m, b - m)
    return full


# ----------------------------------------------------------------------------
# 2) Cuerdas
# ----------------------------------------------------------------------------
def _complete_triplet(combo, bh) -> List[Tuple[List[float], float]]:
    ys = sorted(combo)
    sp = np.diff(ys).astype(float)
    out = []
    m = float(sp.mean())
    if abs(sp[0] - sp[1]) <= 0.3 * max(sp):            # falta una en un extremo
        for y in (ys[0] - m, ys[-1] + m):
            if 0 <= y < bh:
                cand = sorted(ys + [y])
                s2 = np.diff(cand)
                out.append((cand, float(s2.std() / s2.mean())))
    else:                                              # falta una en el hueco grande
        big = int(np.argmax(sp))
        if 1.6 <= sp[big] / max(1e-6, sp[1 - big]) <= 2.5:
            y = ys[big] + sp[big] / 2
            cand = sorted(ys + [y])
            s2 = np.diff(cand)
            out.append((cand, float(s2.std() / s2.mean())))
    return out


def _choose_strings(prof, peaks, bh, n, base):
    cand = sorted(sorted(peaks, key=lambda i: -prof[i])[:10])
    best = None
    if len(cand) >= n:
        for combo in itertools.combinations(cand, n):
            sp = np.diff(combo).astype(float)
            mean = sp.mean()
            if mean < 0.06 * bh or mean > 0.40 * bh:
                continue
            cv = sp.std() / mean
            strength = sum(max(float(prof[i]) - base, 0.0) for i in combo)
            score = strength * math.exp(-(cv / 0.2) ** 2)
            if best is None or score > best["score"]:
                best = {"score": score, "ys": [float(c) for c in combo], "cv": cv,
                        "completed": False}
    if n == 4 and len(cand) >= 3 and (best is None or best["cv"] > 0.25):
        for combo in itertools.combinations(cand, 3):
            for ys4, cv in _complete_triplet(combo, bh):
                sp = np.diff(ys4)
                if sp.mean() < 0.06 * bh or sp.mean() > 0.40 * bh:
                    continue
                strength = sum(max(float(prof[i]) - base, 0.0) for i in combo)
                score = 0.5 * strength * math.exp(-(cv / 0.2) ** 2)
                if best is None or score > best["score"]:
                    best = {"score": score, "ys": [float(c) for c in ys4], "cv": cv,
                            "completed": True}
    return best


def _refine_string_lines(enh, ys, sp, y0) -> List[StringLine]:
    h, w = enh.shape
    nb = 16
    edges = np.linspace(int(0.02 * w), int(0.98 * w), nb + 1).astype(int)
    lines: List[StringLine] = []
    for idx, yc in enumerate(ys):
        yc = yc + y0
        m, b = 0.0, float(yc)
        used = 0
        for _ in range(2):
            pts = []
            for xa, xb in zip(edges[:-1], edges[1:]):
                xc = 0.5 * (xa + xb)
                yp = m * xc + b
                ya = int(max(0, yp - 0.3 * sp))
                yb = int(min(h, yp + 0.3 * sp) + 1)
                if yb - ya < 5:
                    continue
                seg = enh[ya:yb, xa:xb].mean(axis=1)
                j = int(np.argmax(seg))
                if seg[j] < 1.6 * (seg.mean() + 1e-6):
                    continue
                pts.append((xc, ya + j))
            used = len(pts)
            if used < 5:
                m, b = 0.0, float(yc)
                break
            arr = np.array(pts, np.float32).reshape(-1, 1, 2)
            vx, vy, x0, y0f = [float(v) for v in cv2.fitLine(arr, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()]
            if abs(vx) < 1e-6:
                m, b = 0.0, float(yc)
                break
            m = vy / vx
            b = y0f - m * x0
        if abs(m) > 0.1 or abs((m * w / 2 + b) - yc) > 0.5 * sp:
            m, b = 0.0, float(yc)
        lines.append(StringLine(index=idx, m=float(m), b=float(b), strength=float(used)))
    return lines


def _find_strings(gray, band, p: CalibratorParams, warnings: List[str]):
    h, w = gray.shape
    y0, y1 = band
    bh = y1 - y0
    th = _odd(max(9, p.string_thickness_frac * bh))
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (1, th))
    pols = ("bright", "dark") if p.string_polarity == "auto" else (p.string_polarity,)
    best = None
    for pol in pols:
        op = cv2.MORPH_TOPHAT if pol == "bright" else cv2.MORPH_BLACKHAT
        enh = cv2.morphologyEx(gray, op, ker).astype(np.float32)
        xa, xb = int(0.03 * w), int(0.97 * w)
        sub = cv2.blur(enh[y0:y1, xa:xb], (_odd(max(5, w // 80)), 1))
        prof = _smooth1d(sub.mean(axis=1), 1.2)
        base = float(np.median(prof))
        top = float(prof.max())
        peaks = _peaks(prof, max(5, int(0.05 * bh)), base + 0.15 * (top - base))
        sel = _choose_strings(prof, peaks, bh, p.n_strings, base)
        if sel is None:
            continue
        sel.update(enh=enh, prof=prof, pol=pol)
        if best is None or sel["score"] > best["score"]:
            best = sel
    if best is None:
        warnings.append("No se encontraron 4 cuerdas (perfil de filas sin picos suficientes).")
        return [], 0.0, None
    sp = float(np.mean(np.diff(best["ys"])))
    if best["completed"]:
        warnings.append("Una de las cuerdas se infirió por el espaciado de las otras tres.")
    if best["cv"] > 0.25:
        warnings.append(f"Espaciado entre cuerdas irregular (cv={best['cv']:.2f}); revisar.")
    lines = _refine_string_lines(best["enh"], best["ys"], sp, y0)
    return lines, sp, best


# ----------------------------------------------------------------------------
# 3) Trastes: candidatos + ajuste de la red geométrica
# ----------------------------------------------------------------------------
def _fret_candidates(gray, strings, band, sp, p: CalibratorParams):
    h, w = gray.shape
    xm = w / 2
    ytop = min(s.y_at(xm) for s in strings) - 0.45 * sp
    ybot = max(s.y_at(xm) for s in strings) + 0.45 * sp
    ya = int(max(band[0], ytop))
    yb = int(min(band[1], ybot))
    wk = _odd(max(7, 0.006 * w))
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (wk, 1))
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    sig = (cv2.morphologyEx(g, cv2.MORPH_TOPHAT, kh).astype(np.float32)
           + cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, kh).astype(np.float32))
    region = sig[ya:yb]
    prof = np.percentile(region, p.fret_percentile, axis=0)
    prof = _smooth1d(prof, max(1.5, 0.0015 * w))
    med = float(np.median(prof))
    mad = float(np.median(np.abs(prof - med))) * 1.4826 + 1e-6
    thr = max(med + 3 * mad, med + p.fret_peak_rel * (float(prof.max()) - med))
    peaks = _peaks(prof, max(6, int(p.fret_min_dist_frac * w)), thr, edge=2)
    return peaks, prof, sig


def _score_lattice(xs, x0, s, c, rho, lr, tol_frac, want_assign=False):
    """Inliers de una red (afín si c=0, proyectiva si c!=0)."""
    with np.errstate(all="ignore"):
        den = xs * c - s
        t = (x0 - xs) / den
        valid = np.isfinite(t) & (t > 0)
        if valid.sum() < 3:
            return None
        kr = np.full_like(xs, np.nan)
        kr[valid] = np.round(np.log(t[valid]) / lr)
        tp = rho ** kr
        tp1 = rho ** (kr + 1)
        pred = (x0 + s * tp) / (1.0 + c * tp)
        pred1 = (x0 + s * tp1) / (1.0 + c * tp1)
        spacing = np.abs(pred1 - pred)
        inl = valid & np.isfinite(pred) & (np.abs(pred - xs) <= tol_frac * spacing)
    if inl.sum() < 3:
        return None
    per_k: Dict[int, Tuple[float, int]] = {}
    for i in np.where(inl)[0]:
        k = int(kr[i])
        d = abs(pred[i] - xs[i])
        if k not in per_k or d < per_k[k][0]:
            per_k[k] = (d, int(i))
    cnt = len(per_k)
    if cnt < 3:
        return None
    span = max(per_k) - min(per_k) + 1
    score = cnt - 0.6 * (span - cnt)
    if want_assign:
        return score, {i: k for k, (_, i) in per_k.items()}
    return score, None


def _rms(xs, assign, x0, s, c, rho):
    ks = np.array([assign[i] for i in assign], float)
    xv = np.array([xs[i] for i in assign], float)
    tp = rho ** ks
    pred = (x0 + s * tp) / (1.0 + c * tp)
    return float(np.sqrt(np.mean((pred - xv) ** 2)))


def _monotonic(x0, s, c, rho, kmin, kmax) -> bool:
    ks = np.arange(kmin - 4, kmax + 5, dtype=float)
    tp = rho ** ks
    den = 1.0 + c * tp
    if np.any(den <= 0):
        return False
    xs = (x0 + s * tp) / den
    d = np.diff(xs)
    return bool(np.all(d > 0) or np.all(d < 0))


def _solve_proj(ks, xv, rho):
    """Resuelve (x0, s, c) de x = (x0 + s*rho^k)/(1 + c*rho^k) por mínimos cuadrados lineales."""
    tp = rho ** np.asarray(ks, float)
    xv = np.asarray(xv, float)
    A = np.stack([np.ones_like(tp), tp, -xv * tp], axis=1)
    sol, *_ = np.linalg.lstsq(A, xv, rcond=None)
    return float(sol[0]), float(sol[1]), float(sol[2])


def _plausible(x0, s, c, rho, kmin, kmax) -> bool:
    """Monótona, con la dirección correcta y razón entre separaciones vecinas 1.01 .. 1.20."""
    if not _monotonic(x0, s, c, rho, kmin, kmax):
        return False
    ks = np.arange(kmin - 1, kmax + 2, dtype=float)
    tp = rho ** ks
    xs = (x0 + s * tp) / (1.0 + c * tp)
    d = np.abs(np.diff(xs))
    if len(d) < 2 or np.any(d <= 0):
        return False
    # la dirección del cambio de separación debe coincidir con el modelo:
    # rho < 1 (puente a la derecha) -> separación decrece con x; rho > 1 -> crece
    r = d[:-1] / d[1:] if rho < 1 else d[1:] / d[:-1]
    return bool(np.all(r > 1.01) and np.all(r < 1.20))


def _fit_lattice(xs: List[float], tol_frac: float):
    """Ajusta la red de trastes (con perspectiva) a los candidatos.

    Búsqueda exhaustiva con 3 puntos (k relativos conocidos) -> modelo proyectivo
    -> inliers con tolerancia proporcional a la separación local -> refinamiento
    por mínimos cuadrados.  Devuelve (Lattice, {índice_candidato: k}, xs) o None.
    """
    xs_a = np.asarray(sorted(xs), float)
    n = len(xs_a)
    if n < 3:
        return None
    best = None
    for bridge_right in (True, False):
        rho = R_FRET if bridge_right else 1.0 / R_FRET
        lr = math.log(rho)
        for i in range(n - 2):
            for j in range(i + 1, min(n - 1, i + 5)):
                for l in range(j + 1, min(n, j + 5)):
                    for g1 in (1, 2, 3):
                        for g2 in (1, 2, 3):
                            ks = (0, g1, g1 + g2)
                            xv = xs_a[[i, j, l]]
                            x0, s, c = _solve_proj(ks, xv, rho)
                            if not _plausible(x0, s, c, rho, 0, g1 + g2):
                                continue
                            res = _score_lattice(xs_a, x0, s, c, rho, lr, tol_frac)
                            if res is None:
                                continue
                            if best is None or res[0] > best[0]:
                                best = (res[0], x0, s, c, rho, lr, bridge_right)
    if best is None:
        return None
    score, x0, s, c, rho, lr, bridge_right = best

    # refinamiento por mínimos cuadrados sobre los inliers
    for _ in range(4):
        res = _score_lattice(xs_a, x0, s, c, rho, lr, tol_frac, want_assign=True)
        if res is None or len(res[1]) < 3:
            break
        assign = res[1]
        if len(assign) >= 4:
            ks = [assign[i] for i in assign]
            xv = [xs_a[i] for i in assign]
            nx0, ns, nc = _solve_proj(ks, xv, rho)
            if _plausible(nx0, ns, nc, rho, min(ks), max(ks)):
                x0, s, c = nx0, ns, nc
    res = _score_lattice(xs_a, x0, s, c, rho, lr, tol_frac, want_assign=True)
    if res is None:
        return None
    score, assign = res
    rms = _rms(xs_a, assign, x0, s, c, rho)

    kmin = min(assign.values())
    s_n = s * (rho ** kmin)
    c_n = c * (rho ** kmin)
    assign = {i: k - kmin for i, k in assign.items()}
    order = sorted(assign.items(), key=lambda t: t[1])
    xo = [xs_a[i] for i, _ in order]
    ko = [k for _, k in order]
    ratios = []
    for a in range(len(ko) - 2):
        if ko[a + 1] - ko[a] == 1 and ko[a + 2] - ko[a + 1] == 1:
            d1, d2 = xo[a + 1] - xo[a], xo[a + 2] - xo[a + 1]
            if d1 > 0 and d2 > 0:
                ratios.append(max(d1, d2) / min(d1, d2))
    lat = Lattice(x0=float(x0), s=float(s_n), c=float(c_n), rho=float(rho),
                  bridge_right=bridge_right, score=float(score), residual_px=float(rms),
                  spacing_ratio=float(np.mean(ratios)) if ratios else 0.0)
    return lat, {int(i): int(k) for i, k in assign.items()}, xs_a


def _n_of_k(lat: Lattice, k: int, n0: int) -> int:
    return k + n0 if lat.bridge_right else n0 - k


def _build_wires(lat: Lattice, observed_ks: List[int], w: int, extrap: int) -> List[FretWire]:
    kmin, kmax = min(observed_ks), max(observed_ks)
    wires = []
    for k in range(kmin - extrap, kmax + extrap + 1):
        x = lat.x_of(k)
        if 0 <= x < w:
            wires.append(FretWire(k=k, x=float(x), observed=(k in observed_ks)))
    wires.sort(key=lambda t: t.x)
    return wires


# ----------------------------------------------------------------------------
# 4) Marcadores circulares
# ----------------------------------------------------------------------------
def _detect_blobs(gray, strings, sp, p: CalibratorParams, band):
    h, w = gray.shape
    xm = w / 2
    ys_mid = [s.y_at(xm) for s in strings]
    ya = int(max(0, band[0], min(ys_mid) - 0.7 * sp))
    yb = int(min(h, band[1], max(ys_mid) + 0.7 * sp))
    rmin, rmax = p.marker_r_min_frac * sp, p.marker_r_max_frac * sp
    D = _odd(max(9, 2 * rmax * 1.5))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (D, D))
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    op = cv2.MORPH_TOPHAT if p.marker_polarity == "bright" else cv2.MORPH_BLACKHAT
    th = cv2.morphologyEx(g, op, ker).astype(np.float32)
    reg = th[ya:yb]
    thr = max(12.0, float(reg.mean() + 2.0 * reg.std()))
    mask = (reg > thr).astype(np.uint8) * 255
    d = _odd(max(3, 1.2 * rmin))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for c in contours:
        A = cv2.contourArea(c)
        P = cv2.arcLength(c, True)
        if A <= 0 or P <= 0:
            continue
        r_eq = math.sqrt(A / math.pi)
        if not (rmin <= r_eq <= rmax):
            continue
        circ = 4 * math.pi * A / (P * P)
        (_, _), rc = cv2.minEnclosingCircle(c)
        fill = A / (math.pi * rc * rc + 1e-9)
        if circ < p.marker_min_circularity or fill < p.marker_min_fill:
            continue
        M = cv2.moments(c)
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"] + ya
        # no puede estar sobre una cuerda
        if min(abs(cy - s.y_at(cx)) for s in strings) < 0.2 * sp:
            continue
        blobs.append({"x": cx, "y": cy, "r": r_eq, "score": circ * fill})
    full_mask = np.zeros_like(gray)
    full_mask[ya:yb] = mask
    return blobs, full_mask


def _classify_markers(blobs, strings, sp) -> List[Marker]:
    if len(strings) < 4:
        return []
    markers: List[Marker] = []
    used = set()
    top, bot = [], []
    singles = []
    for i, b in enumerate(blobs):
        ys = [s.y_at(b["x"]) for s in strings]
        mid12, mid23, mid34 = 0.5 * (ys[0] + ys[1]), 0.5 * (ys[1] + ys[2]), 0.5 * (ys[2] + ys[3])
        if abs(b["y"] - mid23) < 0.35 * sp:
            singles.append(i)
        if abs(b["y"] - mid12) < 0.35 * sp:
            top.append(i)
        if abs(b["y"] - mid34) < 0.35 * sp:
            bot.append(i)
    for a in top:
        best, bd = None, 1e9
        for c in bot:
            dx = abs(blobs[a]["x"] - blobs[c]["x"])
            rr = blobs[a]["r"] / max(1e-6, blobs[c]["r"])
            if dx < 0.35 * sp and 0.6 <= rr <= 1.6 and dx < bd:
                best, bd = c, dx
        if best is not None and a not in used and best not in used:
            A, B = blobs[a], blobs[best]
            markers.append(Marker(kind="double", x=0.5 * (A["x"] + B["x"]),
                                  y=A["y"], y2=B["y"], r=0.5 * (A["r"] + B["r"]),
                                  score=0.5 * (A["score"] + B["score"]) + 1.0))
            used.update([a, best])
    for i in singles:
        if i in used:
            continue
        b = blobs[i]
        markers.append(Marker(kind="single", x=b["x"], y=b["y"], r=b["r"], score=b["score"]))
        used.add(i)
    markers.sort(key=lambda m: m.x)
    return markers


def _marker_kb(lat: Lattice, mx: float) -> Optional[int]:
    kf = lat.k_float(mx)
    if kf is None:
        return None
    ka = math.floor(kf)
    return ka + 1 if lat.bridge_right else ka


def _anchor_numbering(lat: Lattice, markers: List[Marker], observed_ks: List[int],
                      warnings: List[str]):
    """Devuelve (n0, fuente, consistencia) o (None, None, None)."""
    info = []
    for m in markers:
        kb = _marker_kb(lat, m.x)
        if kb is not None:
            info.append((m, kb))
    if not info:
        return None, None, None

    def n0_from(kb, n_target):
        return n_target - kb if lat.bridge_right else n_target + kb

    doubles = [(m, kb) for m, kb in info if m.kind == "double"]
    singles = [(m, kb) for m, kb in info if m.kind == "single"]
    if len(doubles) >= 1:
        m, kb = max(doubles, key=lambda t: t[0].score)
        n0 = n0_from(kb, DOUBLE_MARKER_FRET)
        cons = None
        if singles:
            ok = sum(1 for _, kbs in singles
                     if _n_of_k(lat, kbs, n0) in SINGLE_MARKER_FRETS)
            cons = ok / len(singles)
            if cons < 0.6:
                warnings.append("Los marcadores simples no encajan bien con el doble en el traste 12; "
                                "numeración poco fiable.")
        if len(doubles) > 1:
            warnings.append("Se detectó más de un marcador doble; se usó el de mayor puntuación.")
        return n0, "double_12", cons
    # sin doble: patrón de simples
    if len(singles) >= 2:
        scored = []
        for n0 in range(-40, 61):
            ns = [_n_of_k(lat, kb, n0) for _, kb in singles]
            ob = [_n_of_k(lat, k, n0) for k in observed_ks]
            if min(ob) < 0 or max(ob) > MAX_FRET:
                continue
            sc = sum(1.0 for n in ns if n in SINGLE_MARKER_FRETS) \
                - 0.5 * sum(1.0 for n in ns if n not in SINGLE_MARKER_FRETS)
            scored.append((sc, n0))
        scored.sort(reverse=True)
        if scored and scored[0][0] >= 2 and (len(scored) == 1 or scored[1][0] <= scored[0][0] - 1):
            warnings.append("Numeración anclada solo con marcadores simples (sin doble 12): confianza baja.")
            return scored[0][1], "pattern", None
        warnings.append("Marcadores simples insuficientes o ambiguos para fijar la numeración.")
    return None, None, None


# ----------------------------------------------------------------------------
# API principal
# ----------------------------------------------------------------------------
def calibrate_fretboard(image: np.ndarray, params: Optional[CalibratorParams] = None) -> FretboardCalibration:
    p = params or CalibratorParams()
    warnings: List[str] = []
    img = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    src_h, src_w = img.shape[:2]
    scale = 1.0
    if img.shape[1] > p.max_width:
        scale = p.max_width / img.shape[1]
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    gray0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    angle = _estimate_skew(gray0, p.deskew_range_deg) if p.deskew_enabled else 0.0
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    if abs(angle) > 0.05:
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if p.band is not None:
        band = (int(p.band[0]), int(p.band[1]))
    elif p.use_band:
        band = _detect_band(gray)
    else:
        band = (0, h)

    calib = FretboardCalibration(work_image=img, scale=scale, angle_deg=angle,
                                 rot_matrix=M, band=band, warnings=warnings,
                                 source_size=(src_w, src_h))

    # --- cuerdas ----------------------------------------------------------
    strings, sp, sinfo = _find_strings(gray, band, p, warnings)
    calib.strings = strings
    calib.string_spacing = sp
    if sinfo is not None:
        calib.debug["string_enhanced"] = np.clip(sinfo["enh"] * 3, 0, 255).astype(np.uint8)
        calib.debug["string_profile"] = sinfo["prof"]
    if len(strings) != 4:
        calib.status = "fallo"
        return calib

    # --- trastes ----------------------------------------------------------
    peaks, prof, sig = _fret_candidates(gray, strings, band, sp, p)
    calib.debug["fret_signal"] = np.clip(sig * 3, 0, 255).astype(np.uint8)
    calib.debug["fret_profile"] = prof
    calib.fret_candidates = [float(x) for x in peaks]
    fit = _fit_lattice([float(x) for x in peaks], p.lattice_tol_frac) if len(peaks) >= 3 else None
    observed_ks: List[int] = []
    if fit is None:
        warnings.append("No se pudo ajustar la red de trastes (candidatos insuficientes o incoherentes).")
    else:
        lat, assign, xs_sorted = fit
        calib.lattice = lat
        observed_ks = sorted(assign.values())
        inl_x = {float(xs_sorted[i]) for i in assign}
        calib.rejected_candidates = [x for x in calib.fret_candidates if x not in inl_x]
        calib.wires = _build_wires(lat, observed_ks, w, p.extrapolate_frets)
        if len(observed_ks) < 5:
            warnings.append(f"Solo {len(observed_ks)} trastes respaldan el modelo; calibración débil.")
        if lat.spacing_ratio and abs(lat.spacing_ratio - 1.0595) > 0.025:
            warnings.append("Se activó el modelo con perspectiva (la cámara no está perpendicular al diapasón).")
        if lat.residual_px > 0.06 * max(1.0, w / 12):
            warnings.append(f"Residuo del ajuste de trastes alto ({lat.residual_px:.1f} px); revisar.")

    # --- marcadores -------------------------------------------------------
    blobs, mmask = _detect_blobs(gray, strings, sp, p, band)
    calib.debug["marker_mask"] = mmask
    calib.markers = _classify_markers(blobs, strings, sp)

    # --- numeración -------------------------------------------------------
    if calib.lattice is not None and observed_ks:
        n0, src, cons = _anchor_numbering(calib.lattice, calib.markers, observed_ks, warnings)
        calib.n0, calib.anchor_source, calib.anchor_consistency = n0, src, cons
        if n0 is not None:
            for wire in calib.wires:
                wire.n = _n_of_k(calib.lattice, wire.k, n0)
            ob = [wr.n for wr in calib.wires if wr.observed]
            if min(ob) < 0 or max(ob) > MAX_FRET:
                warnings.append("La numeración produce trastes fuera de 0..27; se descarta.")
                calib.n0 = None
                calib.anchor_source = None
                for wire in calib.wires:
                    wire.n = None
            else:
                for m in calib.markers:
                    kb = _marker_kb(calib.lattice, m.x)
                    if kb is not None:
                        m.fret_space = _n_of_k(calib.lattice, kb, n0)
        else:
            if not any(m.kind == "double" for m in calib.markers):
                warnings.append("No se detectó el marcador doble del traste 12: sin numeración absoluta.")

    if calib.lattice is not None and calib.n0 is not None:
        calib.status = "ok"
    elif calib.lattice is not None:
        calib.status = "parcial"
    else:
        calib.status = "fallo"
    return calib


class FretboardCalibrator:
    """Envoltorio orientado a objetos (compatibilidad con el resto del proyecto)."""

    def __init__(self, params: Optional[CalibratorParams] = None):
        self.params = params or CalibratorParams()

    def calibrate(self, image: np.ndarray) -> FretboardCalibration:
        return calibrate_fretboard(image, self.params)


# ----------------------------------------------------------------------------
# Visualización
# ----------------------------------------------------------------------------
def draw_calibration(calib: FretboardCalibration, show_rejected: bool = True) -> np.ndarray:
    img = calib.work_image.copy()
    h, w = img.shape[:2]
    t = max(1, w // 1200)
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs = max(0.4, w / 3000.0)

    if calib.strings:
        ytop = min(s.y_at(w / 2) for s in calib.strings) - 0.5 * calib.string_spacing
        ybot = max(s.y_at(w / 2) for s in calib.strings) + 0.5 * calib.string_spacing
    else:
        ytop, ybot = calib.band
    ytop, ybot = int(max(0, ytop)), int(min(h - 1, ybot))

    # banda
    cv2.line(img, (0, calib.band[0]), (w, calib.band[0]), (160, 160, 160), 1)
    cv2.line(img, (0, calib.band[1]), (w, calib.band[1]), (160, 160, 160), 1)

    # cuerdas (verde)
    for s in calib.strings:
        p1, p2 = (0, int(s.y_at(0))), (w - 1, int(s.y_at(w - 1)))
        cv2.line(img, p1, p2, (0, 255, 0), t)
        cv2.putText(img, f"S{s.index + 1}", (4, int(s.y_at(4)) - 4), font, fs, (0, 255, 0), t)

    # candidatos rechazados (gris, marca corta arriba)
    if show_rejected:
        for x in calib.rejected_candidates:
            cv2.line(img, (int(x), ytop), (int(x), ytop + 12), (170, 170, 170), t)

    # trastes (rojo = observado, naranja = inferido)
    for wire in calib.wires:
        col = (0, 0, 255) if wire.observed else (0, 140, 255)
        x = int(round(wire.x))
        cv2.line(img, (x, ytop), (x, ybot), col, t)
        label = str(wire.n) if wire.n is not None else f"k{wire.k}"
        cv2.putText(img, label, (x + 3, ybot + int(14 * fs / 0.5) if ybot + 14 < h else ybot - 4),
                    font, fs, col, t)

    # marcadores (azul = simple, amarillo = doble)
    for m in calib.markers:
        if m.kind == "double":
            col = (0, 255, 255)
            cv2.circle(img, (int(m.x), int(m.y)), int(m.r) + 3, col, t + 1)
            cv2.circle(img, (int(m.x), int(m.y2)), int(m.r) + 3, col, t + 1)
            cv2.line(img, (int(m.x), int(m.y)), (int(m.x), int(m.y2)), col, t)
        else:
            col = (255, 128, 0)
            cv2.circle(img, (int(m.x), int(m.y)), int(m.r) + 3, col, t + 1)
        if m.fret_space is not None:
            cv2.putText(img, f"#{m.fret_space}", (int(m.x) + int(m.r) + 5, int(m.y)),
                        font, fs, col, t)

    msg = f"estado: {calib.status}  cuerdas: {len(calib.strings)}  trastes: " \
          f"{sum(1 for wr in calib.wires if wr.observed)} obs / {sum(1 for wr in calib.wires if not wr.observed)} inf"
    cv2.putText(img, msg, (6, 14), font, fs, (255, 255, 255), t + 1)
    cv2.putText(img, msg, (6, 14), font, fs, (0, 0, 0), t)
    return img
