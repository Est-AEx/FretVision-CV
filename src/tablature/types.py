"""Tipos de datos compartidos por todo el pipeline (contratos entre modulos)."""
from dataclasses import dataclass, field


@dataclass
class FretboardGrid:
    """Reticula calibrada (serializable a JSON en data/calibrated/)."""
    fret_x: list[float]       # posicion px de cada traste en imagen rectificada
    string_y: list[float]      # posicion px de cada cuerda (graves -> agudas)
    tuning_hz: list[float]     # frecuencia a aire de cada cuerda
    scale_mm: float
    fret_range: tuple[int, int]

    def expected_hz(self, string: int, fret: int) -> float:
        """Frecuencia teorica de (cuerda, traste): regla del temperamento igual."""
        return self.tuning_hz[string] * 2.0 ** (fret / 12.0)


@dataclass
class FingerEvent:
    """Posicion de un dedo en un instante (salida del tracking)."""
    t: float
    finger_id: int           # 0..3 (indice, medio, anular, menique)
    x: float                 # coords en imagen rectificada
    y: float


@dataclass
class NoteEvent:
    """Nota confirmada por la fusion audio-video (salida de fusion.validate)."""
    t: float                 # instante del onset (s, reloj de sesion)
    string: int              # 0 = cuerda mas grave
    fret: int
    finger: int
    measured_hz: float       # fundamental observada en audio
    confidence: float        # coherencia tonal 0..1
