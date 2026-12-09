"""Transformación explícita de puntos 3D entre sistemas de coordenadas."""
from dataclasses import dataclass
import numpy as np

@dataclass
class RigidTransform:
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self):
        self.rotation = np.asarray(self.rotation, dtype=float)
        self.translation = np.asarray(self.translation, dtype=float).reshape(3)
        if self.rotation.shape != (3,3):
            raise ValueError("rotation debe ser 3x3")
        if not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-3):
            raise ValueError("rotation no es ortonormal")
        if not np.isclose(np.linalg.det(self.rotation), 1.0, atol=1e-2):
            raise ValueError("det(rotation) debe ser +1")

    def transform(self, points_xyz):
        points = np.asarray(points_xyz, dtype=float)
        if points.shape[-1] != 3:
            raise ValueError("los puntos deben terminar en dimension 3")
        return points @ self.rotation.T + self.translation
