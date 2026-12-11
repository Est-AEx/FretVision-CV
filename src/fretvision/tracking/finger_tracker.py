
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FingerMark:
    x: float
    y: float
    area: float
    bbox: tuple


class FingerTracker:
    """
    Detector clásico de marcas verdes mediante HSV y contornos.

    Devuelve las posiciones normalizadas de las marcas encontradas.
    No utiliza redes neuronales.
    """

    def __init__(
        self,
        lower=(35, 50, 40),
        upper=(90, 255, 255),
        min_area=40,
        max_area=10000,
    ):
        self.lower = np.array(
            lower,
            dtype=np.uint8,
        )

        self.upper = np.array(
            upper,
            dtype=np.uint8,
        )

        self.min_area = min_area
        self.max_area = max_area

        self.kernel = np.ones(
            (3, 3),
            np.uint8,
        )

    def detect(self, frame):
        """
        Detecta marcas verdes en una imagen BGR.

        Devuelve:
            marks: lista de FingerMark.
            mask: máscara binaria de las regiones verdes.
        """

        hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV,
        )

        mask = cv2.inRange(
            hsv,
            self.lower,
            self.upper,
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            self.kernel,
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            self.kernel,
        )

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        height, width = frame.shape[:2]

        marks = []

        for contour in contours:
            area = cv2.contourArea(contour)

            if not self.min_area <= area <= self.max_area:
                continue

            moments = cv2.moments(contour)

            if moments["m00"] == 0:
                continue

            px = moments["m10"] / moments["m00"]
            py = moments["m01"] / moments["m00"]

            x, y, w, h = cv2.boundingRect(contour)

            marks.append(
                FingerMark(
                    x=px / width,
                    y=py / height,
                    area=area,
                    bbox=(x, y, w, h),
                )
            )

        return marks, mask

    @staticmethod
    def annotate(frame, marks):
        """
        Dibuja las marcas detectadas sobre una copia de la imagen.
        """

        output = frame.copy()

        height, width = output.shape[:2]

        for mark in marks:
            px = int(mark.x * width)
            py = int(mark.y * height)

            cv2.circle(
                output,
                (px, py),
                8,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                output,
                "GREEN",
                (px + 10, py),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        return output
