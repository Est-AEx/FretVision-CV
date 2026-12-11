
import numpy as np


class OnsetDetector:
    """
    Detector sencillo de actividad mediante energía RMS.

    El audio se utiliza exclusivamente para validar ejecuciones.
    No intenta identificar notas musicales ni frecuencias.
    """

    def __init__(
        self,
        sample_rate=44100,
        threshold=0.025,
        min_delta=0.012,
        cooldown=0.12,
    ):
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.min_delta = min_delta
        self.cooldown = cooldown

        self.previous_rms = 0.0

        self.samples_since_event = int(
            sample_rate * cooldown
        )

    def process(self, samples):
        """
        Recibe un bloque de audio mono.

        Acepta muestras float normalizadas o enteros PCM.

        Devuelve True cuando detecta actividad suficiente.
        """

        samples = np.asarray(samples)

        if samples.size == 0:
            return False

        if np.issubdtype(samples.dtype, np.integer):
            max_value = np.iinfo(samples.dtype).max

            samples = (
                samples.astype(np.float32) / max_value
            )
        else:
            samples = samples.astype(np.float32)

        rms = float(
            np.sqrt(np.mean(samples ** 2))
        )

        self.samples_since_event += samples.size

        enough_volume = (
            rms >= self.threshold
        )

        sudden_change = (
            rms - self.previous_rms
        ) >= self.min_delta

        cooldown_finished = (
            self.samples_since_event
            >= self.sample_rate * self.cooldown
        )

        detected = (
            enough_volume
            and sudden_change
            and cooldown_finished
        )

        if detected:
            self.samples_since_event = 0

        self.previous_rms = rms

        return detected

    def reset(self):
        """
        Reinicia el estado interno del detector.
        """

        self.previous_rms = 0.0

        self.samples_since_event = int(
            self.sample_rate * self.cooldown
        )
