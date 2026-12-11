class EventFusion:
    """
    Combina posiciones detectadas visualmente con
    la validación de actividad de audio.

    Solo genera un evento cuando:
    1. Existe al menos una posición válida.
    2. El detector de audio confirma actividad.
    """

    def __init__(self, fretboard_model):
        self.fretboard_model = fretboard_model

    def process(self, marks, audio_detected):
        if not audio_detected:
            return None

        positions = {}

        for mark in marks:
            position = self.fretboard_model.locate(
                mark.x,
                mark.y,
            )

            if position is None:
                continue

            string = position.string
            fret = position.fret

            # Si hay varios dedos sobre una cuerda,
            # prevalece el que esté en el traste más alto.
            if (
                string not in positions
                or fret > positions[string]
            ):
                positions[string] = fret

        if not positions:
            return None

        return {
            "positions": positions,
        }
