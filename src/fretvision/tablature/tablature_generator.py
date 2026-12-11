
class TablatureGenerator:
    """
    Generador de tablatura para bajo de cuatro cuerdas.

    Cada evento validado genera una columna.

    Si el evento contiene detecciones de dos o más cuerdas,
    cada posición de esa columna recibe un signo '!'.

    No calcula duraciones ni nombres de notas.
    """

    def __init__(self):
        self.strings = [1, 2, 3, 4]
        self.columns = []

    def add_event(self, event):
        """
        Agrega un evento validado a la tablatura.

        Devuelve True si se agregó correctamente.
        """

        if event is None:
            return False

        positions = event.get("positions", {})

        if not positions:
            return False

        # Normalizamos las claves y los valores.
        column_positions = {
            int(string): int(fret)
            for string, fret in positions.items()
        }

        # Detectamos múltiples cuerdas.
        # Esto también permite trabajar con eventos antiguos
        # que todavía no tengan el campo multiple_detection.
        multiple_detection = event.get(
            "multiple_detection",
            len(column_positions) >= 2,
        )

        # Validamos que las cuerdas pertenezcan al bajo de 4 cuerdas.
        if any(
            string not in self.strings
            for string in column_positions
        ):
            raise ValueError(
                "El evento contiene una cuerda inválida."
            )

        if any(
            fret < 0
            for fret in column_positions.values()
        ):
            raise ValueError(
                "Los números de traste no pueden ser negativos."
            )

        self.columns.append(
            {
                "positions": column_positions,
                "multiple_detection": multiple_detection,
            }
        )

        return True

    def render(self):
        """
        Genera la representación textual de la tablatura.

        Todas las filas comparten el mismo ancho de columna
        para mantener la alineación vertical.
        """

        # Calculamos el ancho necesario para cada columna.
        column_widths = []

        for column in self.columns:
            positions = column["positions"]
            multiple = column["multiple_detection"]

            tokens = []

            for fret in positions.values():
                token = str(fret)

                if multiple:
                    token += "!"

                tokens.append(token)

            width = max(
                [5] + [len(token) + 2 for token in tokens]
            )

            column_widths.append(width)

        lines = []

        for string in self.strings:
            line = f"{string}|"

            for index, column in enumerate(self.columns):
                positions = column["positions"]
                multiple = column["multiple_detection"]

                width = column_widths[index]

                if string in positions:
                    token = str(positions[string])

                    if multiple:
                        token += "!"

                    cell = token.center(
                        width,
                        "-",
                    )
                else:
                    cell = "-" * width

                line += cell

            line += "|"
            lines.append(line)

        return "\n".join(lines)

    def clear(self):
        """
        Borra todas las columnas de la tablatura.
        """

        self.columns.clear()

    def save(self, path):
        """
        Guarda la tablatura en un archivo de texto.
        """

        with open(
            path,
            "w",
            encoding="utf-8",
        ) as file:
            file.write(self.render())
            file.write("\n")
