# Formatos de datos

## data/calibrated/grid.json
Serializacion de FretboardGrid + homografia H (matriz 3x3) + fecha/instrumento.

## NoteEvent (CSV en data/output/<sesion>.csv)
t,string,fret,finger,measured_hz,confidence

## Anotaciones ground truth (data/annotations/<sesion>.csv)
Igual esquema, anotado a mano. Ventana de tolerancia para match: +-80 ms
y coincidencia exacta de (string, fret).
