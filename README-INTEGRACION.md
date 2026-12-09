# Paquete adicional FretVision-CV

Copia `src/` y `tests/` dentro de las carpetas equivalentes de tu repositorio.
No reemplaza los módulos originales.

Incluye:
- `vision/finger_candidates.py`: candidatos de mano/dedos por segmentación HSV.
- `vision/string_lines.py`: segmentos lineales candidatos a cuerdas.
- `geometry/view_association.py`: transformación 3D entre sistemas de cámara.
- `calibration/stereo_calibration.py`: calibración estéreo para cámaras que ven el mismo tablero.
- `diagnostics/latency.py`: métricas de latencia p50/p95.

Dependencias: `numpy`, `opencv-python`, `pytest`.
Prueba desde la raíz: `pytest -q`.

IMPORTANTE: la calibración estéreo solo es válida si ambas cámaras ven el mismo tablero
y las esquinas están emparejadas. Si las vistas no se solapan, calibra cada cámara por
separado y crea una referencia geométrica al instrumento. Los detectores son heurísticos
y necesitan ajuste con imágenes reales; no garantizan detección anatómica de dedos.
