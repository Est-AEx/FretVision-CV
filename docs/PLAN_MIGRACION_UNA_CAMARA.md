# Plan de migración

Nuevo punto de entrada: `python scripts/run_single_camera.py`.
Nueva configuración: `config/single_camera.yaml`.

Conserva temporalmente el código dual como legado. Hitos: abrir cámara, fijar montaje,
delimitar ROI, identificar cuerdas/trastes, calibrar geometría, detectar y seguir dedos,
inferir contactos, integrar audio y evaluar tablatura contra ejemplos etiquetados.
