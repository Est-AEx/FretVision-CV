"""Tracking de dedos por color: threshold HSV + apertura morfologica +
findContours -> centroides por marcador. TODO(m3)

Entrada: frame rectificado + rangos HSV calibrados.
Salida: list[FingerEvent] del frame (t, finger_id, x, y).
Filtrar blobs por min_blob_area_px de config.tracking.
"""
