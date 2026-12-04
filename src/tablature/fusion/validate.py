"""Validacion tonal: f_esperada(grid, cuerda, traste) vs f_medida(pitch_rt).

Difiere la emision validate_wait_ms para disponer de audio posterior.
confidence = coherencia (ej. 1 - |log2(f_med/f_esp)| normalizado); aceptar
si supera config.fusion.confidence_threshold. TODO(m4): cola de emision.
"""
