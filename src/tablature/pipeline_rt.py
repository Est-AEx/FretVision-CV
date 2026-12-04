"""Orquestador en tiempo real: 3 hilos (camara, audio, vision) + colas acotadas.

TODO(m4):
  hilo camara   -> queue_frames(maxsize=thread_buffer, drop-old)
  hilo audio    -> ring buffer + onsets_rt/pitch_rt
  hilo vision   -> rectify -> tracking -> estado de dedos actual
  fusion        -> en cada onset: mapper -> validate (diferido) -> TabWriter
  presupuesto: ver docs/realtime.md (<350 ms extremo a extremo)
Debe instrumentarse con time.perf_counter() por etapa para docs/realtime.md.
"""
