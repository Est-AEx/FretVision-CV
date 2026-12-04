# Presupuesto de latencia y decisiones de rendimiento

Objetivo: < 350 ms extremo a extremo (config.latency_budget_ms).

| Concepto                          | Presupuesto |
|---|---|
| Captura + cola (drop-old)          | < 40 ms |
| Downscale + tracking por frame     | < 20 ms/frame (720p) |
| Ventana de onset espectral         | ~50 ms |
| Espera validacion fundamental      | ~300 ms (limitante) |

Politicas:
- Colas acotadas drop-old: frescura sobre completitud.
- La reticula se calibra una vez y nunca se recalcula en vivo.
- Onsets/pitch en vivo con numpy puro (sin librosa en el camino caliente).

Medicion (rellenar tras M4):
| Etapa | p50 (ms) | p95 (ms) |
|---|---|---|
| captura | - | - |
| rectify+tracking | - | - |
| onset | - | - |
| validate total | - | - |

Plan de optimizacion (solo si se incumple el presupuesto):
1. Reducir proc_width/proc_height.
2. Decimar frames de tracking (procesar 4 de cada 5).
3. Reutilizar buffers (np.empty) en vez de alocar por frame.
4. Portar modulo caliente (candidato: tracking/fingers.py) a C++ (pybind11)
   o Rust (PyO3). Nunca antes de medir con py-spy.
