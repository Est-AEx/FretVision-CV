# Repositorio `tablature-vision` — objetivo: tiempo real, vista cenital

**Objetivo del sistema**: transcribir una melodía monofónica a tablatura en **tiempo real**, con cámara USB 2K en vista cenital, sin redes neuronales.

**Entorno de trabajo**: Ubuntu en WSL2 (Windows 11).

---

## 1. Decisiones fijadas

1. **Vista única: cenital.** Se elimina la vista frontal y todo su soporte (`finger_offset.py`, `camera_view` en config). Simplifica calibración, detección de cuerdas y tracking.
2. **Tiempo real como requisito**, no como extensión. El pipeline se rediseña como stream continuo: captura → procesamiento por frame → emisión incremental de notas.
3. **Cámara USB 2K**: no se procesa 2K completo. La detección/tracking corre a resolución reducida (≥720p suficiente para tracking por color); resolución completa solo para calibración.
4. **WSL2**: accede a la webcam vía `usbipd-win` (adjuntar el dispositivo USB al WSL) y captura con OpenCV + backend V4L2. Alternativa si falla: capturar del lado Windows y enviar frames por socket local (mismos formatos de mensaje). Documentar el método elegido en `docs/setup.md`.

---

## 2. Estructura de carpetas

```
tablature-vision/
│
├── README.md
├── BITACORA.md
├── pyproject.toml               # opencv-python, librosa, numpy, sounddevice, soundfile, pyyaml
├── Makefile
├── .gitignore                   # ignora data/raw, data/output, *.mp4, *.wav
│
├── config/
│   ├── default.yaml             # fps, resolución de procesamiento, umbrales HSV, umbral de confianza,
│   │                            # presupuesto de latencia, tasa de decimación de frames
│   └── instruments/
│       ├── bass_4.yaml
│       └── guitar_6.yaml
│
├── data/
│   ├── calibrated/              # retícula serializada por sesión (JSON)
│   ├── recordings/              # sesiones grabadas (para evaluación offline; no versionado)
│   ├── annotations/             # ground truth (versionado)
│   └── output/                  # tabs en curso y finales
│
├── src/tablature/
│   ├── types.py                 # FretboardGrid, FingerEvent, NoteEvent, FramePacket, StreamConfig
│   │
│   ├── io/
│   │   ├── camera.py            # Captura threaded con buffer acotado (drop old frames si atrasa)
│   │   ├── recorder.py          # Guarda video+audio crudo en paralelo para evaluación offline
│   │   └── usb_wsl.md           # (nota de setup) usbipd-win, device path, resolución soportada
│   │
│   ├── calibration/
│   │   ├── segment_mastil.py
│   │   ├── corners.py
│   │   ├── rectify.py
│   │   └── (uno por instrumento: validar y serializar FretboardGrid)
│   │
│   ├── detection/
│   │   ├── frets.py             # Canny + HoughLinesP + filtro orientación
│   │   ├── strings.py           # Banda de cuerdas por bordes del diapasón (cenital)
│   │   └── grid_model.py        # d_n = L(1-2^(-n/12)), mínimos cuadrados, purga de falsos positivos
│   │
│   ├── tracking/
│   │   ├── colors.py            # Calibración HSV por marcador
│   │   ├── fingers.py           # Threshold + morfología + contornos → centroides
│   │   └── smoother.py          # Asociación frame-a-frame + suavizado exponencial
│   │
│   ├── audio/
│   │   ├── capture.py           # Callback de sounddevice → ring buffer de samples
│   │   ├── onsets_rt.py         # Flujo espectral sobre ventana rodante (real-time)
│   │   └── pitch_rt.py          # Fundamental sobre la ventana del onset (YIN)
│   │
│   ├── fusion/
│   │   ├── mapper.py            # Centroide → (cuerda, traste)
│   │   ├── events.py            # Onset + posición → NoteEvent; histéresis anti-rebote
│   │   └── validate.py          # f_esperada ≈ f_medida → confidence; emisión diferida ~300 ms
│   │
│   ├── notation/
│   │   ├── tab_writer.py        # Tab ASCII incremental (append por nota confirmada)
│   │   └── musicxml.py          # Export final opcional
│   │
│   ├── pipeline_rt.py           # Orquestador del stream: 3 hilos (captura, visión, audio) + cola de fusión
│   └── utils/
│       ├── viz.py               # Overlay en vivo: retícula + centroides + última nota
│       └── geometry.py
│
├── scripts/
│   ├── calibrate_camera.py      # Offline, una vez por instrumento/montaje
│   ├── capture_finger_colors.py
│   ├── run_realtime.py          # Modo en vivo: muestra overlay + tab incremental
│   ├── run_offline.py           # Misma lógica sobre grabación (para desarrollo y evaluación)
│   └── evaluate.py
│
├── tests/
│   ├── test_grid_model.py
│   ├── test_mapper.py
│   ├── test_events.py
│   └── fixtures/                # Diapasones sintéticos + clips cortos
│
└── docs/
    ├── setup.md                 # Montaje: cámara, luz, marcadores, usbipd-win
    ├── realtime.md              # Presupuesto de latencia y decisiones de rendimiento
    └── data_format.md
```

Cambios clave respecto al diseño anterior:

- **Eliminado**: `io/loader.py`, `sync.py` (no hay alineación post-hoc en modo en vivo), `finger_offset.py`, vista frontal.
- **Nuevo**: `io/camera.py` (captura threaded con drop de frames), `audio/capture.py` (ring buffer), `onsets_rt.py`/`pitch_rt.py` (ventanas rodantes), `pipeline_rt.py` con hilos, y `run_offline.py` que reutiliza exactamente la misma lógica sobre grabaciones (esto es lo que permite desarrollar y evaluar sin depender de la latencia del setup).

---

## 3. Arquitectura en tiempo real

**Tres hilos y dos colas acotadas:**

```
Hilo 1: captura cámara ──► cola_frames (capacidad ~5, política drop-old)
Hilo 2: captura audio  ──► ring_buffer de samples (callback de sounddevice)

Hilo principal (visión): toma frame → tracking por color → estado actual de dedos
   (en paralelo, el audio procesa el ring buffer → onsets + pitch de la ventana)

Cola de fusión: NoteEvent candidatos → validate (espera ~300 ms de audio posterior
   para medir la fundamental) → nota confirmada → append a la tab + overlay en vivo
```

**Presupuesto de latencia (objetivo < 350 ms de extremo a extremo):**

| Concepto | Presupuesto |
|---|---|
| Captura + cola | < 40 ms |
| Downscale + tracking por frame | < 20 ms/frame (a 720p es holgado) |
| Ventana de onset espectral | ~50 ms de análisis |
| Espera para validar fundamental | ~300 ms (limitante principal, aceptable: la nota ya está sonando) |

Notas de diseño:

- **Decimación**: procesar tracking cada frame a 720p; la retícula ya está calibrada, no se recalcula nunca en vivo.
- **La validación tonal exige mirar ~300 ms hacia adelante** en el audio: en vivo significa diferir la emisión de la nota ese margen. Es el compromiso correcto: emitir sin validar genera errores visibles en la tab; 300 ms de retraso no molesta al intérprete.
- **Drop-old en las colas**: si un frame llega tarde se descarta; el sistema prioriza frescura sobre completitud. En `run_offline.py` no se descarta nada (misma lógica, tiempo real desactivado).
- **El hilo de audio no usa librosa en caliente**: `onsets_rt.py` implementa flujo espectral directo con numpy (STFT sobre ventana rodante) porque cargar librosa por llamada añade overhead; librosa queda para el modo offline.

---

## 4. ¿Otro lenguaje para optimizar?

**Criterio: no migrar nada hasta medir; empezar en Python puro.** Justificación:

- Todas las operaciones pesadas del pipeline (rectificación, Canny/Hough, threshold HSV, morfología, STFT, YIN) corren en **C dentro de OpenCV/NumPy**: el Global Interpreter Lock no es el cuello de botella aquí, y a 720p/30 fps hay margen sobrado en un CPU moderno.
- El cuello de botella real será la **validación tonal** (300 ms de espera) y la captura, no el cómputo.
- Plan de rendimiento documentado en `docs/realtime.md`:
  1. Medir con `time.perf_counter()` por etapa y `py-spy` si algo tintanea.
  2. Optimizaciones baratas primero: reducir resolución de procesamiento, decimar frames (tracking en 4 de cada 5), reutilizar buffers con `np.empty` en vez de alocar por frame.
  3. Solo si la medición lo justifica: mover un módulo caliente a **C++ (pybind11)** o **Rust (PyO3)** — candidato natural sería `tracking/fingers.py`. No migrar el pipeline completo.

---

## 5. Bitácora

### Sesión 1 — Definición del problema
- Idea: detectar posiciones en el diapasón de bajo/guitarra **sin redes neuronales** (restricción del proyecto).
- Decisión: viable con visión clásica; geometría manufacturada del diapasón + regla del 18 como restricción física.
- Pipeline inicial: rectificación → Hough de trastes → validación geométrica → detección de marcas → mapeo musical.
- Riesgos: reflejos especulares, oclusión por la mano, variabilidad por instrumento.

### Sesión 2 — Redefinición del alcance: transcripción
- Nuevo objetivo: generar tablatura según dónde pulsan los dedos durante una melodía.
- Decisiones: video = dónde, audio = cuándo; tracking por marcadores de color (HSV + contornos, identifica dedo para digitación); validación cruzada frecuencia teórica vs. fundamental medida (YIN); salida tab ASCII con MusicXML opcional.
- MVP: melodía monofónica, tempo lento, 4/6 cuerdas, audio sincronizado.

### Sesión 3 — Presentación
- Presentación Beamer (español, 16:9): motivación, pipeline de 8 etapas, hitos M1–M5 con criterios de aceptación, métricas (precisión por nota, onsets perdidos/espurios), ablaciones, tabla de riesgos.
- Pendiente: sustituir figura placeholder de retícula.

### Sesión 4 — Diseño del repositorio
- Estructura: paquete `src/tablature/` por etapas, `scripts/` de CLI, tests con fixtures sintéticas.
- Decisiones: calibración serializada separada del runtime; ramas video/audio desacopladas convergiendo en `fusion/`; eventos con `confidence`; fixtures sintéticas del diapasón.

### Sesión 5 — Evaluación de vistas de cámara
- Se analizó la vista frontal como alternativa práctica. Conclusión: válida, pero introduce offset marcador→contacto a calibrar, ROI recortado, detección de cuerdas por bordes.
- Decisión adoptada entonces: soportar ambas vistas por configuración.

### Sesión 6 — Fijación de requisitos definitivos (actual)
- **Requisitos fijados**: tiempo real como objetivo; vista **cenital única** (se descarta la vista frontal y todo su soporte de diseño); cámara USB 2K; entorno Ubuntu/WSL2.
- Cambios arquitectónicos derivados:
  - Pipeline rediseñado como stream: 3 hilos (cámara, audio, visión) con colas acotadas y política drop-old.
  - Procesamiento a resolución reducida (~720p); 2K solo para calibración.
  - Emisión de notas diferida ~300 ms para permitir la validación tonal (medida de fundamental con audio posterior). Trade-off aceptado deliberadamente.
  - Onsets en vivo implementados con STFT/numpy propio; librosa reservado al modo offline.
  - Eliminados `loader.py`/`sync.py`; añadido `run_offline.py` que reutiliza la misma lógica sobre grabaciones para desarrollo y evaluación.
- WSL2: acceso a cámara vía `usbipd-win` + V4L2; alternativa documentada de captura lado-Windows con transporte por socket. Detalle en `docs/setup.md`.
- Lenguaje: se decide **no migrar a otro lenguaje por ahora**. Las operaciones pesadas corren en C (OpenCV/NumPy); el presupuesto de latencia está dominado por la ventana de validación, no por el cómputo. Plan: medir por etapa, optimizar resolución/decimación/buffers, y solo si la medición lo justifica, portar un módulo caliente a C++ (pybind11) o Rust (PyO3).
- Hitos redefinidos para tiempo real:
  - M1: montaje + captura funcionando bajo WSL (video estable 30 fps).
  - M2: retícula validada offline (fixtures sintéticas → grabación real).
  - M3: tracking por color estable en vivo (>95% de frames con centroides correctos).
  - M4: fusión en vivo con latencia total < 350 ms verificada.
  - M5: tablatura incremental correcta sobre melodía de prueba + evaluación offline contra anotaciones.

### Próximos pasos
- [ ] Verificar acceso a la cámara bajo WSL2 (usbipd-win) y fijar resolución/formato.
- [ ] Grabar sesión de calibración y validar la retícula (M2).
- [ ] Implementar `pipeline_rt.py` con los tres hilos y medir presupuesto de latencia por etapa.
- [ ] Prototipo de `onsets_rt.py` con STFT propia.
