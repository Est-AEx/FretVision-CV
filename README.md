# FretVision-CV

Transcripción de **bajo eléctrico de 4 cuerdas** a tablatura usando **visión artificial clásica** (OpenCV) y **procesamiento de señal de audio** (RMS + YIN). Sin redes neuronales.

A partir de un vídeo (o de una cámara) donde se ve el diapasón y se oye el bajo, el sistema indica **qué cuerda y qué traste** se tocan y genera:

- una **copia del vídeo** con cuerdas, trastes y referencias dibujados, el punto de contacto de cada dedo y la nota que suena,
- la **tablatura** en un `.txt`,
- un archivo **MIDI** con las notas y sus duraciones.

No se busca transcribir ritmo musical exacto: la duración de cada nota se aproxima por el tiempo hasta la siguiente.

---

## Estado actual del proyecto

| Área | Estado |
|---|---|
| Procesamiento de **vídeo grabado** (mp4, MTS, mov…) de extremo a extremo | Implementado y verificado con vídeo sintético (mp4 y MTS) |
| Calibración automática del diapasón (cuerdas, trastes, marcadores, numeración) | Implementada; verificada con una foto real del bajo y con escenas sintéticas |
| Filtros de brillo/contraste configurables por cámara y para vídeo | Implementado y verificado con imagen sintética oscura |
| Identificación de la nota por frecuencia (YIN) y cruce con los dedos | Implementado y verificado con audio sintético |
| Tablatura, MIDI, CSV de eventos, vídeo anotado con audio | Implementado y verificado con datos sintéticos |
| Modo **cámara en vivo** | Implementado a medias: preprocesado, puntos de contacto y tablatura por criterio visual. **Sin** identificación de nota por frecuencia |
| Pruebas con **tus grabaciones reales** (cámara externa, marcas verdes, audio) | **Pendiente** |

Lo que todavía no está validado con datos reales: el rango HSV de las marcas verdes, los umbrales de audio con ruido de sala, la sincronía audio/vídeo de las grabaciones, y el micrófono en WSL2.

---

## Cómo funciona

1. **Preprocesado de imagen** de cada fotograma (auto-exposición, gamma, CLAHE, etc.). Configurable por perfil: `external`, `hp` y `video`.
2. **Audio**: se extrae del vídeo con ffmpeg, se detectan los ataques (RMS sobre ventana deslizante) y se mide la altura de cada nota con **YIN**.
3. **Calibración del diapasón** con fotogramas del propio vídeo:
   - 4 cuerdas por proyección de filas,
   - trastes por proyección de columnas + ajuste de la red geométrica x = (x0 + s·2^(−k/12)) / (1 + c·2^(−k/12)), que admite perspectiva,
   - marcadores circulares del diapasón; el **marcador doble** fija el traste 12 y con él la numeración real.
4. **Dedos**: marcas verdes segmentadas en HSV → centroides → (cuerda, traste) → contactos estables entre fotogramas.
5. **Cruce notas/posiciones**: por cada ataque se consideran los contactos de la ventana temporal alrededor; se elige la posición cuya frecuencia teórica (según la afinación) coincide con la medida. Una cuerda sin dedo cuenta como cuerda al aire.
6. **Salidas**: tablatura, MIDI (duración = 95 % del tiempo hasta la siguiente nota), CSV y vídeo anotado.

Si la frecuencia no es fiable se usa el criterio visual: el traste más alto por cuerda, y varias cuerdas detectadas se marcan con `!` en la tablatura.

### Qué se dibuja en el vídeo

- Cuerdas (verde), trastes (azul claro, numerados) y marcadores de referencia (naranja; el doble, amarillo).
- **Punto rojo** en el centro del segmento del traste donde hay un dedo.
- **Circunferencia blanca** alrededor del punto cuando esa es la nota que suena.
- **Leyenda** arriba a la derecha con nota, cuerda, traste y frecuencia, que cambia con cada nota nueva.

---

## Requisitos

- Python 3.10+
- `numpy`, `opencv-python`, `pyyaml`
- **ffmpeg** (para extraer el audio y escribir el vídeo con sonido): `sudo apt install ffmpeg` o `pip install imageio-ffmpeg`
- `sounddevice` (opcional, solo para micrófono en vivo; necesita PortAudio)

```bash
pip install -r requirements-fretvision.txt
```

Entorno de desarrollo del proyecto: Ubuntu sobre WSL2, entorno virtual `aexxx`, VS Code conectado a WSL.

---

## Uso rápido (vídeo grabado)

```bash
# 1) Comprobar la instalación (no necesita cámara ni micrófono)
python scripts/selftest.py

# 2) Procesar un vídeo
python scripts/process_video.py data/videos/toma.mp4

# Prueba corta, o repetir la calibración, o corregir desfase audio/vídeo
python scripts/process_video.py toma.mp4 --max-seconds 20
python scripts/process_video.py toma.mp4 --recalibrate
python scripts/process_video.py toma.mp4 --av-offset -0.08
```

Salidas en `data/output/<nombre>/`:

| Archivo | Contenido |
|---|---|
| `<nombre>_fretvision.mp4` | Vídeo anotado con el audio original |
| `<nombre>_tab.txt` | Tablatura |
| `<nombre>.mid` | Secuencia MIDI |
| `<nombre>_events.csv` | Una fila por nota: tiempo, duración, nota, cuerda, traste, método, Hz medido/esperado, cents |
| `<nombre>_calibration.json` | Calibración del diapasón |
| `<nombre>_calibration_diagnostic.png` | Imagen para revisar a ojo la calibración |

### Requisitos de la grabación

- **Cámara fija** durante todo el vídeo (la calibración se hace una vez).
- Se deben ver las **4 cuerdas**, varios trastes y el **marcador doble del traste 12**.
- Marcas **verdes** en los dedos que tocan.
- Audio del bajo claro (idealmente directo o con poco ruido de sala).

---

## Scripts

| Script | Para qué sirve |
|---|---|
| `process_video.py` | **Principal**: procesa un vídeo grabado |
| `tune_preprocess.py` | Ajustar brillo/contraste con deslizadores sobre cámara o vídeo y guardar el perfil |
| `tune_hsv.py` | Ajustar el rango HSV de las marcas verdes (sobre la imagen ya filtrada) |
| `inspect_fretboard.py` | Calibrar sobre una foto y generar el diagnóstico |
| `calibrate_from_camera.py` | Calibrar con un fotograma de la cámara activa |
| `calibrate_audio.py` | Sugerir umbrales de audio a partir de una grabación de silencio y otra tocando |
| `run_fretvision.py` | Modo cámara en vivo |
| `selftest.py` | Prueba de punta a punta con datos sintéticos |
| `run_single_camera.py` | Programa de cámara original (no se modifica) |

---

## Configuración

Todo está en **`config/fretvision.yaml`**, común a cámara en vivo y vídeo grabado:

- `preprocess`: perfiles de filtros de imagen. `external` (webcam AC-933056, muy oscura) y `hp` tienen su propio perfil; los archivos usan `video`. Cada perfil solo escribe lo que cambia respecto a `default`.
- `camera_controls`: controles de hardware de la cámara (brillo, ganancia, exposición) si el filtro no basta.
- `video`, `calibration`: `fps_override`, número de fotogramas para calibrar, `flip_strings`, parámetros del calibrador (por ejemplo `deskew_range_deg` si el mástil está inclinado).
- `tracker`, `contacts`: HSV de las marcas verdes y estabilidad de los contactos.
- `audio`: umbrales (`auto` por defecto), filtro paso-bajo, rango de frecuencias, medición de altura.
- `notes`: afinación (`[G2, D2, A1, E1]`), `tuning_offset_cents`, tolerancia en cents, notas al aire.
- `fusion`, `duration`, `midi`, `tablature`, `output`.

La cámara en vivo se sigue eligiendo en `config/single_camera.yaml` (`camera.active: external | hp`).

### Cámaras

| Cámara | Resolución configurada |
|---|---|
| Webcam externa AC-933056 | 1920 × 1080 |
| HP Wide Vision HD (integrada) | 1280 × 720 |

---

## Estructura del repositorio

```
config/            single_camera.yaml, fretvision.yaml
scripts/           scripts ejecutables (ver tabla)
src/fretvision/
  vision/          single_camera, preprocess, fretboard_calibrator, fretboard_model
  tracking/        finger_tracker, contact_tracker
  audio/           onset_detector, pitch_detector, audio_analysis, audio_input, music_utils
  core/            video_processor, note_resolver, event_fusion, overlay, media_io, camera_source, pipeline
  tablature/       tablature_generator, duration, midi_export
```

---

## Limitaciones conocidas

- La **numeración de trastes** depende del marcador doble del traste 12 (o, con menos confianza, del patrón de marcadores simples). Si no se ve, la calibración queda incompleta y el programa se detiene en lugar de inventar números.
- **Monofónico**: se asume una nota a la vez. Cuando varios dedos están sobre distintas cuerdas, la frecuencia decide cuál sonó.
- La marca está sobre el dedo, no sobre el diapasón: puede haber un error de ±1 traste por paralaje.
- Si el bajo está desafinado respecto a la afinación configurada, hay que compensarlo con `notes.tuning_offset_cents`.
- Las duraciones son aproximadas (tiempo hasta la siguiente nota) y el MIDI no está cuantizado.
- En el modo en vivo la nota aún no se identifica por frecuencia.

---

## Próximos pasos

1. Probar con grabaciones reales y ajustar perfil de brillo de la cámara externa, HSV de las marcas verdes y umbrales de audio.
2. Revisar la sincronía audio/vídeo con `--av-offset` y las ventanas de `fusion`.
3. Medir la tasa de acierto contra una tablatura conocida.
4. Llevar la identificación por frecuencia al modo en vivo.
5. Valorar cuantización opcional del MIDI.

---

## Decisiones de diseño

- Sin redes neuronales: visión clásica y DSP.
- El audio **valida** que hubo una ejecución y mide la altura; la posición sale de la visión.
- No se usa la cejuela como referencia obligatoria; no se asume que los trastes están equiespaciados.
- No se registran detecciones visuales sin validación de audio.
- Una calibración insuficiente nunca se rellena con numeraciones inventadas.
- El sistema de cámara existente (`single_camera.py`, `run_single_camera.py`) no se modifica.