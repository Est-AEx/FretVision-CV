# Bitacora del proyecto

Registro cronologico de decisiones. Cada sesion de trabajo: nueva entrada.

## Sesion 1 - Definicion del problema
- Detectar posiciones en el diapason de bajo/guitarra sin redes neuronales.
- Viable con vision clasica: geometria manufacturada + regla del 18
  (d_n = L(1-2^(-n/12))) como restriccion fisica contra falsos positivos.
- Riesgos: reflejos especulares, oclusion por la mano, variabilidad por instrumento.

## Sesion 2 - Redefinicion del alcance: transcripcion a tablatura
- Video = donde, audio = cuando. Tracking por marcadores de color (HSV +
  contornos; identifica dedo para digitacion). Validacion cruzada tonal
  (f teorica vs YIN). Salida: tab ASCII / MusicXML.
- MVP: melodia monofonica, tempo lento, 4/6 cuerdas.

## Sesion 3 - Presentacion
- Beamer (espanol, 16:9): pipeline de 8 etapas, hitos M1-M5 con criterios,
  metricas, ablaciones, riesgos. Pendiente: figura de reticula propia.

## Sesion 4 - Diseno del repositorio
- Paquete src/tablature por etapas; calibracion serializada separada del
  runtime; ramas video/audio desacopladas convergiendo en fusion/;
  eventos con confidence; fixtures sinteticas para tests sin grabaciones.

## Sesion 5 - Vistas de camara
- Analizada vista frontal: valida pero con offset marcador->contacto a
  calibrar, ROI recortado, cuerdas por bordes. Soportar ambas por config.

## Sesion 6 - Requisitos definitivos (current)
- **Tiempo real** como objetivo; vista **cenital unica** (se descarta la
  frontal); camara USB 2K; entorno Ubuntu/WSL2 (usbipd-win + V4L2).
- Pipeline como stream: 3 hilos (camara, audio, vision), colas acotadas
  drop-old. Procesamiento a ~720p; 2K solo para calibracion.
- Emision de notas diferida ~300 ms para validacion tonal (trade-off deliberado).
- Onsets/pitch en vivo con numpy puro; librosa solo offline.
- Lenguaje: mantener Python (operaciones pesadas corren en C via OpenCV/NumPy);
  medir antes de migrar; si procede, portar solo el modulo caliente
  (candidato: tracking) a C++/pybind11 o Rust/PyO3.
- Estructura de repo generada con notebook `generador_repo.py`.

## Proximos pasos
- [ ] Verificar acceso a camara bajo WSL2 (usbipd-win) y fijar formato/resolucion.
- [ ] M1: captura estable 30 fps; grabar sesion de calibracion.
- [ ] M2: reticula validada (testear con fixtures sinteticas primero).
- [ ] M4: pipeline_rt con 3 hilos; medir presupuesto de latencia por etapa.
- [ ] M5: evaluacion offline contra anotaciones + ablaciones.
