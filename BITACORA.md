BITÁCORA DE DESARROLLO
PROYECTO: FretVision-CV
FECHA DE ACTUALIZACIÓN: 09/12/2026

==================================================
1. OBJETIVO GENERAL DEL PROYECTO
==================================================

Desarrollar un sistema de visión artificial capaz de generar tablaturas para un bajo eléctrico de cuatro cuerdas utilizando una cámara y validación mediante audio.

El proyecto utiliza técnicas clásicas de visión artificial y procesamiento digital de señales (DSP), sin utilizar redes neuronales.

El resultado debe indicar qué cuerda y qué traste se están ejecutando, organizando las posiciones detectadas en columnas de tablatura.

No se busca identificar nombres de notas musicales ni representar duraciones musicales precisas.

==================================================
2. DECISIONES DE DISEÑO Y REQUISITOS
==================================================

2.1. Instrumento

- Se utilizará un bajo eléctrico de cuatro cuerdas.
- El bajo es monofónico: normalmente solo debe sonar una cuerda a la vez.
- Se evitarán técnicas de ejecución que puedan provocar confusiones durante las pruebas.

2.2. Detección visual

- La cámara determinará la posición de los dedos.
- Se utilizarán marcas verdes colocadas en los dedos.
- Las marcas se detectarán mediante segmentación HSV con OpenCV.
- La posición visual se convertirá en una cuerda y un número de traste.
- Si existen varios dedos detectados sobre una misma cuerda, prevalecerá el que se encuentre en el traste de mayor número.

2.3. Validación mediante audio

- El audio no identificará notas musicales.
- El audio no determinará la posición de los dedos.
- Su única función será validar que realmente se produjo una ejecución.
- Si existe una detección visual, pero el audio no supera el umbral establecido, no se registrará el evento.
- Se utilizará inicialmente energía RMS y cambios de energía para detectar actividad.
- Los umbrales deberán calibrarse mediante pruebas reales.

2.4. Detecciones múltiples

Aunque el bajo es monofónico, se contempla una situación especial:

Si el audio valida una ejecución y la visión detecta dos o más cuerdas pulsadas simultáneamente, el sistema deberá registrar todas las posiciones detectadas en una misma columna de tablatura.

Cada número de traste involucrado deberá llevar un signo de exclamación terminal (!).

Ejemplo conceptual:

1|--5!-----|
2|--3!-----|
3|---------|
4|---------|

Esto permitirá identificar que se produjo una detección visual múltiple, sin descartar información detectada por el sistema.

Las detecciones múltiples no se interpretarán como una ejecución musical polifónica confirmada.

2.5. Generación de tablatura

- Se generarán cuatro líneas, una por cuerda.
- Cada evento validado generará una columna.
- Las posiciones simultáneas estarán alineadas verticalmente.
- No se calcularán duraciones ni nombres de notas.
- Se permitirá registrar nuevamente una posición si el audio valida una nueva ejecución, aunque el dedo no se haya movido.

==================================================
3. ENTORNO DE DESARROLLO Y CÁMARAS
==================================================

Sistema de desarrollo:
- Ubuntu ejecutándose mediante WSL2.
- Python en entorno virtual denominado aexxx.
- Visual Studio Code conectado a WSL.

Repositorio:
https://github.com/Est-AEx/FretVision-CV

Cámaras disponibles:

1. Webcam externa AC-933056.
   Dispositivo:
   /dev/v4l/by-id/usb-Web_Cam_AC-933056_Web_Cam_AC-933056_SN0001-video-index0

   Resolución configurada: 1920 x 1080.
   Bus USB: 2-2.

2. Cámara integrada HP Wide Vision HD.
   Dispositivo:
   /dev/v4l/by-id/usb-DPGJR0B5AKQC1B_HP_Wide_Vision_HD_Camera_0001-video-index0

   Resolución configurada: 1280 x 720.
   Bus USB: 2-6.

Las dos cámaras pueden utilizarse individualmente desde WSL2.

La selección se realiza desde:
config/single_camera.yaml

Valores:
camera.active: external
camera.active: hp

El programa de cámara ya funciona y permite seleccionar cualquiera de los dos dispositivos.

IMPORTANTE:
No modificar el sistema de cámara funcional sin una necesidad concreta.

==================================================
4. SISTEMA DE VISIÓN ARTIFICIAL EXISTENTE
==================================================

Archivo:
src/fretvision/vision/single_camera.py

Contiene procesamiento clásico mediante OpenCV:

- Captura de imágenes.
- Detección de bordes mediante Canny.
- Detección de líneas mediante HoughLinesP.
- Procesamiento HSV.
- Operaciones morfológicas.
- Visualización de resultados.

Script:
scripts/run_single_camera.py

Se ejecuta mediante:

python scripts/run_single_camera.py --config config/single_camera.yaml

El usuario confirmó que la cámara funciona correctamente y que las detecciones geométricas iniciales del bajo se visualizan adecuadamente.

No se debe alterar esta funcionalidad durante la calibración del diapasón.

==================================================
5. MÓDULOS CREADOS
==================================================

Se creó la siguiente estructura:

src/fretvision/
    vision/
        single_camera.py
        fretboard_model.py
        fretboard_calibrator.py

    tracking/
        finger_tracker.py
        __init__.py

    audio/
        onset_detector.py
        __init__.py

    core/
        event_fusion.py
        __init__.py

    tablature/
        tablature_generator.py
        __init__.py

5.1. fretboard_model.py

Responsabilidad:
Representar geométricamente el diapasón.

Funciones principales:

- Mantener las posiciones de las cuatro cuerdas.
- Mantener los límites de los trastes.
- Convertir coordenadas normalizadas en cuerda y traste.
- Convertir coordenadas de píxeles a coordenadas normalizadas.
- Permitir utilizar una referencia de numeración distinta del traste cero.

Se modificó para incorporar:

reference_fret
reference_interval_index

Esto permite utilizar el traste 12 como referencia geométrica, incluso cuando la cejuela no aparece en la imagen.

La numeración real de los trastes se conserva.

La calibración automática todavía no está implementada.

5.2. finger_tracker.py

Responsabilidad:
Detectar las marcas verdes colocadas en los dedos.

Técnicas utilizadas:

- Conversión BGR a HSV.
- Segmentación mediante cv2.inRange.
- Apertura y cierre morfológico.
- Detección de contornos.
- Cálculo de centroides.
- Normalización de coordenadas.

Devuelve objetos FingerMark con:

- Coordenada X.
- Coordenada Y.
- Área.
- Caja delimitadora.

También incluye una función para visualizar las marcas detectadas.

5.3. onset_detector.py

Responsabilidad:
Detectar actividad de audio que valide una ejecución.

Utiliza:

- Energía RMS.
- Umbral mínimo de volumen.
- Cambio repentino de energía.
- Tiempo de espera entre eventos (cooldown).

Parámetros iniciales:

sample_rate = 44100
threshold = 0.025
min_delta = 0.012
cooldown = 0.12

Estos valores son experimentales y deben calibrarse.

Todavía no existe integración definitiva con un micrófono.

5.4. event_fusion.py

Responsabilidad:
Combinar las detecciones visuales con la validación de audio.

Reglas:

- Si el audio no valida la ejecución, no se genera evento.
- Si el audio valida y existen posiciones visuales válidas, se genera un evento.
- Si hay varios dedos sobre una misma cuerda, se selecciona el traste de mayor número.
- Si hay varias cuerdas detectadas, se conservan todas las posiciones.

El módulo devuelve un diccionario con las posiciones detectadas.

5.5. tablature_generator.py

Responsabilidad:
Generar tablatura de cuatro cuerdas.

Funciones:

- add_event()
- render()
- clear()
- save()

Cada evento válido genera una columna.

Se comprobó que puede representar detecciones múltiples con signos de exclamación.

Prueba realizada:

tab.add_event({
    "positions": {
        1: 5,
        2: 3
    },
    "multiple_detection": True
})

tab.add_event({
    "positions": {
        3: 7
    },
    "multiple_detection": False
})

Resultado observado:

1|--5!------|
2|--3!------|
3|-------7--|
4|----------|

La representación de detecciones múltiples funciona correctamente en esta prueba.

==================================================
6. PRUEBAS REALIZADAS
==================================================

Se ejecutó:

python -m compileall -q src/fretvision

Resultado:
No se encontraron errores de sintaxis.

Posteriormente se realizó una prueba de importación de los módulos.

Inicialmente apareció:

ModuleNotFoundError:
No module named 'fretvision.core.event_fusion'

Se revisó el problema y se corrigió la ubicación del archivo.

Resultado final:

Todos los módulos se importaron correctamente.

==================================================
7. CALIBRACIÓN GEOMÉTRICA DEL DIAPASÓN
==================================================

Se decidió implementar una calibración que no dependa de que la cejuela aparezca en cada imagen.

El usuario proporcionó fotografías de su bajo.

Características observadas:

- Cuatro cuerdas.
- Trastes metálicos.
- Marcadores circulares blancos.
- Marcador doble correspondiente al traste 12.
- Imágenes recortadas donde la cejuela puede no aparecer.
- Perspectiva relativamente pequeña en las fotografías proporcionadas.

Se decidió utilizar los marcadores del diapasón como referencias geométricas.

El marcador doble del traste 12 será una referencia importante para determinar la numeración real.

Los marcadores individuales servirán como referencias adicionales para verificar la secuencia.

No se deben asumir separaciones uniformes entre trastes, ya que su distancia disminuye progresivamente hacia el puente.

La calibración deberá reconocer la geometría real observada.

==================================================
8. NUEVO MÓDULO: fretboard_calibrator.py
==================================================

Archivo:

src/fretvision/vision/fretboard_calibrator.py

Se creó un detector inicial de candidatos geométricos utilizando:

- Canny.
- HoughLinesP.
- HoughCircles.
- Agrupación de posiciones.
- Detección de posibles pares de marcadores.

Resultados que proporciona:

- Candidatos a cuerdas.
- Candidatos a trastes.
- Marcadores circulares.
- Pares candidatos a marcador doble.
- Imagen de bordes Canny.

También se creó:

scripts/inspect_fretboard.py

Este script permite cargar una fotografía, ejecutar el calibrador y generar una imagen de diagnóstico.

La imagen resultante utiliza:

Verde: candidatos a cuerdas.
Rojo: candidatos a trastes.
Azul: marcadores circulares.
Amarillo: posibles marcadores dobles.

==================================================
9. PROBLEMAS IDENTIFICADOS EN EL CALIBRADOR
==================================================

Primera prueba:

Se detectaron demasiados falsos positivos.

Resultados observados:

- Cuerdas candidatas: 0.
- Trastes candidatos: 33.
- Marcadores circulares: 116.
- Pares candidatos a marcador doble: 127.

Problemas identificados:

1. El detector de cuerdas exigía segmentos demasiado largos y prácticamente horizontales.
2. Los trastes interrumpen visualmente las líneas de las cuerdas.
3. Los reflejos metálicos producen falsos positivos.
4. HoughCircles detecta reflejos de cuerdas como posibles círculos.
5. El detector de pares dobles conecta puntos que no necesariamente pertenecen a un marcador doble.

Se observó que las cuatro cuerdas sí son claramente identificables visualmente en las fotografías.

Por tanto, el problema está en la estrategia de detección, no en la ausencia de información visual.

Se preparó una segunda versión de fretboard_calibrator.py con:

- Mayor tolerancia a la inclinación de las cuerdas.
- Segmentos horizontales más cortos.
- Agrupación por posición e inclinación.
- Agrupación de segmentos verticales para trastes.
- Parámetros de Hough ajustados.

También se actualizó inspect_fretboard.py para mostrar resultados más detallados en la terminal.

IMPORTANTE:
La segunda versión fue proporcionada para sustituir los archivos completos, pero todavía falta ejecutar y comprobar sus resultados.

No se debe considerar resuelta la detección de las cuatro cuerdas hasta verificar una nueva imagen de diagnóstico.

==================================================
10. DECISIONES TÉCNICAS IMPORTANTES
==================================================

- No utilizar redes neuronales.
- Mantener el sistema de cámara funcional.
- Separar la calibración geométrica del seguimiento de dedos.
- No utilizar el audio para identificar notas.
- No utilizar la cejuela como referencia obligatoria.
- Utilizar el marcador doble del traste 12 como referencia geométrica.
- No asumir que los trastes tienen separaciones uniformes.
- No registrar detecciones visuales que no estén validadas por audio.
- Conservar las detecciones múltiples cuando el audio valide el evento.
- Marcar cada posición de una detección múltiple con !.
- No inventar numeraciones cuando la calibración sea insuficiente.

==================================================
11. ESTADO ACTUAL DEL PROYECTO
==================================================

FUNCIONAL:

- Selección de cámaras.
- Captura de imágenes.
- Procesamiento geométrico inicial.
- Detector de marcas verdes.
- Modelo geométrico inicial.
- Detector experimental de actividad de audio.
- Fusión de visión y audio.
- Generador de tablatura.
- Representación de detecciones múltiples con signos de exclamación.
- Importación de todos los módulos.

EN DESARROLLO:

- Detección confiable de las cuatro cuerdas.
- Detección individual de los trastes.
- Detección confiable de marcadores circulares.
- Identificación del marcador doble del traste 12.
- Calibración automática de la numeración de trastes.
- Adaptación a imágenes parciales y perspectiva.

PENDIENTE:

- Ejecutar la segunda versión del calibrador.
- Analizar la nueva imagen de diagnóstico.
- Ajustar los filtros de detección.
- Obtener geometría confiable del diapasón.
- Probar las marcas verdes sobre el instrumento.
- Calibrar umbrales de audio.
- Integrar los módulos sin alterar el sistema de cámara.
- Realizar pruebas completas de generación de tablatura.

==================================================
12. PRÓXIMOS PASOS
==================================================

1. Ejecutar:

   python -m compileall -q src/fretvision scripts

2. Ejecutar:

   python scripts/inspect_fretboard.py data/calibration/bass_reference.webp

3. Revisar la cantidad de cuerdas detectadas.

4. Comprobar visualmente que las cuatro cuerdas estén correctamente identificadas.

5. Corregir los falsos positivos de trastes y marcadores.

6. Implementar una calibración geométrica confiable basada en las referencias del diapasón.

7. Probar la localización de marcas verdes.

8. Ajustar el detector de audio.

9. Integrar visión, audio y tablatura.

10. Probar las detecciones múltiples y verificar que todas las posiciones se registren en la misma columna con su correspondiente signo de exclamación.

==================================================
FIN DE LA BITÁCORA
==================================================