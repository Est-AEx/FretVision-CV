
# FretVision-CV — Dual Camera Prototype

Prototipo de investigación para convertir melodías monofónicas de guitarra/bajo en tablatura usando visión por computador y audio.

## Arquitectura
- **Cámara frontal:** diapasón, dedos, trastes y posibles contactos.
- **Cámara desde clavijero/cejuela:** origen, orden y geometría de las cuerdas.
- **Audio opcional:** detección de ataques y frecuencia fundamental.
- **Fusión:** combina evidencia temporal y geométrica.
- **Salida:** tablatura ASCII incremental.

Las dos cámaras no se consideran automáticamente un par estéreo. Calibra intrínsecamente cada una por separado. La calibración extrínseca estéreo requiere un patrón común visible en ambas. Si las vistas no se solapan, registra el instrumento mediante una referencia física/modelo geométrico.

## Instalación
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,audio]"
```
Si aún no quieres audio: `pip install -e ".[dev]"`.

## Inicio
1. Edita `config/default.yaml`, en especial `cameras.front.index` y `cameras.headstock.index`.
2. `fretvision devices`
3. `fretvision inspect --config config/default.yaml`
4. `fretvision run --config config/default.yaml`
5. `pytest -q`

Pulsa `q` en la ventana de vídeo para salir.

## Calibración
Captura 15–25 imágenes variadas de tablero ajedrezado por cámara. Colócalas en `data/calibrated/front/` y `data/calibrated/headstock/`.
```bash
fretvision calibrate --camera front --images data/calibrated/front
fretvision calibrate --camera headstock --images data/calibrated/headstock
```
`BOARD_SIZE` indica esquinas interiores. La calibración intrínseca no alinea las dos vistas.

## Estructura
`config/` configuración; `data/` capturas locales; `docs/` diseño; `src/fretvision/` módulos; `tests/` pruebas; `scripts/` utilidades.

## Estado
Incluye captura concurrente de dos cámaras con colas acotadas, timestamps monotónicos de software, escaneo de dispositivos, calibración intrínseca independiente, preprocesamiento y líneas exploratorias, pitch YIN simplificado, mapeo de notas y tablatura básica.

Pendiente de validar: sincronización hardware, detección robusta de dedos/contactos, asociación geométrica entre vistas, polifonía, dataset etiquetado y latencia end-to-end. No es todavía un transcriptor fiable.

## WSL2
Si OpenCV no ve las cámaras, revisa passthrough USB con `usbipd-win`, o captura en Windows y transmite frames a WSL2. Es una cuestión de acceso al dispositivo/driver.
