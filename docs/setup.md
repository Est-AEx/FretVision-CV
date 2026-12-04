# Montaje fisico y acceso a camara en WSL2

## Camara
- Vista cenital, fija (soporte/tripode sobre el mastil), sin zoom digital.
- Luz difusa constante; sin reflejos directos sobre el diapason.

## WSL2 / usbipd-win
1. Windows (admin): `winget install usbipd`
2. `usbipd list` -> BUSID de la camara
3. `usbipd bind --busid <id>` y `usbipd attach --wsl --busid <id>`
4. En Ubuntu: verificar con `ls /dev/video*` y `v4l2-ctl --list-devices`
5. Resoluciones soportadas: `v4l2-ctl -d /dev/video0 --list-formats-ext`

Alternativa si usbipd falla: capturar del lado Windows (script pequeno) y
enviar frames por socket TCP local; el resto del pipeline no cambia.

## Marcadores
Cinta/esmalte de color saturado y poco comun (naranja, verde, magenta), un
color por dedo de la mano izquierda. Calibrar rangos con
scripts/capture_finger_colors.py al inicio de cada sesion.
