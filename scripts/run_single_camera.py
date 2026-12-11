
from pathlib import Path
import argparse
import time

import cv2
import yaml

from fretvision.vision.single_camera import (
    detect,
    annotate,
    roi_pixels,
)


def open_camera(config):
    camera_cfg = config["camera"]

    active = camera_cfg["active"]
    devices = camera_cfg["devices"]

    if active not in devices:
        raise ValueError(
            f"Camara '{active}' no configurada. "
            f"Disponibles: {list(devices)}"
        )

    cam = devices[active]

    backends = {
        "auto": cv2.CAP_ANY,
        "v4l2": cv2.CAP_V4L2,
    }

    backend_name = camera_cfg.get("backend", "v4l2")

    if backend_name not in backends:
        raise ValueError(f"Backend no soportado: {backend_name}")

    device = cam["device"]
    backend = backends[backend_name]

    cap = cv2.VideoCapture(device, backend)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"No se pudo abrir {cam['name']} "
            f"en {device}"
        )

    fourcc = cam.get("fourcc", "MJPG")

    if fourcc:
        cap.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*fourcc)
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam["width"]))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam["height"]))
    cap.set(cv2.CAP_PROP_FPS, int(cam["fps"]))
    # Desactivar zoom digital si la cámara lo permite
    cap.set(cv2.CAP_PROP_ZOOM, 0)

    print(f"\nCamara seleccionada: {cam['name']}")
    print(f"Dispositivo: {device}")
    print(
        "Resolucion efectiva:",
        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "x",
        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    )
    print("FPS reportados:", cap.get(cv2.CAP_PROP_FPS))
    print("Formato solicitado:", fourcc)
    print("Presiona Q para salir.\n")

    return cap, cam


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="config/single_camera.yaml"
    )

    args = parser.parse_args()

    config = yaml.safe_load(
        Path(args.config).read_text(encoding="utf-8")
    )

    cap, cam = open_camera(config)

    last = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()

            if not ok or frame is None:
                print("No se pudo obtener un fotograma.")
                break

            roi_cfg = config.get("roi", {})
            box = None
            work = frame

            if roi_cfg.get("enabled", False):
                box = roi_pixels(
                    frame,
                    (
                        roi_cfg["x"],
                        roi_cfg["y"],
                        roi_cfg["width"],
                        roi_cfg["height"],
                    )
                )

                x, y, w, h = box
                work = frame[y:y+h, x:x+w]

            edges, lines, candidates = detect(
                work,
                config["vision"]
            )

            if box:
                ox, oy, _, _ = box

                lines = [
                    [a+ox, b+oy, c+ox, d+oy]
                    for a, b, c, d in lines
                ]

                for candidate in candidates:
                    candidate.x += ox
                    candidate.y += oy
                    candidate.center = (
                        candidate.center[0] + ox,
                        candidate.center[1] + oy
                    )

            shown = annotate(frame, lines, candidates, box)

            now = time.perf_counter()
            dt = now - last
            last = now

            if dt > 0:
                current_fps = 1.0 / dt
                fps = (
                    0.9 * fps + 0.1 * current_fps
                    if fps else current_fps
                )

            cv2.putText(
                shown,
                f"Camara: {cam['name']} | FPS: {fps:.1f}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                config["display"]["window_name"],
                shown
            )

            if config["display"].get("show_edges", True):
                cv2.imshow("Bordes Canny", edges)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

