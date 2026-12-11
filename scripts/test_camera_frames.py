
import cv2
import sys
import time

index = int(sys.argv[1]) if len(sys.argv) > 1 else 0

cap = cv2.VideoCapture(index, cv2.CAP_V4L2)

if not cap.isOpened():
    raise RuntimeError(f"No se pudo abrir /dev/video{index}")

cap.set(cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)

print("Resolución:", cap.get(cv2.CAP_PROP_FRAME_WIDTH),
      "x", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

frames = []
start = time.time()

for i in range(30):
    ret, frame = cap.read()

    if not ret or frame is None:
        print("Error leyendo frame", i)
        continue

    frames.append(frame)

cap.release()

print("Frames recibidos:", len(frames))
print("Tiempo:", round(time.time() - start, 2), "segundos")

if frames:
    cv2.imwrite("/tmp/fretvision_test.jpg", frames[-1])
    print("Último frame guardado en /tmp/fretvision_test.jpg")
