
import cv2

cameras = {
    "Webcam externa": 0,
    "Camara integrada HP": 2,
}

print("Cámaras disponibles:")
for name, index in cameras.items():
    print(f"{index}: {name}")

choice = input("\nSelecciona cámara (0 o 2): ").strip()

if choice not in ("0", "2"):
    raise SystemExit("Selección no válida")

index = int(choice)
cap = cv2.VideoCapture(index, cv2.CAP_V4L2)

if not cap.isOpened():
    raise RuntimeError(f"No se pudo abrir la cámara {index}")

print("Presiona Q para salir.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("No se pudo obtener imagen.")
        break

    cv2.imshow("FretVision-CV - Camara seleccionada", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
