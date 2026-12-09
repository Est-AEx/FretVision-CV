# Paradigmas sin redes neuronales

1. Procesamiento de bajo nivel: escala de grises, HSV, filtros Gaussianos,
   umbralización y morfología.
2. Visión geométrica: Canny, Hough, calibración de cámara y homografías.
3. Seguimiento clásico (siguiente etapa): Lucas-Kanade, asociación por distancia/IoU
   y filtro de Kalman.
4. DSP para audio: energía, onset, autocorrelación o YIN.
5. Fusión por restricciones: compatibilidad entre posición visual, afinación,
   frecuencia y continuidad temporal.

No se cargan pesos ni modelos. Evitamos PyTorch, TensorFlow, Keras, ONNX Runtime
y cualquier inferencia neuronal. OpenCV, NumPy y algoritmos matemáticos clásicos
son el núcleo. La precisión se debe medir, no asumir.
