# Arquitectura de una cámara frontal

Pipeline: adquisición -> ROI/preprocesamiento -> bordes/segmentos -> candidatos de mano
-> seguimiento temporal -> geometría cuerda/traste -> inferencia de contacto.
El audio puede analizarse por separado y fusionarse después con hipótesis visuales.

Hough detecta segmentos, no sabe cuáles son cuerdas. HSV propone regiones de color,
no reconoce dedos. Perspectiva, oclusión, reflejos e iluminación afectan resultados.
