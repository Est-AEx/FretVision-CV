# Segunda etapa: objetivos verificables

1. Identifica índices y roles de las dos cámaras con `fretvision devices`.
2. Guarda capturas sincronizadas de guitarra quieta y tocada.
3. Ajusta HSV con iluminación real; mide falsos positivos y falsos negativos.
4. Verifica manualmente qué líneas de la vista del clavijero son cuerdas.
5. Solo calibra estéreo si ambas cámaras ven el mismo tablero y pueden emparejarse
   las esquinas. Si no hay solapamiento, no uses `stereo_calibrate`.
6. Mide p50 y p95 por etapa; los timestamps de software no son sincronización hardware.

Hito siguiente: dataset etiquetado de al menos 100 pares de imágenes, geometría de
cuerdas revisada, detección de candidatos evaluada y latencia medida en el equipo final.
