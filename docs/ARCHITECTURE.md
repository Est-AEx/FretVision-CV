
# Architecture

```text
Front camera -> bounded queue -> fretboard/contact vision ---+
                                                              +-> fusion -> tablature
Headstock camera -> bounded queue -> string geometry --------+
Microphone -> onset + pitch estimate -------------------------+
```

La cámara frontal es la vista primaria del diapasón. La cámara del clavijero aporta geometría y orden de cuerdas. No se presupone que pueda estimar pitch por vibración.

Los timestamps se toman con `perf_counter_ns()` después de `read()`: son timestamps de software, no timestamps de exposición. Las colas independientes mantienen frames recientes pero no sincronizan hardware.

Calibra intrínsecamente cada cámara. La calibración estéreo requiere un patrón 3D común visible desde ambas cámaras. Si no hay solapamiento, se necesita un método separado de registro al sistema de coordenadas del instrumento.
