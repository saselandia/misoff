# Estado del trabajo en curso (2026-12-16)

## Taponado al empezar o reanudar audio. EN CURSO, rama WIP, no fusionar

- Ya en main (#6): tras >= 0,5 s de silencio digital (< -80 dBFS), el contexto neuronal
  (normalizador, convolución y GRU) vuelve a su estado de arranque. Así, reanudar suena igual que
  arrancar en frío.
- Problema que queda: el arranque en frío de la red también tapona. En `speech_music_60s`, con
  ASMR, intensidad 1.0, suelo -22 dB y mezcla 0,75, se pierden entre 11 y 19 dB de agudos
  (1,5–12 kHz) durante los primeros ~1,5 s. Con solo DSP son ~2 dB. La culpa es de la red, no del DSP.
- La GUI que usaba el usuario a las 09:14 se compiló a las 09:06 desde la rama local 6inkmj, que no
  tenía el arreglo de #6.
- Esta rama WIP prueba tres cosas:
  1. `NeuralFeatureNormalizer`: media móvil simple al arrancar (`alpha = max(0.0018, 1/(n+1))`),
     contando solo frames con señal.
  2. Deltas macro a 0 en el primer frame del contexto. Con esto, reanudar es bit a bit igual que
     arrancar en frío.
  3. Rampa de la mezcla neuronal durante `NEURAL_RAMP_HOPS = 375` hops (~1 s) de señal.
  Resultado: en el arranque de `speech_music` los agudos bajan 2–7 dB en vez de 13–19. En
  `zach_choi` el alivio total se mantiene, pero `misoff bench` FALLA en
  `pure_trigger_chewing_crunch` (7,6 dB frente a 10,1). Ese clip es corto, así que el arranque
  pesa. Sin la rampa falla aún más (5,7 dB): lo que reduce el alivio es el normalizador rápido,
  porque V3 se entrenó con el lento.
- Siguiente paso posible: quedarse solo con la rampa (quitar el punto 1) y comprobar el bench, o
  reentrenar o ajustar con el normalizador nuevo. Ojo: `dataset.rs` es la misma ruta que la
  extracción de entrenamiento, así que el V4 en curso usa el normalizador antiguo.
- Medición: convertir los clips `.f32` de `training/data/references` a wav con ffmpeg y ejecutar
  `misoff process --profile asmr --intensity 1.0 --floor 0.0794 --model
  crates/misoff-core/models/misoff_default_v3.misoffnet --model-blend 0.75`. Ojo:
  `--model-blend` no se aplica sin `--model`. Después, comparar la energía de 1,5–12 kHz por
  ventanas de 250 ms entre entrada y salida (salida desplazada 256 muestras).

## Sink virtual huérfano. PENDIENTE

- Al colgarse la GUI quedó cargado `module-null-sink sink_name=misoff_filter`. Se descargó a
  mano el 2026-12-16 y la salida por defecto (bluez) estaba bien.
- Pendiente: que la app descargue el sink y restaure la salida por defecto en cualquier salida
  (Drop, SIGTERM/SIGINT, pánico) y que al arrancar limpie los `misoff_filter` que queden.
  Código en `crates/misoff-audio/src/pipewire_sink.rs` y `linux_pulse.rs`.
