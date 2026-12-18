# Estado actual y relevo (`docs/ESTADO.md`)

> Nota de relevo para cualquier asistente que continúe el trabajo. Léela después de [AGENTS.md](../AGENTS.md).
> Última actualización: 2026-12-18.

## Resumen: ¿por dónde íbamos?

**Terminado**
- Prueba portátil de V5 y V5.1 con original opcional, autoguardado local y descarga de TXT.
- Documentación y CI.
- Selector de motor en la GUI. El motor de detección y la mezcla neuronal están en «Avanzado».
- Pruebas de seguridad: ganancia ≤ 0 dB, cero asignaciones, todos los perfiles.
- Arreglo del limitador True-Peak 8× (PR 4).
- Perfil unificado «Masticación, saliva y respiración», con preajuste de 100 %, −22 dB y mezcla neuronal al 75 %.
- Detector de chasquidos secos en pausas, limitador de chasquidos desde 1 kHz y des-crepitador.
- Arreglo del audio taponado al reanudar tras una pausa (PR 6).
- MisoffNetV4 entrenado. No mejora a V3, así que V3 se queda (apartado 3).
- Limpieza de datos de entrenamiento: quedan unos 16 GB.

**En curso** (en otras sesiones)
- Limpieza del sink de audio que queda huérfano si la app se cierra de golpe.
- Comprobación general de regresiones de sonido taponado.

**Pendiente**
1. Dejar actuar el alivio en los 2–5 ms de cada clic aunque haya voz o música, y después volver a entrenar V4 (apartado 3). Es lo que más pesa en la queja del cocinero.
2. Suavizar el habla húmeda o exagerada y las oclusivas, de cualquier consonante, sin tocar el habla normal.
3. Mover datos y compilación al SSD.
4. Limpiar `target/debug` (~3 GB).

## Prueba portátil para participantes · 18 de diciembre

Compartir el HTML generado `Misoff-Escucha.html` (24,6 MB). Abrirlo en el navegador funciona sin conexión. Incluye siete fragmentos de 15 s en V5, V5.1 y sin filtro. El recorrido empieza por V5 y guía por las dos versiones procesadas. Cada original se habilita tras terminar una versión filtrada de ese corte y sigue siendo opcional. Se puede parar con el botón o Esc, omitir, puntuar, marcar segundos y comentar. Las notas de las versiones filtradas miden alivio; la del original mide malestar.

El TXT incluye las 21 entradas, con reproducción iniciada, nota, marcas y comentario, incluidas las entradas sin responder. El botón permite descargarlo en cualquier momento. La participante debe devolver manualmente el TXT a quien le remitió el HTML. El borrador se recupera al abrir el archivo desde la misma ruta y navegador. En equipos compartidos se puede borrar después de guardar el TXT.

El generador local `python3 scripts/prepare_listening_test.py` requiere FFmpeg y el banco de la prueba técnica. Se puede indicar su ruta con `--source` y la del HTML con `--output`. Verifica PCM idéntico tras convertir a FLAC y pico sobremuestreado 8× (máximo de los 21 cortes: −2,70 dBFS). El HTML generado, el banco y las respuestas de participantes se guardan fuera de Git.

## 1. Qué hay en `main`

- **Perfil único «Masticación, saliva y respiración»** (`TriggerProfileId::EatingAsmr`, ID 6, por defecto en la GUI). Sustituye a «Boca y masticación» y a «Respiración y sorbos», que quedan ocultos como perfiles heredados (`TriggerProfileId::EVERY` los incluye para las pruebas; `current()` traduce presets antiguos).
  - Ajuste recomendado (`recommended_settings()` y `recommended_blend()`): intensidad 100 %, suelo de naturalidad −22 dB, mezcla neuronal 75 %. Al elegir el perfil en la GUI se aplica solo.
  - «Motor de detección» y «Mezcla neuronal» están en la sección plegada «Avanzado», con botón para restablecer el 75 %.
- **Mecanismos del perfil** (`crates/misoff-core/src/suppressor.rs` y `lib.rs`):
  - Contexto musical (`MusicContext`) que protege la música.
  - Memoria de escena de masticación y modelado de transitorios medios (450 Hz–2 kHz).
  - Presencia de habla lenta, con compuerta de conversación para no confundir voz con detonantes.
  - Detector de chasquidos secos en pausas (`dry_click`).
  - Limitador de chasquidos desde 1 kHz (`limit_clicks`), que incluye el des-crepitador para la escena de masticación.
- **Arreglo del audio taponado al reanudar tras una pausa larga** (PR 6, `estimator.rs`).
- **Modelo embebido**: MisoffNetV3 (`crates/misoff-core/models/misoff_default_v3.misoffnet`).

## 2. Valoraciones de escucha del usuario (clínico, no misofónico)

| Clip | Valoración |
|---|---|
| Música («High Forever») | 10/10, intacta |
| Zach Choi (masticación ASMR) | 7/10. «Se siente como bajarle el volumen más que aliviarlo» |
| Cocinero, 0:40–0:46 (clics de saliva dentro del habla) | 1/10 al principio. Con el limitador, ~25 % menos molesto, pero sigue provocando misofonía |
| Voz normal | Bien; **no romperla** |

Entre una mezcla neuronal del 50 % y otra del 75 % casi no oyó diferencia, así que se recomienda el 75 %.

Medir con métricas perceptivas además de dB. Objetivo futuro: suavizar articulaciones exageradas o húmedas de **cualquier** consonante (no solo la P), sin tocar el habla normal.

## 3. MisoffNetV4: resultado del primer intento

Script: [training/train_misoffnet_v4.py](../training/train_misoffnet_v4.py). Refina V3 con clics húmedos sintéticos (lengua, labios, crepitado de saliva) dentro de voz real, en pausas y sobre música con charles periódico como contraejemplo. Usa la misma arquitectura y el mismo formato `MISOFFN2`.

```bash
training/.venv/bin/python training/train_misoffnet_v4.py prepare   # datos (≈2 min)
training/.venv/bin/python training/train_misoffnet_v4.py pilot     # prueba corta
training/.venv/bin/python training/train_misoffnet_v4.py train     # reanuda desde run/v4.resume si existe
tail -f training/data/v4/train.log
jq -c '{epoch, cook_click_hf_db, speech_music_loss_db, bench_voice_loss_db, eligible}' training/data/v4/run/metrics.jsonl
```

- Rutas (fuera de Git):
  - `training/data/v4/`: fragmentos de datos `train-*` y `val-*`.
  - `training/data/v4/bin/`: copia congelada de `misoff` y `libmisoff_ffi.so`, en el commit que indica `engine_commit.txt`.
  - `training/data/v4/run/`: épocas, `metrics.jsonl`, `v3.json` y `v4.resume`.
- Límites: VRAM ≤ 10 GiB, `nice -n 15`, pausa automática a 80 °C o con poca RAM o VRAM (`guard()`), cero reproducción de audio. Las puertas de calidad se ejecutan en procesos de CPU aparte para que la GPU no espere.
- Selección: una época es elegible si pasa `misoff bench` y no empeora frente a V3:
  - voz del bench: más de 0,10 dB;
  - voz con música del cocinero: más de 0,30 dB;
  - música: más de 0,20 dB;
  - voz limpia de validación: más de 0,30 dB;
  - Zach: más de 0,5 dB de alivio perdido.

  Entre las elegibles gana la de mayor `merit` (alivio de clics del cocinero + clics de validación), pero solo si supera a V3 en más de 1 dB. El clip del cocinero se usa para seleccionar, nunca para entrenar.
- **Datos borrados tras el run**: la limpieza del 2026-12-16 borró `training/data/v3_long/train-*`. Son los datos generales que `train` usa como ancla para no olvidar lo que V3 ya hace bien. Antes de volver a entrenar hay que regenerarlos con `training/.venv/bin/python training/long_v3.py prepare` (384 fragmentos, mismas semillas) o reducir `SHARDS`. Lo que sigue en el disco: los datos de V4 en `training/data/v4/`, `v3/val-*`, `v3/test-*` y `references/`.
- **Resultado (24 épocas, ~10 min)**: ninguna época superó a V3, así que **V3 se queda**.
  - Clics del cocinero: de 11,5 a 12,0 dB, una mejora mínima.
  - Voz del bench: la pérdida subió de 0,14 a ~0,5 dB.
- **Diagnóstico clave**: el cuello de botella no es la red, es el DSP. Con V3, el alivio sobre los clics sintéticos de validación es:

  | Dónde está el clic | Alivio |
  |---|---|
  | En pausas | 12–13 dB |
  | Dentro del habla | 4–6 dB |
  | Sobre música | ~2 dB |

  Pasar la mezcla neuronal de 0 a 1 solo cambia ~0,5 dB. Las protecciones de habla y música del motor (compuerta de conversación, `speech_protect`, recorte `TALK_RELIEF_CUT`, `MusicContext`) limitan el alivio aunque la red detecte el clic.
- **Siguiente paso recomendado**: dentro del habla y de la música, dejar que la salida `transient_sting` de la red o un detector de clics muy cortos (< 5 ms, inclinación HF fuerte) atraviese la protección. Solo en el tramo del transitorio, de 2 a 5 ms, para no tocar las vocales. Después, re-entrenar V4 con esa ruta y medir con la misma tabla.

## 4. Clips de referencia (fuera de Git, `training/data/references/`, permisos 600)

- `cook_saliva_30s_48000_stereo.f32`: el cocinero, clics húmedos dentro del habla (clics en 6,39, 6,71, 8,43, 22,22 y 25,02 s).
- `speech_music_60s_48000_stereo.f32`: el cocinero hablando sobre música, sin comida.
- `zach_choi_--ZI0dSbbNU_16s_48000_stereo.f32`: masticación ASMR.
- `music_high_forever_48000_stereo.f32`: música (canción «High Forever»).
- `esc50_test_breathing_*` y `esc50_test_drinking_sipping_*`: partición reservada de ESC-50.

Son audio estéreo `f32le` a 48 kHz. Para evaluar:

```bash
training/.venv/bin/python training/evaluate_v3.py <modelo.misoffnet> --profile asmr --blend 0.75 --intensity 1 --floor-db -22 --reference training/data/references/<clip>.f32
training/.venv/bin/python training/evaluate_v3.py <modelo.misoffnet> --split test --profile asmr
```

## 5. Cómo integrar un modelo ganador

1. Comprobar que la nueva versión pasa `misoff bench --model <archivo>` y la tabla del apartado 3.
2. Copiarla a `crates/misoff-core/models/` y cambiar el `include_bytes!` de `crates/misoff-core/src/lib.rs`.
3. Actualizar la documentación (AGENTS.md, ARCHITECTURE.md, README.md y training/README.md).
4. Pasar la verificación estándar de AGENTS.md. Pedir escucha al usuario solo tras las métricas objetivas, con clips cortos.

## 6. Pendientes abiertos

- Alivio de clics dentro del habla y la música: ver el diagnóstico del apartado 3. Es la queja principal del usuario.
- Carácter de la masticación: el usuario la percibe como «menos volumen» y no como alivio. Explorar la transformación de textura en lugar de la atenuación.
- Mover datos y compilación al SSD cuando termine V4, y limpiar `target/debug` (~3 GB).
- El parche de guardia de reanudación de esta rama (`../misoff-resume-guard.patch`, `git stash`) quedó superado por el PR 6. Se puede descartar.
- Varias sesiones comparten el árbol: no cambies de rama en el directorio principal y usa worktrees aparte (`../misoff-*`).

## 7. Regla de Git

Ver el apartado 1 de AGENTS.md:
- commit siempre, con la identidad del usuario y sin ninguna mención de IA;
- push solo cuando el usuario lo diga;
- una vez subido, PR y fusión automática con el CI en verde.
