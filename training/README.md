# Entrenamiento offline de MisoffNet (`training/`)

Esta carpeta contiene el pipeline offline y **100% silencioso** (fuera de los binarios de producción en Rust) para entrenar en GPU la micro-red causal **`MisoffNetV2`** descrita en [docs/MISOPHONIA_SCIENTIFIC_STUDY.md](../docs/MISOPHONIA_SCIENTIFIC_STUDY.md).

## MisoffNetV3 predeterminado

- Archivo embebido en el repositorio: `crates/misoff-core/models/misoff_default_v3.misoffnet`
- Tamaño exacto: `42 914` parámetros = **`171 664` bytes (`167.6 KB`)**, cabecera `MISOFFN2`.
- Activo por defecto en `MisoffEngine::new` (`DEFAULT_NEURAL_BLEND = 0.50`, `0 MB` VRAM en tiempo de ejecución, `~1.00%` de 1 núcleo CPU, `5.33 ms` latencia algorítmica).

Se integraron los pesos de `student_0_epoch_11` tras la destilación con un profesor de 256 canales y el ajuste con 24 576 mezclas y 2 048 secuencias adicionales de impactos, bajos musicales, voces agudas, sibilantes y crujidos. El modelo mantiene la arquitectura causal de V2. El entrenamiento ampliado está en [long_v3.py](long_v3.py) y el ajuste final en [finetune_v3.py](finetune_v3.py).

En las 384 secuencias reservadas, V3 obtuvo 1,08 dB de pérdida media de agudos en audio limpio, 6,96 dB de atenuación media en detonantes y 1,39 dB de mejora media de SI-SDR en mezclas. Para comparar con V2 se puede ejecutar `./target/release/misoff bench --model crates/misoff-core/models/misoff_default_v2.misoffnet --model-blend 0.50`.

## Entrenamiento histórico de V2

- **Hardware y límites de seguridad**: RTX 4070 Ti SUPER con tope duro de VRAM al `35%`, `4` hilos de CPU y prioridad `nice -n 15`. Duración total del entrenamiento: `22.7 s` (`40` épocas `AdamW` + `CosineAnnealingLR`). **Pico real de VRAM medido: `340.1 MB`**. Cero reproducción de audio.
- **Datos reales utilizados** (guardados en `training/data/`, ignorado en `.gitignore`):
  - **Detonantes (`493` clips reales)**: **FOAMS** (`133` clips clínicos de misofonía, Zenodo `8170225` y `8170180`) + **ESC-50** (`360` clips: `drinking_sipping`, `breathing`, `coughing`, `snoring`, `sneezing`, `keyboard_typing`, `mouse_click`, `footsteps`, `clock_tick`).
  - **Voz y entorno limpio (`400` clips reales)**: **Zeroth-Korean** (`120` clips de voz coreana real) + **LibriSpeech** (`120` clips de voz inglesa real) + **ESC-50** (`160` clips de risas y ambiente).
  - **Aumentación**: chasquidos húmedos sintéticos (`0.6–10 ms`), risas femeninas agudas (`330–650 Hz`), variación tonal y compresor rápido *close-mic* en el `38%` de las mezclas.
- **Extracción bit-exacta**: `1 600` secuencias de entrenamiento + `220` de validación disjunta (`3.0 s` / `1 125` hops) extraídas directamente por `./target/release/misoff extract-features` usando el mismo `ErbFilterbank`, `FeatureExtractor` y `NeuralFeatureNormalizer` que el motor de producción.
- **Evaluación en audio real no visto**:
  - Voz real coreana (*Zeroth-Korean*): `ΔRMS = -0.10 dB` (`HF -0.72 dB` frente a `-0.78 dB` en solo DSP).
  - Detonantes reales *FOAMS*: `9.72 dB` de alivio HF (`6.56 dB` RMS sin mutear, frente a `9.54 dB` en solo DSP).

## Reentrenar V2 como referencia

```bash
nice -n 15 training/.venv/bin/python -u training/train_misoffnet_v2.py \
  --data-dir training/data \
  --misoff-bin target/release/misoff \
  --out-model training/data/v2_experimental.misoffnet \
  --train-seqs 1600 --val-seqs 220 --epochs 40 --batch-size 32
```
Verificar con `./target/release/misoff bench --model training/data/v2_experimental.misoffnet --model-blend 0.50`.

## Primera candidata experimental de MisoffNetV3

[V3 candidata](../crates/misoff-core/models/misoff_v3_candidate.misoffnet) es una nueva generación de pesos destilados para la arquitectura causal de V2. Conserva el formato `MISOFFN2`, los 42 914 parámetros y la API de inferencia. El profesor convolucional usa contexto pasado y futuro durante el entrenamiento. Solo se exporta el alumno. La variante elegida añade una penalización cúbica a las falsas detecciones fuertes en bandas limpias con presencia vocal.

### Reproducción desde la raíz del repositorio

Se necesitan el entorno Python de entrenamiento, CUDA, FFmpeg, los cuatro Parquet locales de ESC-50, LibriSpeech y Zeroth-Korean en `training/data/raw` y los dos bancos FOAMS extraídos en `training/data/unpacked`. Los comandos procesan todo en silencio. La preparación emplea hasta 12 trabajadores con prioridad baja. Los pesos temporales y los bloques de datos se guardan en `training/data/v3`.

```bash
cargo build --release --workspace
nice -n 15 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 training/.venv/bin/python -u training/prepare_v3.py
nice -n 15 training/.venv/bin/python -u training/train_misoffnet_v3.py
nice -n 15 training/.venv/bin/python -u training/train_misoffnet_v3.py --reuse-teacher --protect --epochs 48
./target/release/misoff bench --model training/data/v3/misoff_v3_protect.misoffnet --model-blend 0.50
nice -n 15 training/.venv/bin/python training/evaluate_v3.py training/data/v3/misoff_v3_protect.misoffnet --split val
```

En la RTX 4070 Ti SUPER de 16 GiB se usó la ampliación autorizada `--vram-gib 10` en ambos entrenamientos. El límite del asignador toma el menor valor entre la petición, 10 GiB y la memoria libre inicial menos 4 GiB. La opción predeterminada es 5,5 GiB. El lote del profesor depende de ese límite. El entrenamiento comprueba periódicamente la temperatura, la RAM y la VRAM libres. Estos controles permiten pausar el trabajo ante presión de recursos, pero la ocupación de cómputo de la GPU puede alcanzar el 100 %.

### Evaluación offline

La partición agrupa por hablante en los corpus de voz, por fuente en ESC-50 y por archivo en FOAMS. Se generaron 6 144 secuencias de entrenamiento, 384 de validación y 384 de prueba de 3 segundos. Se seleccionó la variante con protección usando validación y el benchmark sintético. Para reproducir la comparación final se ejecuta `evaluate_v3.py` con `--split test` para cada archivo de pesos. El evaluador usa la biblioteca Rust de Linux, perfil `EatingMouth`, mezcla neuronal 0,50 y compensación de las 256 muestras de retardo.

| Media en prueba | V2 | V3 candidata |
|---|---:|---:|
| Atenuación de 1,2–12,5 kHz en 52 secuencias de detonantes | 6,77 dB | 7,01 dB |
| Pérdida de 1,2–12,5 kHz en 90 secuencias limpias | 1,24 dB | 1,12 dB |
| Mejora de SI-SDR respecto a la mezcla de entrada en 242 secuencias mixtas | 1,21 dB | 1,34 dB |

Son mezclas generadas con grabaciones y aumentación sintética. La reserva de prueba corresponde al entrenamiento V3. V2 usó otra partición y pudo conocer parte de esas fuentes. Las etiquetas de FOAMS se asignan por banco, por lo que también incluyen controles como el ruido rosa del piloto. Las métricas describen el procesamiento de señal. Quedan pendientes la validación perceptual según el [protocolo](../docs/TESTING_PROTOCOL.md) y las mediciones de consumo en dispositivos Android e iOS. En el escenario sintético de voz femenina la pérdida de agudos pasó de 0,88 a 1,05 dB.
