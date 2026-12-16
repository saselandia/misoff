# Entrenamiento Offline de `MisoffNetV2` (`training/`)

Esta carpeta contiene el pipeline offline y **100% silencioso** (fuera de los binarios de producción en Rust) para entrenar en GPU la micro-red causal **`MisoffNetV2`** descrita en [docs/MISOPHONIA_SCIENTIFIC_STUDY.md](../docs/MISOPHONIA_SCIENTIFIC_STUDY.md).

## Modelo entrenado incluido por defecto
- Archivo embebido en el repositorio: `crates/misoff-core/models/misoff_default_v2.misoffnet`
- Tamaño exacto: `42 914` parámetros = **`171 664` bytes (`167.6 KB`)**, cabecera `MISOFFN2`.
- Activo por defecto en `MisoffEngine::new` (`DEFAULT_NEURAL_BLEND = 0.50`, `0 MB` VRAM en tiempo de ejecución, `~1.00%` de 1 núcleo CPU, `5.33 ms` latencia algorítmica).

## Cómo se entrenó el modelo actual
- **Hardware y límites de seguridad**: RTX 4070 Ti SUPER con tope duro de VRAM al `35%`, `4` hilos de CPU y prioridad `nice -n 15`. Duración total del entrenamiento: `22.7 s` (`40` épocas `AdamW` + `CosineAnnealingLR`). **Pico real de VRAM medido: `340.1 MB`**. Cero reproducción de audio.
- **Datos reales utilizados** (guardados en `training/data/`, ignorado en `.gitignore`):
  - **Detonantes (`493` clips reales)**: **FOAMS** (`133` clips clínicos de misofonía, Zenodo `8170225` y `8170180`) + **ESC-50** (`360` clips: `drinking_sipping`, `breathing`, `coughing`, `snoring`, `sneezing`, `keyboard_typing`, `mouse_click`, `footsteps`, `clock_tick`).
  - **Voz y entorno limpio (`400` clips reales)**: **Zeroth-Korean** (`120` clips de voz coreana real) + **LibriSpeech** (`120` clips de voz inglesa real) + **ESC-50** (`160` clips de risas y ambiente).
  - **Aumentación**: chasquidos húmedos sintéticos (`0.6–10 ms`), risas femeninas agudas (`330–650 Hz`), variación tonal y compresor rápido *close-mic* en el `38%` de las mezclas.
- **Extracción bit-exacta**: `1 600` secuencias de entrenamiento + `220` de validación disjunta (`3.0 s` / `1 125` hops) extraídas directamente por `./target/release/misoff extract-features` usando el mismo `ErbFilterbank`, `FeatureExtractor` y `NeuralFeatureNormalizer` que el motor de producción.
- **Evaluación en audio real no visto**:
  - Voz real coreana (*Zeroth-Korean*): `ΔRMS = -0.10 dB` (`HF -0.72 dB` frente a `-0.78 dB` en solo DSP).
  - Detonantes reales *FOAMS*: `9.72 dB` de alivio HF (`6.56 dB` RMS sin mutear, frente a `9.54 dB` en solo DSP).

## Re-entrenar en el futuro
```bash
nice -n 15 training/.venv/bin/python -u training/train_misoffnet_v2.py \
  --data-dir training/data \
  --misoff-bin target/release/misoff \
  --out-model crates/misoff-core/models/misoff_default_v2.misoffnet \
  --train-seqs 1600 --val-seqs 220 --epochs 40 --batch-size 32
```
Tras exportar el nuevo `.misoffnet`, recompilar (`cargo build --release --workspace`) para actualizar el binario embebido y verificar con `./target/release/misoff bench`.
