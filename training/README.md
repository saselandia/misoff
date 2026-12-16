# Entrenamiento Offline de `MisoffNetV2` (`training/`)

Esta carpeta contiene el código offline (fuera de los binarios de producción en Rust) para entrenar en GPU (por ejemplo RTX 4070 Ti SUPER) la micro-red causal **`MisoffNetV2`** descrita en [docs/MISOPHONIA_SCIENTIFIC_STUDY.md](../docs/MISOPHONIA_SCIENTIFIC_STUDY.md).

## Especificación del modelo exportado (`.misoffnet`)
- Cabecera mágica: `MISOFFN2` (`8 bytes`) + pesos `f32` little-endian.
- Topología causal (`0.00 ms` de latencia adicional, `~46k` parámetros, `~184 KB`):
  - Entrada: `44` características causales por hop de `2.67 ms` (`32` bandas ERB normalizadas + `6` derivadas macro + `6` descriptores psicoacústicos).
  - `Linear(44 -> 64) + LayerNorm + SiLU`
  - `CausalConv1D(64 -> 64, kernel=3) + SiLU`
  - `GroupedGRU(64, groups=2)` + *channel shuffle* + `GroupedGRU(64, groups=2)`
  - Salida: `34` valores (`32` probabilidades de detonante por banda ERB + `speech_shield` + `transient_sting`).

## Uso del modelo entrenado en Misoff
Una vez exportado `modelo.misoffnet`, se puede evaluar sin dependencias de Python ni PyTorch directamente desde la CLI o C-ABI:
```bash
./target/release/misoff process entrada.mp4 salida_aliviada.mp4 --model modelo.misoffnet --model-blend 0.6
```

## Datasets recomendados (0 exposición humana en entrenamiento)
- **Voz y música a preservar**: *Zeroth-Korean*, *DNS-Challenge Clean Speech*, *LibriSpeech*, *VocalSet* (canto), *VocalSound* (risas), *MUSDB18-HQ*.
- **Detonantes**: *FOAMS* (Hansen et al., 2024), *FSD50K* y *AudioSet* (`Chewing`, `Crunch`, `Lip smack`, `Slurp`, `Sniff`, `Throat clearing`, `Keyboard`, `Cutlery`).
- **Aumentación clave**: simulación de micrófono cercano (*close-mic*) + compresor rápido tipo YouTube/podcast para reproducir *mouth clicks* entre palabras.
