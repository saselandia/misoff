# Contexto Inicial del Proyecto Misoff (`AGENTS.md`)

> Archivo de contexto universal para cualquier asistente o modelo (ChatGPT/Codex, Claude/Claude Code, Antigravity/Gemini u otros) que trabaje en este repositorio. Lee este documento completo antes de modificar código o ejecutar comandos Git.

---

## 1. Regla obligatoria de Git y autoría humana (CRÍTICO)

1. **Todo lo que se cree en Git o se suba a cualquier remoto debe figurar únicamente a nombre del usuario**:
   - Todos los commits, tags, ramas, Pull Requests, issues, releases y pushes a cualquier remoto Git deben realizarse estrictamente bajo la identidad local del usuario (`git config user.name` y `git config user.email` configurados en el entorno).
   - **PROHIBIDO** añadir tráilers `Co-Authored-By:` de ninguna IA o proveedor (Claude, Anthropic, Gemini, Google, ChatGPT, OpenAI, Antigravity, Codex, Copilot o bots).
   - **PROHIBIDO** añadir firmas, badges o textos del estilo `"Generated with..."`, `"Written by..."` o menciones a herramientas de IA en mensajes de commit, descripciones de PR, comentarios públicos o documentación del repositorio.
   - **PROHIBIDO** sobrescribir `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL`, `GIT_COMMITTER_NAME`, `GIT_COMMITTER_EMAIL` o usar `--author` con nombres o correos de IA.
2. **Flujo de commit, push y fusión (decidido por el usuario, 2026-12-16)**:
   - **Commit**: hazlo siempre tú, sin preguntar. Antes de cada commit comprueba `git config user.name` y `git config user.email` (deben ser los del usuario).
   - **Push**: solo cuando el usuario lo diga (p. ej. «haz push»). No hagas `git push` por iniciativa propia.
   - **Fusión**: una vez subido, abre el Pull Request y fusiónalo en `main` automáticamente, sin preguntar, cuando el CI esté en verde y no haya conflictos. De momento se trabaja en una sola rama; si el usuario quiere varias, lo dirá.

---

## 2. Qué es Misoff y principios no negociables

**Misoff** es una aplicación multiplataforma de alivio selectivo en tiempo real para personas con **misofonía**.

Consulta también los documentos base del proyecto:
- [GOALS.md](GOALS.md) — Metas completas del proyecto.
- [docs/ESTADO.md](docs/ESTADO.md) — Estado actual, valoraciones de escucha, MisoffNetV4 y relevo para otro asistente.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Arquitectura DSP, seguridad auditiva, FFI y capas de sistema.
- [docs/MISOPHONIA_SCIENTIFIC_STUDY.md](docs/MISOPHONIA_SCIENTIFIC_STUDY.md) — Estudio científico, psicoacústico (Hz/ms/dB), clínico y hoja de ruta de ingeniería DSP/IA.
- [docs/TESTING_PROTOCOL.md](docs/TESTING_PROTOCOL.md) — Protocolo ético de pruebas mínimas en humanos.

Principios obligatorios en cualquier cambio futuro:
1. **Alivio selectivo sin mutear nunca**: los sonidos detonantes (chasquidos húmedos, masticación, crujidos, sorbos, clics) deben suavizarse hasta no provocar malestar, manteniendo siempre un piso mínimo de naturalidad (`naturalness_floor`) sin cortes ni silencios artificiales.
2. **Preservación perfecta del resto de sonidos**: voces masculinas y femeninas (incluyendo rangos agudos de habla, canto y risa de **70–800 Hz**, pensando p. ej. en vídeos de integrantes de TWICE), consonantes adyacentes, música y entorno deben seguir escuchándose nítidos.
3. **Latencia mínima y eficiencia todo el día**: objetivo `<= 5.33 ms` de latencia algorítmica (WOLA asimétrica `FFT = 512`, síntesis `256`, `Hop = 128` a `48 kHz` con `32` bandas ERB y `93.75 Hz`/bin), **cero asignaciones de memoria (`zero-alloc`)** en el hilo de audio en tiempo real y consumo mínimo de CPU/batería (`< 1%` de 1 núcleo).
4. **Seguridad auditiva estricta**: nunca introducir ganancia positiva accidental (`<= 0 dB` en la ruta de alivio), filtro subsónico DC (`20 Hz`), sanitización `NaN`/`Inf` -> `0.0`, limitador **True-Peak 8×** (estilo ITU-R BS.1770-4, sin latencia extra, `-1.0 dBFS` por defecto), **guardia anti-shock TTTS**, dosis semanal **WHO-ITU H.870** y guardia anti-acople cuando se use micrófono hacia auriculares.
5. **Múltiples perfiles sin exclusivizar el efecto**: `EatingAsmr` («Masticación, saliva y respiración», por defecto en la GUI y sucesor de `EatingMouth` y `BreathingSniff`), `VoiceCloseMic`, `ClicksTapping`, `SubBassImpact` y `Balanced`, más presets JSON personales y micro-velo cálido opcional en pausas.
6. **Pruebas mínimas y éticas en humanos**: validar `>95%` automáticamente con `misoff bench` e informes objetivos offline antes de pedir escucha a cualquier voluntario; empezar siempre por el archivo ya procesado, en clips cortos (15–30 s) y con parada inmediata.

---

## 3. Plataformas objetivo y evolución del motor

- **Plataformas principales**: Windows, Linux y Android.
- **Plataforma secundaria**: iPhone / iOS.
- **Visión futura**: modo transparencia en tiempo real en auriculares estilo AirPods (captar el mundo exterior por micrófono y devolverlo al instante de forma segura y aliviada por los altavoces del auricular).
- **Motor híbrido activo (`DSP + MisoffNetV3`)**:
  - **Modelo neuronal causal ya entrenado y embebido por defecto**: `crates/misoff-core/models/misoff_default_v3.misoffnet` (`42 914` parámetros = **`171 664` bytes / `167.6 KB`**, cabecera `MISOFFN2`, embebido vía `include_bytes!` en `crates/misoff-core/src/lib.rs`, activo por defecto en `MisoffEngine::new` con `DEFAULT_NEURAL_BLEND = 0.50`; existe `MisoffEngine::new_dsp_only` para modo DSP puro).
  - **Arquitectura de `MisoffNetV2`**: entrada causal de `44` características (idénticas bit a bit entre entrenamiento e inferencia mediante `NeuralFeatureNormalizer` en `crates/misoff-core/src/dataset.rs`) $\rightarrow$ `Linear(44→64) + LayerNorm + SiLU` $\rightarrow$ `CausalConv1D(64→64, k=3)` $\rightarrow$ `2×GroupedGRU(64, groups=2)` con *channel shuffle* $\rightarrow$ `34` salidas (`32` triggers ERB + `speech_shield` + `transient_sting`). Inferencia en Rust puro `#![forbid(unsafe_code)]`, `0` asignaciones heap, **`0 MB` VRAM**, **`0.00 ms` latencia extra**, **`~1.00%` de 1 núcleo CPU** (`RTF = 0.0100`).
  - **Pesos V3**: `student_0_epoch_11`, destilados y ajustados con [long_v3.py](training/long_v3.py) y [finetune_v3.py](training/finetune_v3.py). Conservan la arquitectura causal V2 y el formato `MISOFFN2`. Ver [resultados y referencia V2](training/README.md).
  - **Entrenamiento histórico de V2 (`training/train_misoffnet_v2.py`)**:
    - **100% silencioso (cero reproducción de audio)**, ejecutado en GPU local (**RTX 4070 Ti SUPER**) en `22.7 s` (`40` épocas `AdamW` + `CosineAnnealingLR`, tope duro de VRAM al `35%`, **pico real medido: `340.1 MB` VRAM**, `nice -n 15`, `4` hilos CPU).
    - **Bancos de audio reales descargados en `training/data/` (ignorado en Git)**:
      - Detonantes (`493` clips reales): **FOAMS** oficial (`133` clips clínicos de misofonía, Zenodo `8170225` y `8170180`) + **ESC-50** (`360` clips: `drinking_sipping`, `breathing`, `coughing`, `snoring`, `sneezing`, `keyboard_typing`, `mouse_click`, `footsteps`, `clock_tick` vía `ashraq/esc50`).
      - Voz y entorno limpio (`400` clips reales): **Zeroth-Korean** (`120` clips de voz coreana real, `kresnik/zeroth_korean`) + **LibriSpeech** (`120` clips de voz inglesa real, `openslr/librispeech_asr`) + **ESC-50** (`160` clips de risas, lluvia, viento, ambiente).
      - Aumentación física: chasquidos húmedos de saliva (`0.6–10 ms`), risas femeninas agudas (`330–650 Hz`), desplazamiento tonal agudo y simulación de compresor rápido *close-mic* (YouTube/podcast) en el `38%` de mezclas.
    - **Extracción bit-exacta en Rust**: `1 600` secuencias de entrenamiento + `220` de validación disjunta (`3.0 s` = `1 125` hops c/u; `22%` solo limpio, `16%` solo detonante, `62%` voz+detonante simultáneos) procesadas por `./target/release/misoff extract-features` (`crates/misoff-core/src/dataset.rs`), calculando etiquetas reales por banda desde los stems aislados (`clean` vs `trigger`).
    - **Pérdida asimétrica sin muteo**: penaliza `4×` fugas de detonantes en `1.2–12.5 kHz`, `5×` falsos positivos sobre voz/risa limpia y suaviza transiciones entre frames para evitar *pumping*.
    - **Resultados medidos en audio real no visto**: voz real coreana preservada (`ΔRMS = -0.10 dB`, agudos `-0.72 dB` frente a `-0.78 dB` en solo DSP) y alivio en detonantes reales FOAMS de **`9.72 dB` HF** (`6.56 dB` RMS sin mutear, frente a `9.54 dB` en solo DSP); `8/8` escenarios aprobados en `misoff bench`.
  - **Regla para re-entrenamientos futuros**: mantener siempre entorno aislado en `training/.venv/` y datos en `training/data/` (ya ignorados en `.gitignore`), limitar VRAM (`<= 35%`, nunca `> 12 GB`), baja prioridad (`nice -n 15`) y **cero reproducción de audio**.

---

## 4. Mapa del workspace y reglas técnicas clave

```
misoff/
├── Cargo.toml                        # Workspace Rust (resolver = "2")
├── GOALS.md                          # Metas del producto (incluye estética única)
├── TODO.md                           # Hoja de ruta y tareas pendientes activas
├── AGENTS.md                         # Este contexto universal multi-IA
├── CLAUDE.md                         # Puntero para Claude / Claude Code
├── docs/
│   ├── ARCHITECTURE.md               # Diseño técnico del DSP y FFI
│   ├── MISOPHONIA_SCIENTIFIC_STUDY.md # Estudio científico, hercios y hoja de ruta DSP/IA
│   └── TESTING_PROTOCOL.md           # Protocolo ético de validación
├── training/
│   ├── README.md                     # Guía de entrenamiento offline en GPU
│   └── train_misoffnet_v2.py         # Pipeline silencioso PyTorch + exportador MISOFFN2
├── scripts/
│   └── prepare_safe_clip.sh          # Recorte seguro + informe JSON vía CLI
└── crates/
    ├── misoff-core/                  # Motor DSP + models/misoff_default_v3.misoffnet (168 KB)
    ├── misoff-ffi/                   # C-ABI portable (include/misoff.h -> .so/.a)
    ├── misoff-audio/                 # PipeWire/Pulse (Linux), cpal (Windows/macOS), presets JSON, WAV+ffmpeg
    ├── misoff-cli/                   # Binario `misoff` (`bench`, `devices`, `live`, `process`, `extract-features`)
    └── misoff-gui/                   # App gráfica ligera en español (`eframe`/`egui`)
```

Invariantes técnicas que **no deben romperse**:
- `misoff-core` mantiene `#![forbid(unsafe_code)]` y cero asignaciones heap dentro de `MisoffEngine::process_interleaved`.
- En FFT compleja, aplicar exactamente la misma ganancia real a `bin[k]` y `bin[N - k]` (simetría conjugada) para mantener la señal reconstruida real.
- Mantener enlace estéreo (`stereo-linked`) al calcular curvas de atenuación para no desplazar la imagen espacial.
- La detección de voicing + peine armónico debe cubrir **70–800 Hz** para proteger voces femeninas agudas, canto y risas.
- En Linux (`crates/misoff-audio/src/linux_pulse.rs` y `pipewire_sink.rs`): `PulseSimpleStream` solo debe liberarse en el mismo hilo de audio que lo abrió; al detener `LiveSession`, restaurar siempre el sink por defecto original y descargar `misoff_filter` sin dejar módulos huérfanos. Nunca seleccionar `misoff_filter` como dispositivo de salida.

---

## 5. Relevo entre asistentes

- Cuando el usuario pregunte «¿por dónde íbamos?» (o algo parecido), lee [docs/ESTADO.md](docs/ESTADO.md) y responde con sus tres listas: **Terminado**, **En curso** y **Pendiente**.
- Actualiza `docs/ESTADO.md` (resumen y apartados afectados) al terminar cada trabajo, y haz commit en ese momento, para que otro asistente pueda continuar si este se queda sin uso.

---

## 6. Verificación estándar tras cualquier cambio

```bash
cargo test --workspace
cargo build --release --workspace
./target/release/misoff bench
./target/release/misoff devices
```
