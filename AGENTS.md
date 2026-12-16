# Contexto Inicial del Proyecto Misoff (`AGENTS.md`)

> Archivo de contexto universal para cualquier asistente o modelo (ChatGPT/Codex, Claude/Claude Code, Antigravity/Gemini u otros) que trabaje en este repositorio. Lee este documento completo antes de modificar código o ejecutar comandos Git.

---

## 1. Regla obligatoria de Git y autoría humana (CRÍTICO)

1. **Todo lo que se cree en Git o se suba a cualquier remoto debe figurar únicamente a nombre del usuario**:
   - Todos los commits, tags, ramas, Pull Requests, issues, releases y pushes a cualquier remoto Git deben realizarse estrictamente bajo la identidad local del usuario (`git config user.name` y `git config user.email` configurados en el entorno).
   - **PROHIBIDO** añadir tráilers `Co-Authored-By:` de ninguna IA o proveedor (Claude, Anthropic, Gemini, Google, ChatGPT, OpenAI, Antigravity, Codex, Copilot o bots).
   - **PROHIBIDO** añadir firmas, badges o textos del estilo `"Generated with..."`, `"Written by..."` o menciones a herramientas de IA en mensajes de commit, descripciones de PR, comentarios públicos o documentación del repositorio.
   - **PROHIBIDO** sobrescribir `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL`, `GIT_COMMITTER_NAME`, `GIT_COMMITTER_EMAIL` o usar `--author` con nombres o correos de IA.
2. **No ejecutar `git push` sin confirmación explícita del usuario**, y antes de cualquier commit comprobar `git config user.name` y `git config user.email`.

---

## 2. Qué es Misoff y principios no negociables

**Misoff** es una aplicación multiplataforma de alivio selectivo en tiempo real para personas con **misofonía**.

Consulta también los documentos base del proyecto:
- [GOALS.md](GOALS.md) — Metas completas del proyecto.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Arquitectura DSP, seguridad auditiva, FFI y capas de sistema.
- [docs/MISOPHONIA_SCIENTIFIC_STUDY.md](docs/MISOPHONIA_SCIENTIFIC_STUDY.md) — Estudio científico, psicoacústico (Hz/ms/dB), clínico y hoja de ruta de ingeniería DSP/IA.
- [docs/TESTING_PROTOCOL.md](docs/TESTING_PROTOCOL.md) — Protocolo ético de pruebas mínimas en humanos.

Principios obligatorios en cualquier cambio futuro:
1. **Alivio selectivo sin mutear nunca**: los sonidos detonantes (chasquidos húmedos, masticación, crujidos, sorbos, clics) deben suavizarse hasta no provocar malestar, manteniendo siempre un piso mínimo de naturalidad (`naturalness_floor`) sin cortes ni silencios artificiales.
2. **Preservación perfecta del resto de sonidos**: voces masculinas y femeninas (incluyendo rangos agudos de habla, canto y risa de **70–800 Hz**, pensando p. ej. en vídeos de integrantes de TWICE), consonantes adyacentes, música y entorno deben seguir escuchándose nítidos.
3. **Latencia mínima y eficiencia todo el día**: objetivo `<= 5.33 ms` de latencia algorítmica (WOLA asimétrica `FFT = 512`, síntesis `256`, `Hop = 128` a `48 kHz` con `32` bandas ERB y `93.75 Hz`/bin), **cero asignaciones de memoria (`zero-alloc`)** en el hilo de audio en tiempo real y consumo mínimo de CPU/batería (`< 1%` de 1 núcleo).
4. **Seguridad auditiva estricta**: nunca introducir ganancia positiva accidental (`<= 0 dB` en la ruta de alivio), filtro subsónico DC (`20 Hz`), sanitización `NaN`/`Inf` -> `0.0`, limitador **True-Peak 4×** (ITU-R BS.1770-4, `-1.0 dBFS` por defecto), **guardia anti-shock TTTS**, dosis semanal **WHO-ITU H.870** y guardia anti-acople cuando se use micrófono hacia auriculares.
5. **Múltiples perfiles sin exclusivizar el efecto**: `EatingMouth`, `VoiceCloseMic`, `BreathingSniff`, `ClicksTapping`, `SubBassImpact` y `Balanced`, más presets JSON personales y micro-velo cálido opcional en pausas.
6. **Pruebas mínimas y éticas en humanos**: validar `>95%` automáticamente con `misoff bench` e informes objetivos offline antes de pedir escucha a cualquier voluntario; empezar siempre por el archivo ya procesado, en clips cortos (15–30 s) y con parada inmediata.

---

## 3. Plataformas objetivo y evolución del motor

- **Plataformas principales**: Windows, Linux y Android.
- **Plataforma secundaria**: iPhone / iOS.
- **Visión futura**: modo transparencia en tiempo real en auriculares estilo AirPods (captar el mundo exterior por micrófono y devolverlo al instante de forma segura y aliviada por los altavoces del auricular).
- **Motor híbrido evolutivo**:
  - Fase actual: DSP psicoacústico causal en Rust puro (`PsychoacousticEstimator` + `SelectiveSuppressor` + `HearingSafetyChain`).
  - Siguiente fase: entrenamiento offline en GPU (`training/train_misoffnet_v2.py`) de la micro-red causal (`MisoffNetV2` / `HybridNeuralEstimator`, cabecera `MISOFFN2`) que refine la discriminación entre detonantes y habla/risa sin añadir latencia ni asignaciones en inferencia.

---

## 4. Mapa del workspace y reglas técnicas clave

```
misoff/
├── Cargo.toml                        # Workspace Rust (resolver = "2")
├── GOALS.md                          # Metas del producto
├── AGENTS.md                         # Este contexto universal multi-IA
├── CLAUDE.md                         # Puntero para Claude / Claude Code
├── docs/
│   ├── ARCHITECTURE.md               # Diseño técnico del DSP y FFI
│   ├── MISOPHONIA_SCIENTIFIC_STUDY.md # Estudio científico, hercios y hoja de ruta DSP/IA
│   └── TESTING_PROTOCOL.md           # Protocolo ético de validación
├── scripts/
│   └── prepare_safe_clip.sh          # Recorte seguro + informe JSON vía CLI
└── crates/
    ├── misoff-core/                  # Motor DSP (#![forbid(unsafe_code)], zero-alloc en RT)
    ├── misoff-ffi/                   # C-ABI portable (include/misoff.h -> .so/.a)
    ├── misoff-audio/                 # PipeWire/Pulse (Linux), cpal (Windows/macOS), WAV + ffmpeg
    ├── misoff-cli/                   # Binario `misoff` (`bench`, `devices`, `live`, `process`)
    └── misoff-gui/                   # App gráfica ligera en español (`eframe`/`egui`)
```

Invariantes técnicas que **no deben romperse**:
- `misoff-core` mantiene `#![forbid(unsafe_code)]` y cero asignaciones heap dentro de `MisoffEngine::process_interleaved`.
- En FFT compleja, aplicar exactamente la misma ganancia real a `bin[k]` y `bin[N - k]` (simetría conjugada) para mantener la señal reconstruida real.
- Mantener enlace estéreo (`stereo-linked`) al calcular curvas de atenuación para no desplazar la imagen espacial.
- La detección de voicing + peine armónico debe cubrir **70–800 Hz** para proteger voces femeninas agudas, canto y risas.
- En Linux (`crates/misoff-audio/src/linux_pulse.rs` y `pipewire_sink.rs`): `PulseSimpleStream` solo debe liberarse en el mismo hilo de audio que lo abrió; al detener `LiveSession`, restaurar siempre el sink por defecto original y descargar `misoff_filter` sin dejar módulos huérfanos. Nunca seleccionar `misoff_filter` como dispositivo de salida.

---

## 5. Verificación estándar tras cualquier cambio

```bash
cargo test --workspace
cargo build --release --workspace
./target/release/misoff bench
./target/release/misoff devices
```
