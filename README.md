# Misoff

Aplicación multiplataforma ultra-ligera y de latencia mínima para aliviar selectivamente los sonidos que provocan misofonía **sin mutear** y preservando con claridad voces, risas, música y entorno.

> Consulta [GOALS.md](GOALS.md) para las metas del proyecto, [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) para la arquitectura DSP/FFI, [docs/MISOPHONIA_SCIENTIFIC_STUDY.md](docs/MISOPHONIA_SCIENTIFIC_STUDY.md) para el estudio científico y acústico (Hz/ms/dB) completo, y [docs/TESTING_PROTOCOL.md](docs/TESTING_PROTOCOL.md) para el protocolo ético de pruebas mínimas.

## Características principales (MVP)
- **Latencia algorítmica mínima**: WOLA asimétrica (análisis `FFT = 512`, síntesis `256`, `Hop = 128` a `48 kHz`, `93.75 Hz`/bin) con `2.67 ms` de salto y `5.33 ms` de latencia algorítmica total, sin asignaciones de memoria en el hilo de audio.
- **Motor híbrido `DSP + MisoffNetV3`**: estimador psicoacústico combinado con una red neuronal causal (`42 914` parámetros, `~168 KB`, arquitectura y formato `MISOFFN2` de V2 con pesos V3 destilados) embebida por defecto (`DEFAULT_NEURAL_BLEND = 0.50`), en Rust puro sin `unsafe`, `0 MB` de VRAM y `0 ms` de latencia extra. V2 se conserva como respaldo y `MisoffEngine::new_dsp_only` desactiva la red.
- **Alivio selectivo sin mutear**: 32 bandas ERB con suavizado de micro-transitorios de alta frecuencia y piso de naturalidad configurable (`naturalness_floor`).
- **Protección vocal ampliada (`70–800 Hz`)**: voicing por autocorrelación + peine armónico que protege voces graves, voces femeninas agudas, canto y risas.
- **Seguridad auditiva integrada**: sin ganancia positiva en la ruta de alivio (`<= 0 dB`), filtro DC (`20 Hz`), sanitizador `NaN/Inf`, limitador **True-Peak 8×** (estilo ITU-R BS.1770-4, sin latencia extra, `-1.0 dBFS` por defecto), guardia anti-shock (TTTS), estimación de dosis semanal WHO-ITU H.870 y guardia anti-acople para modo micrófono.
- **Perfiles por tipo de detonante** (valor de `--profile` entre paréntesis):
  - `EatingAsmr` (`asmr`), «Masticación, saliva y respiración», perfil por defecto de la GUI: masticación, chasquidos de saliva, sorbos y respiración, también en ASMR o mukbang. Atenúa el cuerpo de medios y los ataques de cada bocado, y también la respiración audible y los sorbos. Se retira sola ante voz, risas o música para no tener que cambiar de modo. Al elegirlo, la GUI aplica su ajuste recomendado (intensidad 100 %, naturalidad −22 dB, microvelo apagado y mezcla neuronal del 75 %, elegida tras compararla con el 50 % en escucha y en métricas) sin tocar el techo de seguridad.
  - `EatingMouth` (`eating`): perfil anterior de boca y masticación. Ya no aparece en la GUI, pero se conserva para la CLI, los presets guardados y el ID 0 de la ABI de C; los presets que lo usan se abren con `EatingAsmr`.
  - `VoiceCloseMic` (`voice-close-mic`): medios *close-mic* (YouTube, podcasts, streams, mukbangs): chasquidos de saliva previos al habla, tragos y sibilancia áspera.
  - `BreathingSniff` (`breathing`): perfil anterior de respiración y sorbos. Ya no aparece en la GUI porque `EatingAsmr` los suaviza igual o mejor; se conserva para la CLI, los presets guardados y el ID 1 de la ABI de C, y los presets que lo usan se abren con `EatingAsmr`.
  - `ClicksTapping` (`clicks`): ratón, teclado mecánico, bolígrafos, golpecitos.
  - `SubBassImpact` (`sub-bass`): impactos graves estructurales (pasos, golpes sordos `25–145 Hz`).
  - `Balanced` (`balanced`): protección universal equilibrada.
- **Presets JSON personales** (`~/.config/misoff/presets.json` en Linux, `%APPDATA%\misoff\presets.json` en Windows) y **micro-velo cálido** opcional en pausas (`--velvet`, máx. `-42 dBFS`).
- **Multiplataforma**: núcleo Rust portable (`misoff-core`) + C-ABI (`misoff-ffi` para Android/iOS/Windows), audio en vivo en Linux (PipeWire/Pulse con sink virtual automático) y Windows (`cpal`/WASAPI), además de procesador seguro de vídeos/WAV.

## Compilación

Requisitos en Linux: `rustc`/`cargo`, `pkg-config`, librerías de desarrollo de PulseAudio y ALSA (en Debian/Ubuntu: `sudo apt-get install pkg-config libpulse-dev libasound2-dev`) y `ffmpeg` (opcional para procesar MP4/MKV/WEBM).

```bash
cargo build --release --workspace
```

Los binarios quedan en:
- `target/release/misoff` (CLI)
- `target/release/misoff-gui` (Interfaz gráfica ligera)
- `target/release/libmisoff_ffi.so` / `libmisoff_ffi.a` (Librería C-ABI)

## Uso rápido

### 1. Validación sintética automática (sin exposición humana)
```bash
./target/release/misoff bench
```
Ejecuta 8 escenarios (voz femenina y masculina, risa aguda, masticación, mezcla voz+detonante, pasos graves, música y shock/True-Peak/acople) y devuelve código de salida distinto de cero si alguno falla. Lo mismo se ejecuta en cada push y PR mediante [GitHub Actions](.github/workflows/ci.yml).

### 2. Filtrar vídeos/navegador (YouTube, Twitch, reproductor) en vivo en Linux
```bash
./target/release/misoff live --mode system --profile eating --intensity 0.75
```
Misoff crea automáticamente el dispositivo virtual `Misoff_Audio_Aliviado` en PipeWire, lo establece como salida por defecto mientras está activo y restaura tu salida original automáticamente al salir (`Ctrl+C` o cerrando la GUI).

### 3. Modo transparencia (Micrófono → Auriculares, con anti-acople)
```bash
./target/release/misoff live --mode mic --profile eating --intensity 0.80
```

### 4. Procesar un vídeo o audio offline de forma segura
```bash
./target/release/misoff process video.mp4 video_aliviado.mp4 --profile eating --intensity 0.8 --start 0 --duration 20 --report informe.json
```

### 5. Interfaz gráfica ligera
```bash
./target/release/misoff-gui
```
