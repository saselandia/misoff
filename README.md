# Misoff

Aplicación multiplataforma ultra-ligera y de latencia mínima para aliviar selectivamente los sonidos que provocan misofonía **sin mutear** y preservando con claridad voces, risas, música y entorno.

> Consulta [GOALS.md](GOALS.md) para las metas del proyecto, [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) para la arquitectura DSP/FFI, [docs/MISOPHONIA_SCIENTIFIC_STUDY.md](docs/MISOPHONIA_SCIENTIFIC_STUDY.md) para el estudio científico y acústico (Hz/ms/dB) completo, y [docs/TESTING_PROTOCOL.md](docs/TESTING_PROTOCOL.md) para el protocolo ético de pruebas mínimas.

## Características principales (MVP)
- **Latencia algorítmica mínima**: `2.67 ms` de salto (`5.33 ms` de ventana STFT a `48 kHz`), sin asignaciones de memoria en el hilo de audio.
- **Alivio selectivo sin mutear**: 24 bandas ERB con suavizado de micro-transitorios de alta frecuencia y piso de naturalidad configurable.
- **Protección vocal ampliada (`75–500 Hz`)**: protege tanto voces graves como voces femeninas agudas, canto y risas.
- **Seguridad auditiva integrada**: filtro DC (`20 Hz`), sanitizador `NaN/Inf`, limitador de techo configurable (`-1.0 dBFS` por defecto) y guardia anti-acople para modo micrófono.
- **Perfiles por tipo de detonante**: `eating` (boca y masticación), `breathing` (respiración y sorbos), `clicks` (clics y tecleo) y `balanced` (universal).
- **Multiplataforma**: núcleo Rust portable (`misoff-core`) + C-ABI (`misoff-ffi` para Android/iOS/Windows), audio en vivo en Linux (PipeWire/Pulse con sink virtual automático) y Windows (`cpal`/WASAPI), además de procesador seguro de vídeos/WAV.

## Compilación

Requisitos en Linux: `rustc`/`cargo`, `pkg-config`, librerías de desarrollo `libpulse` / `alsa` y `ffmpeg` (opcional para procesar MP4/MKV/WEBM).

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
