# Arquitectura de Misoff (`docs/ARCHITECTURE.md`)

Misoff separa estrictamente el **procesamiento de audio determinista y portable** de las capas de sistema operativo e interfaz de usuario.

```
                   +-----------------------------------+
                   |        misoff-gui / misoff-cli    |
                   |  (eframe/egui + clap, lock-free)  |
                   +-----------------+-----------------+
                                     |
                   +-----------------v-----------------+
                   |           misoff-audio            |
                   | PipeWire/Pulse | cpal | ffmpeg/WAV|
                   +-----------------+-----------------+
                                     |
        +----------------------------+----------------------------+
        |                                                         |
+-------v--------+                                       +--------v-------+
|  misoff-core   | <--- Rust pure (#![forbid(unsafe)])   |   misoff-ffi   |
|  DSP + Safety  |                                       |  C-ABI (.so/.a)|
+----------------+                                       +----------------+
                                                          Android / iOS /
                                                          Windows / DSP
```

## 1. `misoff-core` (Motor DSP y Seguridad Auditiva)

Restricciones de diseño:
- `#![forbid(unsafe_code)]` en todo el crate.
- **Cero asignaciones en el hilo de audio**: todos los buffers, planes FFT, tablas ERB y estados del estimador se pre-alocan en `MisoffEngine::new`.

### Cadena de señal (`48 kHz`, análisis `FFT = 512`, síntesis `256`, `Hop = 128` -> `2.67 ms` hop / `5.33 ms` latencia algorítmica)

1. **Bloque STFT WOLA asimétrico (Mauler & Martin, 2007)** (`crates/misoff-core/src/erb.rs`):
   - Ventana de análisis de `512` muestras (`257` bins, `Δf = 93.75 Hz`/bin), el doble de resolución espectral que una FFT de 256.
   - La síntesis usa solo las `256` muestras más recientes con `Hop = 128`, por lo que la latencia algorítmica total sigue siendo `256` muestras (`5.33 ms` a `48 kHz`).
   - Ventanas de análisis/síntesis emparejadas para reconstrucción casi perfecta cuando el filtro está en reposo.
2. **Banco de filtros ERB (`32 bandas`)**:
   - Escala perceptual Glasberg–Moore de `0 Hz` a Nyquist (`24 kHz`).
   - Proyección normalizada `bin -> banda` y `banda -> bin` con simetría conjugada estricta en la FFT compleja.
3. **Extractor de características causal (`FeatureExtractor`)**:
   - **Protección vocal 70–800 Hz**: autocorrelación normalizada en dominio diezmado (`24 kHz`, retardos `30..=343`) combinada con un peine armónico (`voicing = 0.78·autocorrelación + 0.22·peine`) que cubre voces masculinas graves y voces femeninas agudas o risas, junto con envolvente silábica (`speech_context`) para proteger consonantes adyacentes (`/t/`, `/k/`, `/p/`, `/s/`).
   - **F1 `impulse_score`**: paso-alto `> 1.5 kHz` en sub-bloques de `32` muestras (`0.67 ms`) para capturar chasquidos húmedos y crujidos instantáneos.
   - **F2 `hf_flux`**: flujo espectral positivo en `1.5–12 kHz`.
   - **F3 `wet_flatness`**: planitud espectral húmeda en `1.2–9 kHz` discriminada frente a sibilancia `/s/` pura.
   - **F4 `roughness_score`**: modulación rápida de envolvente (`15–120 Hz`) característica de crujidos y masticación.
   - **F5 `burst_density`**: densidad temporal con fuga de trenes de micro-impulsos.
   - **F6 `airflow_score`**: turbulencia sostenida no sonora (`450 Hz – 6 kHz`) para respiración y sorbos.
   - **Tonalidad por bin (`bin_tonality`)**: protección de picos armónicos de voz y música.
4. **Estimador enchufable (`TriggerEstimator`)**:
   - `PsychoacousticEstimator`: operativo desde el día 1 con pesos configurables por `TriggerProfile`.
   - `HybridNeuralEstimator` + `MisoffNetV2` (**activo por defecto**): red causal en Rust puro sin heap, embebida con `include_bytes!` desde `crates/misoff-core/models/misoff_default_v2.misoffnet` (cabecera `MISOFFN2`, `42 914` parámetros, `171 664` bytes) y mezclada con el estimador psicoacústico con `DEFAULT_NEURAL_BLEND = 0.50`. `MisoffEngine::new_dsp_only` usa solo el estimador psicoacústico.
     - Arquitectura: `44` características causales (`32` log-ERB + `6` deltas macro + `6` psicoacústicas, normalizadas por `NeuralFeatureNormalizer` en `dataset.rs`, idénticas bit a bit entre entrenamiento e inferencia) -> `Linear(44→64) + LayerNorm + SiLU` -> `CausalConv1D(64→64, k=3)` -> `2×GroupedGRU(64, groups=2)` con *channel shuffle* -> `34` salidas (`32` triggers ERB + `speech_shield` + `transient_sting`).
     - Coste: `0 MB` VRAM, `0 ms` de latencia extra, `~1%` de un núcleo. Entrenamiento offline silencioso en `training/train_misoffnet_v2.py` (ver `training/README.md`).
5. **Supresor selectivo (`SelectiveSuppressor`)**:
   - **Seis perfiles** (`TriggerProfileId` en `profile.rs`): `EatingMouth`, `VoiceCloseMic`, `BreathingSniff`, `ClicksTapping`, `SubBassImpact` (`25–145 Hz`) y `Balanced`, cada uno con pesos y pisos mínimos por banda propios.
   - **Ganancia `<= 0 dB`**: las ganancias por banda y por bin se limitan a `[piso, 1.0]`; la ruta de alivio nunca amplifica.
   - **Enlace estéreo** (analiza L+R coherente y aplica la misma curva de ganancia a ambos canales).
   - **Piso de naturalidad** (nunca mutea: bandas `< 400 Hz` permanecen casi intactas y las bandas críticas tienen un piso mínimo configurable, p. ej. `-17 dB`).
   - **Suavizador de micro-transitorios** en alta frecuencia (`> 2 kHz`) para redondear el impacto inicial de chasquidos sin oscurecer el habla.
   - **Suavizado espectral `[0.15, 0.70, 0.15]` y temporal orgánico** (ataque rápido, hold breve y release suave) + rampa de bypass de `20 ms` sin clics.
   - **Micro-velo cálido opcional** (`comfort_velvet_level`, `--velvet`): enmascarado suave de hasta `-42 dBFS` solo en pausas con atenuación activa y sin voz; nunca ruido blanco constante.
6. **Cadena de seguridad auditiva (`HearingSafetyChain`, `safety.rs`)**:
   - Sanitizador `NaN`/`Inf` -> `0.0`.
   - Filtro DC `20 Hz` por canal.
   - **Guardia anti-shock / TTTS** (ETSI EG 202 518): amortigua saltos `> +18 dB` en `< 5 ms` por encima de `-18 dBFS` en la región `> 1 kHz`.
   - Guardia anti-acople (picos de banda estrecha sostenidos `~32 ms`, `~15.5 dB` de prominencia, cuando `anti_feedback = true`).
   - **Limitador True-Peak 8×** (estilo ITU-R BS.1770-4, FIR polifásico de `16` taps por fase, plano hasta `20 kHz`) con techo configurable (`-1.0 dBFS` por defecto). Es un limitador de *ganancia* enlazado en estéreo: el codo suave actúa sobre la ganancia (no deforma la onda), mira por adelantado dentro del hop y en el inicio del siguiente (la cola WOLA ya lo contiene, sin latencia extra) y corrige con un pequeño valle de ganancia cualquier pico entre muestras que aún supere el techo. La telemetría `true_peak_out_dbfs` se mide sobre la salida real, sin recortar.
   - **Dosis sonora semanal WHO-ITU-T H.870** estimada con ponderación A (IEC 61672-1) sobre las energías ERB post-ganancia, expuesta en la telemetría.

## Verificación continua (CI)
`.github/workflows/ci.yml` se ejecuta en cada push y Pull Request sobre Ubuntu: instala `pkg-config`, `libasound2-dev` y `libpulse-dev`, ejecuta las pruebas de `misoff-core`, `misoff-ffi`, `misoff-audio` y `misoff-cli`, compila `misoff` en release y lanza `misoff bench`, que falla si algún escenario sintético no se aprueba. `misoff-gui` no se compila en CI porque requiere librerías gráficas de escritorio.

## 2. `misoff-ffi` (C-ABI Multiplataforma)
Expone `include/misoff.h` y compila como librería compartida y estática (`cdylib`, `staticlib`) para enlazar con:
- **Android**: C++ (Oboe / AAudio) + Kotlin/JNI.
- **iOS / iPhone**: Swift (`AVAudioEngine` / Audio Unit `AUv3`).
- **Windows / Linux**: módulos nativos o integraciones externas.

## 3. `misoff-audio` (Audio en vivo y procesador seguro)
- **Linux**: PipeWire vía `libpulse-simple` + gestión automática de `module-null-sink` (`Misoff (Audio Aliviado)`) con restauración garantizada del sink por defecto al salir.
- **Windows / otros**: `cpal` + `ringbuf` SPSC lock-free (WASAPI / CoreAudio).
- **Medios offline**: WAV nativo (`hound`) y vídeos/audios (`MP4`, `MKV`, `WEBM`, `MP3`, etc.) mediante `ffmpeg` manteniendo intacta la pista de vídeo (`-c:v copy`) con pipelines sin deadlock.
