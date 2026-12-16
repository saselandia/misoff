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

### Cadena de señal (`48 kHz`, `FFT = 256`, `Hop = 128` -> `2.67 ms` hop / `5.33 ms` ventana)

1. **Bloque de análisis STFT WOLA**:
   - Ventana de análisis y síntesis `sqrt(Hann)` simétrica (`w[n]^2 + w[n + 128]^2 == 1.0`), lo que garantiza reconstrucción casi perfecta cuando el filtro está en reposo.
2. **Banco de filtros ERB (`24 bandas`)**:
   - Escala perceptual Glasberg–Moore de `0 Hz` a Nyquist (`24 kHz`).
   - Proyección normalizada `bin -> banda` y `banda -> bin` con simetría conjugada estricta en la FFT compleja.
3. **Extractor de características causal (`FeatureExtractor`)**:
   - **Protección vocal 75–500 Hz**: autocorrelación normalizada en dominio diezmado (`24 kHz`, retardos `48..=320`) que cubre voces masculinas graves y voces femeninas agudas o risas, junto con envolvente silábica (`speech_context`) para proteger consonantes adyacentes (`/t/`, `/k/`, `/p/`, `/s/`).
   - **F1 `impulse_score`**: paso-alto `> 1.5 kHz` en sub-bloques de `32` muestras (`0.67 ms`) para capturar chasquidos húmedos y crujidos instantáneos.
   - **F2 `hf_flux`**: flujo espectral positivo en `1.5–12 kHz`.
   - **F3 `wet_flatness`**: planitud espectral húmeda en `1.2–9 kHz` discriminada frente a sibilancia `/s/` pura.
   - **F4 `roughness_score`**: modulación rápida de envolvente (`15–120 Hz`) característica de crujidos y masticación.
   - **F5 `burst_density`**: densidad temporal con fuga de trenes de micro-impulsos.
   - **F6 `airflow_score`**: turbulencia sostenida no sonora (`600 Hz – 6 kHz`) para respiración y sorbos.
   - **Tonalidad por bin (`bin_tonality`)**: protección de picos armónicos de voz y música.
4. **Estimador enchufable (`TriggerEstimator`)**:
   - `PsychoacousticEstimator`: operativo desde el día 1 con pesos configurables por `TriggerProfile`.
   - `HybridNeuralEstimator`: formato compacto versionado `MisoffNetV1` (MLP/GRU causal en Rust puro sin heap) que puede combinar una micro-red entrenada en GPU (RTX 4070 Ti SUPER) con el estimador psicoacústico.
5. **Supresor selectivo (`SelectiveSuppressor`)**:
   - **Enlace estéreo** (analiza L+R coherente y aplica la misma curva de ganancia a ambos canales).
   - **Piso de naturalidad** (nunca mutea: bandas `< 400 Hz` permanecen casi intactas y las bandas críticas tienen un piso mínimo configurable, p. ej. `-17 dB`).
   - **Suavizador de micro-transitorios** en alta frecuencia (`> 2 kHz`) para redondear el impacto inicial de chasquidos sin oscurecer el habla.
   - **Suavizado espectral `[0.15, 0.70, 0.15]` y temporal orgánico** (ataque rápido, hold breve y release suave) + rampa de bypass de `20 ms` sin clics.
6. **Cadena de seguridad auditiva (`HearingSafetyChain`)**:
   - Sanitizador `NaN`/`Inf`.
   - Filtro DC `20 Hz` por canal.
   - Guardia anti-acople (detecta picos estrechos sostenidos cuando `anti_feedback = true`).
   - Limitador suave de techo configurable (`-1.0 dBFS` por defecto).

## 2. `misoff-ffi` (C-ABI Multiplataforma)
Expone `include/misoff.h` y compila como librería compartida y estática (`cdylib`, `staticlib`) para enlazar con:
- **Android**: C++ (Oboe / AAudio) + Kotlin/JNI.
- **iOS / iPhone**: Swift (`AVAudioEngine` / Audio Unit `AUv3`).
- **Windows / Linux**: módulos nativos o integraciones externas.

## 3. `misoff-audio` (Audio en vivo y procesador seguro)
- **Linux**: PipeWire vía `libpulse-simple` + gestión automática de `module-null-sink` (`Misoff (Audio Aliviado)`) con restauración garantizada del sink por defecto al salir.
- **Windows / otros**: `cpal` + `ringbuf` SPSC lock-free (WASAPI / CoreAudio).
- **Medios offline**: WAV nativo (`hound`) y vídeos/audios (`MP4`, `MKV`, `WEBM`, `MP3`, etc.) mediante `ffmpeg` manteniendo intacta la pista de vídeo (`-c:v copy`) con pipelines sin deadlock.
