# Arquitectura de Misoff

Misoff suaviza los sonidos detonantes en tiempo real y conserva su continuidad, junto con la claridad de voces, consonantes, risas, canto, música y ambiente. El procesamiento reside en un núcleo Rust portable que comparten las interfaces de escritorio, el procesamiento offline y las integraciones C.

```text
misoff-gui / misoff-cli             → misoff-audio → misoff-core
misoff-cli (bench y extract-features)             → misoff-core
Integración C                       → misoff-ffi   → misoff-core
```

## 1. Motor de audio en tiempo real (`misoff-core`)

[`MisoffEngine::process_interleaved`](../crates/misoff-core/src/lib.rs) procesa audio `f32` mono o estéreo entrelazado en el mismo búfer. El crate mantiene `#![forbid(unsafe_code)]`. Los constructores reservan los búferes y preparan los planes FFT, las tablas ERB y el estado del estimador. El procesamiento por bloque y la actualización de parámetros evitan asignaciones en el hilo de audio. El objetivo de rendimiento es consumir menos del 1 % de un núcleo. La frecuencia de muestreo y el número de canales se fijan al construir el motor.

### Análisis, estimación y síntesis

1. **WOLA asimétrica.** Cada salto de 128 muestras actualiza una ventana causal de 512 muestras. La síntesis usa las 256 muestras más recientes de la IFFT. El par de ventanas mantiene una suma de productos unitaria en el solapamiento para reconstruir la señal con ganancia unitaria. A 48 kHz, cada salto dura **2,67 ms**, la resolución es **93,75 Hz por bin** y la latencia algorítmica es **256 muestras (5,33 ms)**. La captura y la reproducción añaden la latencia de sus propios búferes. [Ventanas y constantes WOLA](../crates/misoff-core/src/erb.rs)
2. **Banco de 32 bandas ERB.** Los centros cubren de 30 Hz a `min(0,96 × Nyquist, 20 500 Hz)` en la escala Glasberg–Moore. Los pesos normalizados proyectan la potencia de los 257 bins únicos a las bandas y devuelven las ganancias a los bins. En estéreo, el análisis combina la potencia de ambos canales con la de su suma coherente. [Banco ERB](../crates/misoff-core/src/erb.rs) · [Análisis por salto](../crates/misoff-core/src/lib.rs)
3. **Características causales.** `FeatureExtractor` combina autocorrelación en la señal diezmada y peine armónico para detectar periodicidad de **70–800 Hz**. El contexto silábico ayuda a preservar consonantes adyacentes. La detección usa impulsividad, flujo espectral, planitud, rugosidad de modulación, densidad de ráfagas y turbulencia, además de distinguir tonalidad y transitorios por bin. La predetección a 2,2 kHz usa el salto entrante para ajustar el suavizado temporal antes de emitir el siguiente bloque de salida, aprovechando los búferes WOLA. [Extracción de características](../crates/misoff-core/src/features.rs)
4. **Estimación híbrida.** `TriggerEstimator` combina la estimación psicoacústica con `MisoffNetV3` por defecto. Por cada salto estima actividad detonante por banda ERB, protección vocal y presencia de transitorios. [Estimadores](../crates/misoff-core/src/estimator.rs)
5. **Supresión selectiva.** `SelectiveSuppressor` limita la ganancia objetivo de cada banda a un máximo de 1 (0 dB) y conserva el mayor de los dos pisos de naturalidad, el del perfil y `naturalness_floor`. Aplica ataque, retención y liberación por perfil, suavizado entre bandas y protección de picos armónicos antes de la síntesis. Usa la misma curva de ganancia en ambos canales y aplica la misma ganancia real a los bins conjugados `k` y `N - k`. Tras la síntesis suaviza los microtransitorios de alta frecuencia. El bypass reduce progresivamente el alivio con una rampa nominal de 20 ms y mantiene la cadena de seguridad activa. [Supresor](../crates/misoff-core/src/suppressor.rs) · [Aplicación de ganancias](../crates/misoff-core/src/lib.rs)

### DSP y MisoffNetV3

`MisoffEngine::new` carga [el modelo embebido](../crates/misoff-core/models/misoff_default_v3.misoffnet) con `DEFAULT_NEURAL_BLEND = 0.50`. Si falla la carga, usa el estimador psicoacústico. `new_dsp_only` selecciona ese estimador explícitamente y `with_neural_bytes` admite pesos externos. Los pesos V3 conservan la arquitectura causal de `MisoffNetV2`. El formato `MISOFFN2` contiene 8 bytes de cabecera y 42 914 parámetros `f32` en orden little-endian, para un total de **171 664 bytes**. [Constructores](../crates/misoff-core/src/lib.rs) · [Formato e inferencia](../crates/misoff-core/src/estimator.rs)

La entrada de 44 características contiene 32 energías log-ERB normalizadas, seis variaciones de energía por grupo de bandas y seis descriptores psicoacústicos. La red aplica `Linear(44 → 64)`, LayerNorm y SiLU, seguidas de una Conv1D causal `64 → 64` de kernel 3 con SiLU y dos GRU de 64 unidades en dos grupos, con reordenamiento de canales entre capas. Las 34 salidas sigmoides se mezclan con las del DSP y corresponden a 32 bandas detonantes, `speech_shield` y `transient_sting`. La inferencia se ejecuta en CPU en Rust puro, sin asignaciones por salto ni demora algorítmica adicional. La extracción de entrenamiento con `misoff extract-features` comparte `NeuralFeatureNormalizer` con la inferencia. [Estimador híbrido](../crates/misoff-core/src/estimator.rs) · [Extracción para entrenamiento](../crates/misoff-core/src/dataset.rs) · [Entrenamiento offline](../training/README.md)

### Perfiles y seguridad auditiva

Los perfiles integrados son `EatingAsmr` (por defecto en la GUI), `EatingMouth` y `BreathingSniff` (heredados, fuera de la GUI), `VoiceCloseMic`, `ClicksTapping`, `SubBassImpact` y `Balanced`. El microvelo cálido es opcional, viene desactivado y se modula con la atenuación activa y el nivel de protección vocal. [Perfiles y configuración](../crates/misoff-core/src/profile.rs) · [Microvelo](../crates/misoff-core/src/suppressor.rs)

El perfil **Masticación, saliva y respiración** (`EatingAsmr`, `--profile asmr`, ID 6 en C) sustituye en la GUI a «Boca y Masticación». Su curva de sensibilidad se amplía a la turbulencia de respiración y sorbos (600 Hz – 5,5 kHz) y pondera `airflow_score` con 0,30, manteniendo por debajo de 600 Hz la curva de masticación para no tocar fundamentales ni primer formante. `TriggerProfileId::recommended_settings` y `recommended_blend` definen su ajuste recomendado (intensidad 1,0, naturalidad −22 dB, microvelo 0, mezcla neuronal 0,75), que la GUI aplica al seleccionarlo. El resto de perfiles, la CLI, la ABI de C y el benchmark siguen usando `DEFAULT_NEURAL_BLEND = 0.50`. Usa la actividad media de las bandas de 1,2 a 9,5 kHz y la protección vocal de V3 para atenuar también el cuerpo de la masticación. La envolvente tiene un ataque de 5 ms y una liberación de 350 ms entre impulsos. Cuando aumenta la confianza vocal, la reducción adicional se retira con una constante de 4 ms y la protección se mantiene durante 100 ms para cubrir consonantes. La telemetría de este perfil promedia las ganancias entre 350 Hz y 12 kHz antes del refinamiento por bin.

Dentro del mismo perfil, tres mecanismos causales separan masticación, música y voz sin cambiar de modo:

- **Contexto musical (`MusicContext`)**. Mide continuidad de energía (`E[amplitud]² / E[potencia]` con constante de 190 ms) y presencia sostenida de graves o picos tonales hasta 4,2 kHz. Con histéresis (entrada exigente, permanencia más fácil entre golpes de percusión), reduce la intensidad de alivio hasta un 99 % mientras dura una base musical. La protección se activa en ~25 ms y se libera en ~420 ms. Los sorbos pueden parecer sostenidos y tonales, pero llevan turbulencia (`airflow_score`) que la música no tiene: si el flujo de aire medio en 300 ms supera ~0,04 y la voz neuronal está por debajo de ~0,08, ese flujo anula la protección musical. Sin modelo neuronal no se aplica este veto.
- **Memoria de escena de masticación**. Una segunda envolvente lenta sube en ~120 ms de masticación sin voz, decae en ~2,5 s y se anula en ~15 ms cuando aparece habla. Mantiene la reducción entre bocados (al menos el 85 % de la escena) para que cada nuevo ataque llegue ya suavizado. En escena, el refinamiento por bin amortigua transitorios desde 700 Hz y el suavizador temporal de agudos baja su umbral y su ganancia mínima.
- **Moldeador de transitorios en medios (450 Hz – 2 kHz)**. Solo en escena de masticación, limita cuánto puede sobresalir un ataque rápido sobre el lecho reciente (~6 dB, envolvente lenta de 300 ms) en lugar de bajar el lecho entero. Respeta el piso de naturalidad y se desactiva con la protección vocal.

- **Limitador de chasquidos de saliva (> 2 kHz)**. Siempre activo en este perfil, también mientras se habla y sobre música, porque compara cada ataque con su propio lecho. Limita a +12 dB (`CLICK_MAX_RISE = 4`) cuánto puede subir una envolvente rápida (ataque 0,25 ms, liberación 3 ms) sobre el lecho de 15 ms. Los chasquidos de 1 a 4 ms en pausas pierden la mayor parte de su energía, mientras que sibilantes, oclusivas y platos de batería solo redondean su primer flanco.
- **Chasquidos secos en pausas**. Un impulso con más de 12 dB de energía por encima de 1,5 kHz que por debajo de 900 Hz no tiene voz debajo. Mientras dura (ataque de 2 ms, liberación de 40 ms), borra la memoria de conversación en ~60 ms y permite el alivio completo aunque se acabe de hablar. La /s/ sostenida no cuenta, porque no es impulsiva.
- **Des-crepitador**. En escena de masticación, el limitador de chasquidos (ahora con corte en 1 kHz) limita también cada microimpulso a +4 dB sobre un lecho de 4 ms. Así conserva el nivel y el cuerpo del sonido y suaviza su grano húmedo.
- **Presencia de habla lenta**. La protección vocal neuronal se queda baja con voz real sobre música (mediana ~0,3), así que el perfil también promedia `max(voicing, speech_context)` con una constante de 0,8 s. Medido en referencias reales, el habla queda por encima de 0,47 el 95 % del tiempo y la masticación ASMR por debajo de 0,45 el 90 %. Cuando la presencia supera ~0,50, se retiran el alivio adicional de la escena y hasta el 70 % de la intensidad base, para que una conversación con música suene prácticamente igual.
- **Voz real frente a respiración**. La sonoridad DSP también se activa con respiración y sorbos (presencia mediana ~0,57 en respiración de ESC-50, igual que habla). Por eso, con modelo neuronal, cada trama solo cuenta como habla en la medida en que (a) el tono es continuo entre tramas (saltos de menos de ~9 Hz en al menos el 25–55 % de las tramas sonoras, media de 300 ms), (b) la voz neuronal suavizada (salida `speech_shield` sin mezclar con DSP) supera 0,04–0,14, o (c) hay una base musical reciente (protección musical con subida de 2 s y memoria de 8 s). La voz neuronal separa bien: ~0,01–0,05 en respiración y sorbos, 0,18–0,48 en risas y 0,4–0,8 en habla. Con la presencia ya limpia de respiración, los umbrales de conversación bajan 0,10 (corte base desde 0,40 y alivio de escena desde 0,45) para seguir cubriendo risas y voz sobre música. En modo solo DSP o con mezcla neuronal 0, se mantiene el comportamiento anterior.

Todo el estado es escalar y preasignado, por lo que se mantienen las cero asignaciones y los 5,33 ms de latencia.

- **Sanitización y DC.** El motor sustituye `NaN` e infinitos de entrada por cero. En la salida, la cadena vuelve a sanear las muestras y aplica un filtro de bloqueo DC de **20 Hz** por canal.
- **Guardia antiacople.** Si `anti_feedback` está activo, detecta picos estrechos persistentes y aplica un filtro de rechazo en el dominio espectral antes de la síntesis. `LiveSession` activa esta protección al iniciar el modo de micrófono. Las integraciones que usan el motor directamente deben activarla al enviar señal de micrófono a auriculares.
- **Guardia contra shock acústico (TTTS).** Compara una envolvente rápida con una de referencia tras un paso alto de 1 kHz. Atenúa las subidas repentinas cuando la envolvente rápida supera aproximadamente −18 dBFS y se sitúa más de 18 dB por encima de la referencia.
- **Limitador True-Peak 8×.** Limitador de ganancia enlazado en estéreo, en el estilo de ITU-R BS.1770-4, con FIR polifásico de 8 fases y 16 coeficientes por fase, plano hasta 20 kHz y techo configurable de **−1,0 dBFS por defecto**. La rodilla suave actúa sobre la ganancia sin deformar la onda, mira por adelantado dentro del salto y al inicio del siguiente (la cola WOLA ya lo contiene, sin latencia extra) y corrige con un pequeño valle de ganancia cualquier pico entre muestras que aún supere el techo. La telemetría `true_peak_out_dbfs` se mide sobre la salida real.
- **Dosis estimada WHO-ITU H.870.** Integra la energía ERB con ponderación A y ganancias aproximadas, usando una referencia nominal de 94 dBA a 0 dBFS. `dose_pct_weekly_sensitive` expresa el acumulado del motor como porcentaje de un presupuesto semanal sensible de **0,40 Pa²·h**. El acumulado se reinicia al restablecer el motor y la estimación depende de la referencia nominal del dispositivo.

[Cadena de seguridad y telemetría](../crates/misoff-core/src/safety.rs) · [Activación desde la sesión en vivo](../crates/misoff-audio/src/live.rs)

## 2. Integración en vivo y offline (`misoff-audio`)

- **Linux.** La sesión usa `libpulse-simple` a través de PulseAudio o de la capa de compatibilidad de PipeWire. El modo de audio del sistema crea `misoff_filter` con `pactl`, captura `misoff_filter.monitor` y reproduce en la salida seleccionada o en el sink predeterminado original. La sesión rechaza explícitamente `misoff_filter` como salida. Cada `PulseSimpleStream` se abre, se usa y se libera en el mismo hilo de audio. Al detener la sesión, la limpieza intenta restaurar el sink original y descargar el módulo mediante `pactl`. [Sesión en vivo](../crates/misoff-audio/src/live.rs) · [Streams PulseAudio](../crates/misoff-audio/src/linux_pulse.rs) · [Sink virtual](../crates/misoff-audio/src/pipewire_sink.rs)
- **Windows y macOS.** El backend `cpal` abre dispositivos de entrada y salida y comunica sus callbacks mediante un búfer circular SPSC. [Backend de dispositivos](../crates/misoff-audio/src/live.rs)
- **Medios offline.** El procesador usa `hound` para WAV y `ffmpeg` para otros formatos. Al generar vídeo, copia la pista de vídeo con `-c:v copy` y codifica el audio procesado en AAC. [Procesador de medios](../crates/misoff-audio/src/media.rs)
- **Presets.** La configuración personal se guarda en `$XDG_CONFIG_HOME/misoff/presets.json` o `~/.config/misoff/presets.json` en Linux y en `%APPDATA%\misoff\presets.json` en Windows. [Almacenamiento de presets](../crates/misoff-audio/src/presets.rs)

## 3. ABI de C y plataformas (`misoff-ffi`)

[`misoff.h`](../crates/misoff-ffi/include/misoff.h) expone un handle opaco, constructores con el modelo embebido o pesos externos, ajuste de parámetros, procesamiento `f32` en el mismo búfer, telemetría y consulta de latencia en muestras. El crate se compila como biblioteca compartida, estática y `rlib`.

Windows, Linux y Android son las plataformas objetivo principales e iOS es secundaria. El backend nativo de PipeWire, WASAPI Process Loopback, las integraciones móviles y el modo transparencia en el propio auricular figuran en la [hoja de ruta](../TODO.md).

## 4. Verificación

```sh
cargo test --workspace
cargo build --release --workspace
./target/release/misoff bench
./target/release/misoff devices
```

La validación de audio comienza con el benchmark y el análisis objetivo offline. El proyecto busca cubrir así más del 95 % de la validación antes de pedir escucha a voluntarios. Cualquier prueba voluntaria sigue el [protocolo de pruebas mínimas](TESTING_PROTOCOL.md) y empieza con la versión procesada en un clip breve con parada inmediata.

### Integración continua

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) se ejecuta en cada push y Pull Request sobre Ubuntu. Instala `pkg-config`, `libasound2-dev` y `libpulse-dev`, prueba `misoff-core`, `misoff-ffi`, `misoff-audio` y `misoff-cli`, compila `misoff` en release y ejecuta `misoff bench`, que falla si algún escenario sintético no se aprueba. `misoff-gui` no se compila en CI porque requiere librerías gráficas de escritorio.
