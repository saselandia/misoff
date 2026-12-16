# Lista de Tareas Pendientes (`TODO.md`)

> Hoja de ruta activa de **Misoff**. Consulta [GOALS.md](GOALS.md) para los objetivos globales y [docs/MISOPHONIA_SCIENTIFIC_STUDY.md](docs/MISOPHONIA_SCIENTIFIC_STUDY.md) para el respaldo científico y técnico.

---

## Diseño y experiencia de usuario
- [ ] **Crear una estética única e identidad visual propia para Misoff**:
  - Diseñar un lenguaje visual distintivo, reconocible, sereno y libre de estrés sensorial (paleta propia, tipografía cuidada, iconografía a medida, micro-animaciones suaves y orgánicas sin destellos ni estímulos estridentes).
  - Rediseñar `misoff-gui` (escritorio Linux/Windows) y definir las guías visuales compartidas para las futuras apps de Android e iOS.
  - Visualizaciones tranquilas en tiempo real (indicador orgánico de calma/alivio en lugar de barras técnicas frías).

## Motor de audio e IA causal (`MisoffNetV2`)
- [x] Entrenar en GPU (`training/train_misoffnet_v2.py`) un primer modelo real `.misoffnet` combinando *FOAMS*, *ESC-50*, *Zeroth-Korean* y *LibriSpeech* + simulación *close-mic* y embeberlo en `misoff-core` (`crates/misoff-core/models/misoff_default_v2.misoffnet`, `168 KB`, `0 MB` VRAM en uso).
- [x] Añadir selector en la GUI para cargar pesos `.misoffnet` alternativos o alternar entre modo híbrido y solo DSP (`EngineMode` en `misoff-core`, grupo «Motor de detección» en la pestaña En Vivo; también aplica al Probador Seguro y al benchmark).
- [ ] Ampliar `misoff bench` con métricas adicionales de inteligibilidad (STOI / SI-SDR por bandas de formantes).

## Plataformas y latencia mínima en vivo
- [ ] **Linux**: añadir backend nativo `libpipewire-0.3` (`pw_filter` / filter-chain) para operar en el grafo síncrono de PipeWire a quantum `64/128`.
- [ ] **Windows**: integrar captura directa **WASAPI Process Loopback + `IAudioClient3`** de baja latencia (sin requerir drivers virtuales externos como VB-Cable).
- [ ] **Android**: crear app nativa con **Oboe / AAudio (`LowLatency` + `Exclusive`)** + `AudioPlaybackCapture` enlazada a `misoff-ffi`.
- [ ] **iPhone / iOS (secundaria)**: empaquetar `misoff-ffi` como `.xcframework` e integrar con `AVAudioEngine` / `AUv3`.
- [ ] **Futuro modo transparencia (auriculares estilo AirPods)**: explorar ejecución `#![no_std]` en DSP de auriculares / LE Audio LC3plus con latencia `< 5 ms` y detector de auto-voz (*Own-Voice Protection*).

## Validación clínica y ética
- [ ] Preparar clips cortos seguros (`15–20 s`, p. ej. vídeos comiendo de integrantes de TWICE) con `./scripts/prepare_safe_clip.sh` y revisar informes JSON objetivos.
- [ ] Realizar micro-pruebas voluntarias mínimas siguiendo [docs/TESTING_PROTOCOL.md](docs/TESTING_PROTOCOL.md) para afinar perfiles por tipo de paciente.
