# Lista de Tareas Pendientes (`TODO.md`)

> Hoja de ruta activa de **Misoff**. Consulta [GOALS.md](GOALS.md) para los objetivos globales y [docs/MISOPHONIA_SCIENTIFIC_STUDY.md](docs/MISOPHONIA_SCIENTIFIC_STUDY.md) para el respaldo científico y técnico.

---

## Diseño y experiencia de usuario
- [ ] **Crear una estética única e identidad visual propia para Misoff**:
  - Diseñar un lenguaje visual distintivo, reconocible, sereno y libre de estrés sensorial (paleta propia, tipografía cuidada, iconografía a medida, micro-animaciones suaves y orgánicas sin destellos ni estímulos estridentes).
  - Rediseñar `misoff-gui` (escritorio Linux/Windows) y definir las guías visuales compartidas para las futuras apps de Android e iOS.
  - Visualizaciones tranquilas en tiempo real (indicador orgánico de calma/alivio en lugar de barras técnicas frías).

### Cuestionario opcional de impacto actual y configuración inicial

- [ ] **Implementar un test breve y sin audio que sugiera ajustes de Misoff y cuándo usarlos.** Mostrarlo durante la configuración inicial e incluir **Omitir por ahora** en todos los pasos. Al omitirlo, abrir Misoff con sus ajustes habituales o los que la persona ya tuviera guardados. Permitir hacerlo o repetirlo desde Ajustes.

**Texto de entrada:** «Te haremos unas preguntas sobre los sonidos que te afectan y cómo influyen en tu día a día. Con tus respuestas, Misoff te sugerirá qué opciones activar y cuándo usarlas. El resultado orienta la configuración de la app. Puedes saltarte cualquier pregunta».

**Preguntas propuestas**

Pedir que piense en **las últimas cuatro semanas**, incluyendo las situaciones que evitó precisamente por esos sonidos. Ofrecer «Prefiero saltar» en cada pregunta. Registrar las respuestas omitidas y «No sé / No aplica» como datos desconocidos.

| Nº | Pregunta | Respuestas |
| --- | --- | --- |
| 1 | ¿Qué sonidos concretos te han molestado especialmente? | Marcar varios: masticación, chicle o crujidos al comer; sorbos o tragos al comer o beber; chasquidos de saliva o tragos entre frases en grabaciones; respiración, sorber por la nariz o carraspeo; tecleo, clics, golpeteos, cubiertos o envoltorios; pisadas amortiguadas o golpes graves; otro; ninguno. «Ninguno» es excluyente. |
| 2 | ¿En qué situaciones aparecen esos sonidos y en cuál te gustaría tener ayuda primero? | Marcar y ordenar por prioridad: comidas en persona; vídeos de comida; vídeos, pódcast o directos con voz cercana; llamadas o reuniones; trabajo o estudio; descanso en casa; transporte o espacios públicos; otra. Vincular cada situación a los sonidos de la pregunta 1 y permitir marcar los que suelen coincidir. |
| 3 | ¿Cuántos días por semana te encuentras con esos sonidos? ¿Suelen aparecer en momentos que puedes prever? | Para cada situación prioritaria: ningún día; menos de un día por semana; 1–2; 3–4; 5–7. Previsibilidad: casi siempre; a veces; casi nunca. Indicar aparte si hubo poca exposición porque evitaste la situación. |
| 4 | Cuando aparecen, ¿qué intensidad suele tener tu reacción de malestar? | 0 = ninguna, 1 = leve, 2 = moderada, 3 = intensa, 4 = muy intensa. Responder por familia prioritaria cuando difiera. «No me expuse» si no puede estimarla. |
| 5 | ¿Cuánto te cuesta volver a lo que estabas haciendo después de que termina el sonido? | 0 = puedo seguir enseguida, 1 = me cuesta un poco, 2 = necesito una pausa breve, 3 = necesito un rato largo, 4 = a menudo no logro retomar la actividad en esa ocasión. «No me expuse» si no puede estimarlo. |
| 6 | ¿Con qué frecuencia cambiaste o evitaste planes por prever esos sonidos? | 0 = nunca, 1 = rara vez, 2 = algunas veces, 3 = a menudo, 4 = casi siempre que surgía la ocasión. |
| 7 | ¿Cuánto dificultaron esos sonidos participar en actividades que te importan? | Puntuar por ámbito (comidas y relaciones, trabajo o estudio, descanso, ocio): 0 = pude participar con normalidad, 1 = interferencia leve, 2 = me costó participar, 3 = tuve que limitar mi participación, 4 = me impidieron participar. Si evitó por completo una actividad por el sonido, puede marcar 4. |
| 8 | ¿Por dónde te gustaría usar Misoff en esas situaciones? | Marcar por situación: audio de vídeos, llamadas o apps del dispositivo; sonido del entorno mediante micrófono y auriculares; ambos; no sé. |
| 9 | ¿Te resultan físicamente incómodos o dolorosos muchos sonidos cotidianos, incluso fuera de los que has marcado? | Sí / No / No sé / Prefiero saltar. Si responde «Sí», ofrecer revisar el techo de salida y el volumen antes de la primera sesión, con un ajuste conservador que la persona pueda confirmar. |

**Resultado y reglas de recomendación**

- Mostrar el **impacto actual declarado** con los niveles «Bajo», «Moderado» o «Alto» y una explicación breve basada en las respuestas. Como regla inicial de producto, con las preguntas 6 y 7 contestadas, usar el mayor valor entre la evitación y la interferencia de los ámbitos aplicables (0–1 bajo, 2 moderado, 3–4 alto). Si falta cualquiera de las dos o ningún ámbito es aplicable, mostrar «Información insuficiente para estimar el impacto» y ofrecer las sugerencias que sí se puedan derivar. Mostrar la intensidad y la recuperación declaradas como contexto. Los niveles y cortes son provisionales y orientativos para personalizar Misoff. El cuestionario es propio y carece de validación clínica.
- Elegir el filtro **por sonido y situación**. Proponer `EatingMouth` para masticación, crujidos y sorbos al comer, `VoiceCloseMic` para chasquidos y tragos entre frases, `BreathingSniff` para respiración, sonidos nasales y carraspeo, `ClicksTapping` para clics, tecleo y cubiertos, y `SubBassImpact` solo si se seleccionaron impactos graves. Ofrecer `Balanced` si se busca un punto de partida suave para una mezcla de sonidos orales, respiratorios y clics. Si no hay un detonante identificado, ofrecer selección manual y explicar qué dato falta.
- Elegir la **forma de uso** según la previsibilidad y la situación que se quiere cubrir. Para una situación previsible, proponer un botón principal **Activar / Pausar alivio**, a un toque y con el estado visible. Para varias situaciones diferenciadas, ofrecer accesos a preajustes por situación. Si en una situación prioritaria los sonidos aparecen al menos 3 días por semana y casi nunca se pueden prever, ofrecer también una sesión prolongada iniciada por la persona, con pausa accesible. Con datos incompletos, ofrecer el control manual de la sesión. Mostrar solamente rutas compatibles con la plataforma y el dispositivo. Para comidas en persona, ofrecer el modo ambiente solo cuando esté disponible la ruta de micrófono a auriculares con protección antiacople.
- Si coinciden varios detonantes en una misma situación, proponer un preajuste con los filtros específicos activados a la vez. El motor actual selecciona un solo `TriggerProfileId`. La futura composición debe unir la detección en una sola etapa de atenuación, respetar el `naturalness_floor` global y validarse antes de ofrecerse. Mientras tanto, ofrecer `Balanced` cuando cubra las familias elegidas o un perfil prioritario con acceso a los demás. Un impacto alto puede justificar accesos más visibles o varios preajustes, incluso con una sola fuente intensa. Empezar con una intensidad conservadora y permitir ajustarla manualmente.
- Mostrar **qué se sugiere, en qué situaciones y por qué**, con opciones para aplicar, editar o seguir con la configuración habitual. Aplicar solo con confirmación y sin iniciar captura ni reproducción desde el cuestionario. Guardar localmente el preajuste aceptado. Mantener el microvelo apagado salvo que la persona lo elija. Conservar la protección de voz, música y ambiente, el piso de naturalidad y la cadena de seguridad, incluso al pausar el alivio.

**Casos de aceptación**

- Una persona que solo indica masticación durante comidas con gente recibe `EatingMouth` y un botón visible para activarlo antes de comer y pausarlo después, si su dispositivo permite procesar el entorno. Si indica vídeos de comida, el mismo perfil se ofrece con la ruta de audio del dispositivo.
- Una persona que evita comidas y tiene dificultades para participar en reuniones por respiración y tecleo recibe un resultado de impacto alto si declara evitación o interferencia de 3–4. Ve un preajuste de comidas y otro para los detonantes simultáneos de las reuniones cuando se valide la composición, con una alternativa compatible mientras tanto.
- Una persona con poca exposición porque evita una situación puede obtener impacto alto. Al omitir el test completo se conservan los ajustes previos. Con respuestas parciales solo se muestran las sugerencias respaldadas por lo contestado.
- Revisar la comprensión en español y comprobar las recomendaciones con casos escritos y sin audio. Validar los perfiles y sus futuras combinaciones con `misoff bench` y el [protocolo de pruebas de Misoff](docs/TESTING_PROTOCOL.md) antes de cualquier escucha voluntaria.

**Base científica.** El contexto de los detonantes y su interferencia cotidiana proceden del consenso de Swedo et al. (2022). El S-Five y su lista de detonantes orientan las preguntas sobre impacto y reacciones. El Duke Misophonia Questionnaire aporta dominios sobre evitación y afrontamiento antes, durante y después. Los perfiles se basan en el atlas acústico y el mapa de perfiles de Misoff. [Estudio de Misoff](docs/MISOPHONIA_SCIENTIFIC_STUDY.md) · [Consenso Delphi](https://doi.org/10.3389/fnins.2022.841816) · [S-Five](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0282777) · [Duke Misophonia Questionnaire](https://doi.org/10.3389/fpsyg.2021.709928)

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
