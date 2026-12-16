# Protocolo Ético de Pruebas Mínimas (`docs/TESTING_PROTOCOL.md`)

Principio rector: **proteger siempre al paciente o voluntario de misofonía**. Ninguna persona debe exponerse a audio sin verificar ni a sesiones largas o innecesarias.

---

## Fase 0 — Validación sintética automática (0 exposición humana)
Antes de probar cualquier cambio en audio real o con un voluntario, ejecutar:
```bash
misoff bench
```
Criterios mínimos que deben cumplirse automáticamente:
1. Latencia algorítmica `<= 5.33 ms`.
2. Voz femenina (`220–340 Hz`) y masculina (`110–160 Hz`) preservadas (`pérdida RMS < 1.5 dB`).
3. Atenuación clara de masticación/crujidos en bandas críticas (`>= 7 dB`) **sin mutear** (`RMS residual > -45 dBFS`).
4. Seguridad auditiva: pico de salida `<= -1.0 dBFS`, cero `NaN`/`Inf`, anti-acople operativo ante tonos resonantes.

## Fase 1 — Procesamiento offline y verificación objetiva (0 exposición humana inicial)
Para probar con material realista (por ejemplo, un vídeo comiendo de integrantes de TWICE):
1. Recortar un fragmento corto (15–25 segundos) y procesarlo offline:
   ```bash
   ./scripts/prepare_safe_clip.sh entrada.mp4 salida_aliviada.mp4 0 20
   ```
2. Revisar primero el **informe JSON** sin reproducir el audio:
   - Verificar que `peak_output_dbfs <= -1.0`.
   - Verificar que `avg_trigger_attenuation_db` y `trigger_frames_pct` confirman alivio activo en los tramos de comida.
   - Verificar que `speech_frames_pct` refleja la presencia de voces/risas protegidas.
3. Si es posible, una persona **sin misofonía** revisa primero el fragmento procesado para confirmar que no hay artefactos bruscos ni cortes.

## Fase 2 — Prueba humana mínima con voluntario (solo cuando sea necesaria)
Condiciones obligatorias:
1. **Consentimiento y control total**: el voluntario conoce la duración del clip (15–30 s), el perfil usado y tiene la mano en pausa/volumen o tecla de parada inmediata.
2. **Empezar SIEMPRE por la versión filtrada**: nunca reproducir el audio original sin filtrar primero ni forzar comparaciones A/B con el original si el clip filtrado ya cumple su función.
3. **Volumen conservador**: comenzar al 40–50% del volumen habitual en auriculares.
4. **Parada instantánea**: si aparece la más mínima incomodidad, detener de inmediato y anotar el ajuste sin repetir el clip.

### Registro breve de evidencia (sin saturar al voluntario)
Anotar únicamente 5 datos por prueba:
- Perfil e intensidad usados (ej. `eating`, `0.75`, piso `0.14`).
- **Malestar por detonantes** (`0` = nada de malestar, `10` = malestar alto).
- **Claridad de voces y risas** (`0` = ininteligible, `10` = cristalino).
- **Naturalidad / sensación de no-muteo** (`0` = artificial/cortado, `10` = totalmente natural).
- Comentario breve opcional (ej. "el crujido inicial aún se nota un poco" o "se entiende toda la conversación y no molesta").
