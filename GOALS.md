# Objetivos del Proyecto Misoff (`GOALS.md`)

**Misoff** es una aplicación multiplataforma de alivio selectivo en tiempo real para personas con **misofonía**. Su propósito es crear un entorno auditivo seguro, tranquilo y natural donde los sonidos detonantes de malestar queden suavizados sin perder claridad en el resto del mundo sonoro.

---

## 1. Misión central
- **Alivio real sin sensación de pérdida**: conseguir que el usuario sienta que ningún sonido volverá a provocarle misofonía, y al mismo tiempo no sienta que se pierde conversaciones, música, risas o matices del entorno.
- **Nunca mutear**: el detonante no debe convertirse en silencio artificial ni en cortes bruscos. Debe suavizarse selectivamente (atenuando sus componentes aversivos: micro-transitorios, chasquidos húmedos, crujidos agudos o flujo turbulento) hasta que deje de generar malestar, manteniendo la continuidad orgánica del sonido.
- **Preservación perfecta del resto de sonidos**: voces masculinas y femeninas (incluyendo rangos agudos de canto, conversación y risa como en vídeos de integrantes de TWICE), consonantes adyacentes, música y ambiente deben sonar nítidos y naturales.

## 2. Rendimiento, latencia y autonomía
- **Latencia mínima imperceptible**: latencia algorítmica objetivo `<= 5.33 ms` (ventana STFT de `256` muestras con salto de `128` muestras = `2.67 ms` a `48 kHz`).
- **Ultra ligero para durar todo el día**: cero asignaciones de memoria (`zero-alloc`) en el hilo de audio en tiempo real, núcleo en Rust optimizado para CPU, consumo mínimo de batería y CPU (`< 2%` de un núcleo en escritorio y diseño apto para móviles/DSP).

## 3. Salud y seguridad auditiva
- **Respeto estricto por un canal auditivo sano**:
  - **Sin ganancia positiva accidental**: el sistema solo atenúa o preserva (`ganancia <= 0 dB` en la ruta de alivio).
  - **Techo de seguridad true-peak / soft-limiter**: limitación instantánea configurable (por defecto `-1.0 dBFS`) para impedir picos peligrosos.
  - **Filtro subsónico (DC blocker a 20 Hz)** y sanitización de valores anómalos (`NaN`/`Inf` -> `0.0`).
  - **Transiciones sin clics**: suavizado temporal orgánico y rampas suaves en bypass.
  - **Guardia anti-acople (Howling Guard)**: detección y atenuación automática de retroalimentación estrecha cuando se usa micrófono hacia auriculares.

## 4. Visión multiplataforma y modo auriculares (estilo AirPods)
- **Plataformas principales**: Windows, Linux y Android, con iPhone/iOS como plataforma secundaria, compartiendo el mismo núcleo portátil (`misoff-core` + `misoff-ffi`).
- **Futuro modo transparencia en tiempo real**: captar el sonido del mundo exterior mediante los micrófonos de auriculares tipo AirPods / TWS / diadema y devolverlo al instante por los altavoces del auricular con el filtro de alivio activo, de forma segura, estable y no intrusiva.

## 5. Personalización sin exclusivizar el efecto
- **Múltiples perfiles por tipo de paciente**: sabemos que distintos pacientes tienen detonantes diferentes. Misoff incluye modos dedicados que no comprometen la experiencia general:
  - *Boca y Masticación* (chasquidos húmedos, labios, cubiertos, crujidos de snacks).
  - *Respiración y Sorbos* (sorbos, nariz, respiración audible y turbulencia aérea), hoy integrado en *Masticación, saliva y respiración*.
  - *Clics y Tecleo* (clics de ratón, teclados mecánicos, golpes secos repetitivos).
  - *Universal Equilibrado* (protección general no intrusiva para uso diario).
- **Motor evolutivo híbrido**: base DSP psicoacústica inmediata desde el día 1, con arquitectura lista para integrar una micro-IA causal entrenada con evidencia real para mejorar la discriminación entre detonante y habla/risa.

## 6. Evidencia con pacientes y ética de pruebas mínimas
- **Mínimo posible de pruebas en humanos**: validar primero `>95%` de los cambios con benchmarks sintéticos automáticos (`misoff bench`) y análisis objetivo sobre archivos procesados antes de pedir escucha a cualquier persona.
- **Pruebas breves, seguras y voluntarias**:
  - Colaborar con ayudantes/pacientes de misofonía dispuestos a aportar evidencia para calibrar la mejor experiencia posible sin exclusivizar el producto.
  - Evaluar con material realista (por ejemplo, fragmentos cortos de vídeos comiendo de cantantes de TWICE) para confirmar dos criterios simultáneos: **cero malestar por el detonante** y **comprensión cristalina de voces y risas**.
  - Empezar **siempre** las pruebas humanas por la versión ya filtrada, con clips cortos (15–30 s), volumen moderado y botón/tecla de parada instantánea.

## 7. Identidad y estética única
- **Estética propia y serena**: construir una identidad visual única, reconocible y coherente en todas las plataformas (escritorio y móvil), diseñada para transmitir calma, seguridad y mínima intrusión visual sin parecer una herramienta técnica genérica.

