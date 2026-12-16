# Estudio Científico, Psicoacústico y de Ingeniería para Misoff (`docs/MISOPHONIA_SCIENTIFIC_STUDY.md`)

> Documento de referencia científica, acústica (Hz / ms / dB), clínica y de arquitectura DSP/IA en tiempo real para orientar la evolución completa de **Misoff**. Integra literatura neurocientífica revisada por pares, psicofísica de prótesis auditivas, normativa internacional de salud auditiva y análisis empírico de comunidades de pacientes con misofonía.

---

## Índice

1. [Resumen Ejecutivo y Tesis Central de Ingeniería](#1-resumen-ejecutivo-y-tesis-central-de-ingeniería)
2. [Fundamentos Neurobiológicos, Clínicos y Epidemiológicos](#2-fundamentos-neurobiológicos-clínicos-y-epidemiológicos)
3. [Evidencia Empírica de Pacientes en Internet: Qué Funciona y Por Qué Fracasan las Soluciones Actuales](#3-evidencia-empírica-de-pacientes-en-internet-qué-funciona-y-por-qué-fracasan-las-soluciones-actuales)
4. [Atlas Acústico en Hercios (Hz) y Milisegundos (ms): Detonantes de Misofonía](#4-atlas-acústico-en-hercios-hz-y-milisegundos-ms-detonantes-de-misofonía)
5. [Atlas Acústico de Preservación: Habla, Fonética Multilingüe (Coreano/Inglés/Español), Risa, Canto y Música](#5-atlas-acústico-de-preservación-habla-fonética-multilingüe-coreanoinglésespañol-risa-canto-y-música)
6. [El Problema de Separación Quirúrgica: Cómo Distinguir Consonantes de Detonantes Orales](#6-el-problema-de-separación-quirúrgica-cómo-distinguir-consonantes-de-detonantes-orales)
7. [Auditoría Técnica de Misoff v0.1 y Brechas Identificadas (Gap Analysis)](#7-auditoría-técnica-de-misoff-v01-y-brechas-identificadas-gap-analysis)
8. [Arquitectura DSP de Próxima Generación (Misoff v0.2 / v1.0)](#8-arquitectura-dsp-de-próxima-generación-misoff-v02--v10)
9. [Diseño del Micro-Modelo Neuronal Causal (`MisoffNetV2`): Dataset, Pérdida Psicoacústica e Inferencia](#9-diseño-del-micro-modelo-neuronal-causal-misoffnetv2-dataset-pérdida-psicoacústica-e-inferencia)
10. [Física de Baja Latencia, Efecto Peine y Hoja de Ruta Multiplataforma / Modo Transparencia (Auriculares)](#10-física-de-baja-latencia-efecto-peine-y-hoja-de-ruta-multiplataforma--modo-transparencia-auriculares)
11. [Seguridad Auditiva Nivel Médico: Normativa WHO-ITU H.870, NIOSH, Hiperacusia y TTTS](#11-seguridad-auditiva-nivel-médico-normativa-who-itu-h870-niosh-hiperacusia-y-ttts)
12. [Protocolo Clínico y Ético de Validación con Exposición Humana Mínima](#12-protocolo-clínico-y-ético-de-validación-con-exposición-humana-mínima)
13. [Especificación Accionable de Implementación por Bloques](#13-especificación-accionable-de-implementación-por-bloques)
14. [Bibliografía Científica y Técnica](#14-bibliografía-científica-y-técnica)

---

## 1. Resumen Ejecutivo y Tesis Central de Ingeniería

La investigación neurocientífica moderna demuestra que la misofonía **no es una simple molestia por sonidos fuertes** (eso corresponde a la hiperacusia), ni un defecto del oído periférico. Es una respuesta neurofisiológica desproporcionada de lucha o huida (*fight-or-flight*) mediada por:
1. **Hiperactivación de la corteza insular anterior (AIC)** (*Salience Network*) conectada de forma anómala con la amígdala, el hipocampo y la corteza prefrontal ventromedial (Kumar et al., 2017).
2. **Hiper-espejado motor orofacial (*Motor Hyper-Mirroring*)**: hiperconectividad entre la corteza auditiva y la corteza premotora ventral orofacial, haciendo que el cerebro del paciente simule involuntariamente la acción bucal/nasal ajena como una intrusión física (Kumar et al., 2021).
3. **Puerta cognitiva de identificación de la fuente (*Source Identification Gate*)**: la descarga autonómica y emocional se dispara de forma abrupta en el instante en que el cerebro **reconoce semánticamente la firma acústica del detonante** (por ejemplo, identificar humedad salival, masticación o sorbo), incluso a volúmenes muy bajos (Savard et al., 2022; Enzler et al., 2021; Hansen et al., 2024).

### Las tres leyes de diseño que derivan para Misoff

1. **Ley de Desnaturalización sin Muteo (No-Gate Principle)**:
   - No es necesario —ni deseable— silenciar un detonante a $-\infty\text{ dB}$. Hacer *muting* o *noise gating* genera cortes artificiales ("pumping"), empeora la **hipervigilancia y ansiedad anticipatoria** y degrada el habla cercana.
   - Basta con **eliminar la firma espectral y micro-temporal que delata la acción motora húmeda/impulsiva** (los micro-transitorios de `0.4–12 ms` en `2.0–12 kHz` y la rugosidad de modulación de `15–120 Hz` en `1.2–9 kHz`), dejando un remanente suave, redondeado y orgánico por debajo del umbral de identificación aversiva de Savard.
2. **Ley de Preservación de Ganancia Central (Anti-Hyperacusis Principle)**:
   - El aislamiento continuo mediante cancelación activa (ANC) total, tapones o ruido blanco elevado induce una **compensación de ganancia auditiva central**: el sistema nervioso sube su sensibilidad interna y, al retirar la protección, los sonidos cotidianos resultan dolorosos (hiperacusia secundaria).
   - Al mantener el mundo sonoro a `0 dB` con timbre natural y atenuar únicamente las micro-estructuras detonantes durante los milisegundos en que ocurren, Misoff evita la privación sensorial y protege la homeostasis auditiva para un uso de todo el día.
3. **Ley de Coherencia Temporal y Espacial (`< 6 ms` para Transparencia Abierta)**:
   - En consumo multimedia (PC/móvil) cualquier latencia `< 15–20 ms` mantiene la sincronía labial (*lip-sync*), pero en el futuro **modo transparencia con auriculares** la mezcla entre sonido directo filtrado por el sello del auricular y sonido procesado exige una latencia total **`< 5–6 ms`** (Stone & Moore, 1999, 2008) para evitar coloración metálica por **efecto peine (*comb filtering*)** y mareo al hablar.

---

## 2. Fundamentos Neurobiológicos, Clínicos y Epidemiológicos

### 2.1. Definición de consenso y prevalencia real
- **Consenso Internacional Delphi (Swedo et al., 2022)**: define formalmente la misofonía como un trastorno de tolerancia reducida a sonidos específicos o estímulos asociados que provocan respuestas emocionales (ira, asco intenso, ansiedad, pánico), fisiológicas (taquicardia, sudoración, tensión muscular, activación simpática) y conductuales (evitación, escape) que no se explican por sonoridad física (SPL) ni por pérdida auditiva estándar.
- **Prevalencia poblacional (Vitoratou et al., 2023)**: utilizando la escala psicométrica multidimensional **S-Five** y entrevistas clínicas estructuradas sobre una muestra representativa del Reino Unido, se estimó que el **18.4%** de la población general experimenta síntomas de misofonía con una carga clínica significativa en su vida diaria. No es un nicho marginal: casi 1 de cada 5 personas sufre algún grado relevante de intolerancia selectiva a estos sonidos.

### 2.2. Circuito neuronal implicado y ventana temporal de disparo
- **Respuesta fisiológica objetiva (Edelstein et al., 2013)**: mediciones de conductancia eléctrica de la piel (SCR) confirman activación autonómica simpática objetiva ante estímulos auditivos orofaciales frente a controles sanos.
- **Red de Saliencia e Interocepción (Kumar et al., 2017)**: mediante fMRI se demostró que los sonidos detonantes provocan una hiperactivación específica en la **corteza insular anterior (AIC)** —encargada de asignar urgencia biológica a estímulos externos y regular señales interoceptivas cardíacas/viscerales— acoplada a una hiperconectividad anormal con amígdala, vmPFC e hipocampo.
- **Base motora orofacial (Kumar et al., 2021)**: la respuesta en la corteza auditiva primaria (A1) ante un sonido de masticación es prácticamente normal; la anomalía reside en la conexión directa entre corteza auditiva secundaria y **corteza premotora ventral orofacial**. Las pistas acústicas que codifican *cinemática articular húmeda* (despegue de mucosa labial/lingual, fractura dental, succión nasal) son exactamente las que excitan esa proyección motora.
- **Dependencia de reconocimiento de fuente (Savard et al., 2022; Hansen et al., 2021, 2024)**:
  - Cuando un sonido detonante es parcialmente enmascarado o transformado acústicamente hasta que el oyente **deja de identificarlo como un sonido bucal/nasal humano**, las valoraciones de ira, asco y activación fisiológica caen drásticamente, aunque la energía acústica total permanezca presente.
  - Por el contrario, intentar simplemente "distraer" al paciente añadiendo música encima mientras los transitorios del detonante siguen siendo identificables **no apaga la respuesta fisiológica**.

### 2.3. Comorbilidades críticas para el diseño de seguridad de la app
Siguiendo el modelo neurofisiológico de **Jastreboff & Jastreboff (2001, 2014, 2023)** y los estudios clínicos de **Westcott et al. (2006, 2013)**:
1. **Hiperacusia comórbida**: frecuente en pacientes con misofonía severa; implica umbral de malestar por sonoridad (LDL, *Loudness Discomfort Level*) reducido a `65–80 dB SPL` (frente a `95–105 dB SPL` en normooyentes). Exige un **techo de salida configurable y estricto** sin compresión agresiva que infle el ruido de fondo.
2. **Síndrome Tónico del Tensor del Tímpano (TTTS) y Shock Acústico**: contracción refleja o mioclonía involuntaria del músculo tensor del tímpano en el oído medio desencadenada por **transitorios agudos inesperados** o por la simple ansiedad anticipatoria ante un clic inminente, provocando sensación de taponamiento, dolor sordo, aleteo timpánico (*fluttering*) o acúfenos. Esto obliga a Misoff a **eliminar cualquier clic de conmutación interno** y limitar la pendiente de subida (`slew-rate` acústico) de impulsos repentinos.

---

## 3. Evidencia Empírica de Pacientes en Internet: Qué Funciona y Por Qué Fracasan las Soluciones Actuales

El análisis transversal de discusiones extensas de pacientes (`r/misophonia`, foros de soporte clínico, comparativas de usuarios de tapones y auriculares ANC, y quejas sobre producción audiovisual moderna) revela patrones técnicos muy consistentes que raramente aparecen en artículos teóricos:

### 3.1. La crisis del audio moderno en YouTube, Podcasts, Streams y K-pop / Mukbangs
- **El fenómeno del *Close-Mic + Loudness Normalization***:
  - Creadores de contenido, podcasters e *idols* en emisiones en directo (como vídeos informales comiendo o charlando cerca del micrófono, p. ej. contenidos estilo VLive / YouTube de integrantes de TWICE) utilizan micrófonos de condensador de respuesta extendida hasta `18–20 kHz` a corta distancia, seguidos de compresores/limitadores de broadcast.
  - Cuando la persona deja de hablar durante medio segundo para masticar, tragar o abrir los labios antes de la siguiente frase, **el compresor automático sube la ganancia entre `+8 dB` y `+18 dB`**, proyectando micro-chasquidos de saliva (*mouth clicks*), sorbos y crujidos directamente dentro del oído del espectador con intimidad hiper-realista ("efecto ASMR involuntario").
  - Miles de pacientes reportan tener que abandonar podcasts, canales educativos, entrevistas o vídeos de sus artistas favoritos únicamente por estos sonidos húmedos intercalados con la voz.

### 3.2. Limitaciones reales de los productos físicos existentes según los usuarios

| Solución actual | Qué valoran los pacientes | Por qué fracasa o genera rechazo a largo plazo |
| :--- | :--- | :--- |
| **Tapones pasivos filtrados** (*Loop Engage / Experience / Quiet*) | Atenúan entre `16 y 26 dB` globales; útiles en transporte o cafeterías ruidosas. | **Efecto de oclusión severo (`125–500 Hz`)**: al sellar el canal, la propia voz, respiración, latido y masticación del usuario retumban dentro de su cabeza (`+10 a +15 dB` por vía ósea), impidiendo comer en compañía con ellos puestos. Además apagan la nitidez de conversaciones suaves. |
| **Guías de onda abiertas** (*Flare Calmer*) | No ocluyen el canal; reducen levemente la resonancia aguda (`2.5–4.5 kHz`). | Consenso mayoritario en la comunidad: **insuficientes frente a masticación húmeda, sorbos, chicle o crujidos**; el detonante sigue reconociéndose intacto. |
| **Auriculares ANC** (*AirPods Pro/Max, Sony WH-1000XM, Bose*) | Excelentes contra ruido estacionario grave (motores, ventilación `< 800 Hz`). | **El ANC físico es lento frente a transitorios agudos (`> 1.5 kHz`)**: cancela el ruido ambiente grave de la habitación y, paradójicamente, **deja más expuestos y nítidos los clics agudos cercanos** (teclados, chasquidos, cubiertos) si no se reproduce ruido encima. |
| **Generadores de ruido blanco / rosa / marrón** | Enmascaran detonantes débiles en oficinas o dormitorios. | **Fatiga auditiva y agotamiento mental** tras 1–3 horas; degradan la comprensión del habla; provocan **hipersensibilización de rebote** al apagarlos. |
| **Puertas de ruido (*Noise Gates*) o muteo automático** | Eliminan sonidos en silencios puros si el umbral está alto. | **Ansiedad anticipatoria y "pumping"**: el corte brusco de la cola de ambiente alerta al cerebro de que acaba de ocurrir un detonante; además, cuando alguien habla *mientras* mastica o hay música de fondo, la puerta permanece abierta y el detonante pasa íntegro. |

### 3.3. Requisitos psicológicos reportados por pacientes para una herramienta ideal
1. **"No quiero sentir vacíos ni silencios raros"**: el fondo de la habitación, la música suave de un vídeo y la respiración natural del habla deben mantener continuidad fluida.
2. **"El primer milisegundo del chasquido es el que duele"**: si el filtro tarda `15–30 ms` en reaccionar, el impacto agudo inicial ya disparó la amígdala y la ínsula.
3. **"Necesito entender cada palabra y cada risa sin esfuerzo"**: si la voz suena "bajo el agua", robótica o sin consonantes (`/s/`, `/t/`, `/k/`), el esfuerzo cognitivo de escucha genera estrés adicional.
4. **"Cada persona tiene su talón de Aquiles"**: unos no soportan lo húmedo (*wet mouth*), otros los crujidos secos, otros sorber la nariz (*sniffling*), otros teclados mecánicos y otros los bajos/pisadas del vecino.

---

## 4. Atlas Acústico en Hercios (Hz) y Milisegundos (ms): Detonantes de Misofonía

A continuación se sistematizan los parámetros físicos medidos en literatura de acústica alimentaria (Vickers, 1984; Duizer, 2001; Zampini & Spence, 2004), restauración forense/vocal de audio y análisis espectral de estímulos misofónicos (Enzler et al., 2021; Hansen et al., 2024):

### 4.1. Tabla maestra de caracterización espectral y temporal de detonantes

| Categoría / Detonante | Banda Primaria Aversiva (Hz) | Banda Secundaria / Cuerpo (Hz) | Duración del Evento (ms) | Modulación / Ritmo (Hz) | Factor de Cresta / Curtosis | Rasgo Diferencial Clave (DSP) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Chasquidos de saliva (*Saliva / Mouth Clicks*)** | **`2 500 – 9 500 Hz`** (cola hasta `14 kHz`) | `800 – 2 500 Hz` | **`0.5 – 12 ms`** (sub-picos `0.4–2 ms`) | Esporádico o pre-fonatorio | Muy alto (`Crest > 12 dB`, $\kappa > 10$) | Trazo vertical de banda ancha en espectrograma; sin estructura armónica ($F_0$ ausente); a menudo `80–250 ms` antes de una vocal. |
| **2. Apertura labial húmeda (*Lip Smack*)** | **`1 800 – 8 000 Hz`** | **`250 – 1 500 Hz`** (succión cavitaria) | `8 – 35 ms` | `0.8 – 2.5 Hz` | Alto (`Crest 9–15 dB`) | Barrido rápido ascendente de formante bucal + estallido de menisco líquido en agudos. |
| **3. Masticación húmeda (*Wet Chewing / Chicle*)** | **`1 500 – 7 500 Hz`** | `150 – 1 200 Hz` (oclusión molar/tejido) | Ráfagas de `60 – 220 ms` | Macro: **`0.9 – 2.2 Hz`**; Rugosidad: **`15 – 90 Hz`** | Medio-alto con racimos de micro-clics | Tren periódico mandibular (~1.5 Hz) de ruido no armónico con alta planitud espectral (`1.2–8 kHz`) y micro-impulsos viscosos. |
| **4. Alimentos *Crunchy* (zanahoria, nueces, manzana)** | **`1 000 – 2 800 Hz`** (pico **`1.25 – 2.0 kHz`**) | `300 – 1 000 Hz` | `40 – 180 ms` por mordisco | Macro: `1.0 – 2.0 Hz`; Micro-fracturas: `20 – 120 Hz` | Alto ($\kappa > 6$) | Colapso estructural denso en medios-altos (`1.25–2.5 kHz`); baja periodicidad glotal (`HNR < 2 dB`). |
| **5. Alimentos *Crispy* (patatas chips, snacks secos)** | **`4 500 – 14 000 Hz`** (pico **`5.0 – 9.0 kHz`**) | `1 500 – 4 500 Hz` | `30 – 160 ms` (decenas de micro-snaps `< 2 ms`) | Rugosidad densa **`30 – 200 Hz`** | Extremo en banda alta ($\kappa > 12$) | Avalancha estocástica de fracturas frágiles de alta frecuencia; `SFM > 0.50` en `2–12 kHz`. |
| **6. Sorbos / Succión líquida (*Slurping / Sipping*)** | **`1 200 – 6 500 Hz`** | `500 – 1 200 Hz` | `150 – 900 ms` | Fluctuación caótica `8 – 45 Hz` | Medio con picos de burbujeo | Turbulencia bifásica aire-agua: centroide espectral deslizante + micro-estallidos de burbujas en `3–9 kHz`, sin peine armónico estable. |
| **7. Deglución audible (*Hard Swallowing*)** | **`1 000 – 4 000 Hz`** (clic epiglótico) | **`80 – 450 Hz`** (pulso muscular faríngeo) | `60 – 180 ms` | Aislado (`0.1 – 0.3 Hz`) | Medio | Pulso grave amortiguado seguido a `15–40 ms` de un transitorio húmedo medio-agudo. |
| **8. Sorber nariz (*Sniffling*)** | **`1 200 – 5 500 Hz`** (fricción nasal húmeda) | **`125 – 600 Hz`** (resonancia nasal) | `120 – 450 ms` | Repetitivo cada `3 – 15 s` | Bajo-medio (ruido turbulento) | Ruido de banda ancha no sonoro (`HNR < 0 dB`) con envolvente de rampa rápida (`20–40 ms`) y meseta turbulenta. |
| **9. Respiración pesada / silbante (*Heavy Breathing*)** | `800 – 3 800 Hz` (silbido nasal/oral) | **`100 – 350 Hz`** (vía aérea) | `400 – 1 400 ms` | Ciclo respiratorio `0.2 – 0.4 Hz` | Bajo (estacionario lento) | Ruido coloreado suave sin $F_0$ vocal; a veces componente tonal estrecha (*wheeze* `1.5–3 kHz`) sin armónicos enteros. |
| **10. Carraspeo (*Throat Clearing*)** | **`800 – 4 200 Hz`** | **`90 – 350 Hz`** | `180 – 600 ms` | Rugosidad intensa **`25 – 85 Hz`** | Medio-alto | Pulsos glotales irregulares (*jitter/shimmer* extremos) que excitan exactamente el máximo de rugosidad psicoacústica humana (~`70 Hz`). |
| **11. Teclado mecánico / Ratón / Bolígrafo / Uñas** | **`2 200 – 11 000 Hz`** (pico **`3.5 – 7.5 kHz`**) | `300 – 1 200 Hz` (*bottom-out* chasis) | **`0.3 – 25 ms`** (ataque `< 1 ms`) | Tecleo `3 – 10 Hz` | Muy alto (`Crest > 14 dB`) | Transitorio seco casi instantáneo con caída exponencial rápida y cero energía armónica vocal. |
| **12. Cubiertos en plato (*Cutlery on Ceramic*)** | **`1 600 – 6 500 Hz`** | `700 – 1 600 Hz` | `30 – 350 ms` | Irregular | Alto | Picos resonantes estrechos de alta $Q$ ($Q > 25$) **inarmónicos** (sus frecuencias no guardan relación entera $n \cdot f_0$). |
| **13. Bolsas / Envoltorios (*Plastic Crinkling*)** | **`2 500 – 16 000 Hz`** | `1 000 – 2 500 Hz` | Ráfagas `100 – 1 500 ms` | Rugosidad `40 – 250 Hz` | Muy alto | Nube densa de impulsos Poissonianos por encima de `2.5 kHz` con energía grave casi nula. |
| **14. Pisadas / Bajos estructurales (*Bass Thumping*)** | **`25 – 140 Hz`** (pico **`40 – 95 Hz`**) | `140 – 300 Hz` (crujido suelo) | `40 – 200 ms` | Pasos `1.4 – 2.2 Hz`; Beat `1.8 – 2.4 Hz` | Medio-alto en sub-graves | Energía concentrada `< 150 Hz` con caída `> 18 dB/oct` hacia medios; requiere perfil específico opcional para no restar cuerpo a música/cine. |

### 4.2. Por qué la banda `2.0 kHz – 8.5 kHz` es biológicamente crítica
Según las curvas isofónicas normalizadas **ISO 226:2023**, el canal auditivo externo humano actúa como un resonador de cuarto de onda con ganancia acústica natural de **`+10 a +15 dB` entre `2.5 kHz` y `4.5 kHz`**. Justo en esa ventana residen el estallido de menisco de saliva, el chasquido labial, el clic de interruptores mecánicos y el choque de cubiertos. Por ello, una atenuación selectiva y rápida de **`10 a 18 dB` centrada en `2.0 – 10.0 kHz`** durante el evento detonante reduce la sonoridad percibida (*loudness* en sones) y la nitidez (*sharpness* en acums, Fastl & Zwicker, 2007) más de un **60–75%** sin tocar la calidez fundamental del entorno (`< 400 Hz`).

---

## 5. Atlas Acústico de Preservación: Habla, Fonética Multilingüe (Coreano/Inglés/Español), Risa, Canto y Música

Para cumplir la meta de que **"todos los demás sonidos se escuchen a la perfección"** (incluyendo casos exigentes como vídeos de cantantes de TWICE hablando en coreano/inglés/japonés, riendo y cantando), el motor debe conocer con precisión quirúrgica dónde vive la información vocal y musical:

### 5.1. Frecuencia fundamental ($f_0$) y estructura armónica
- **Voz masculina hablada**: $f_0 \in [80, 165]\text{ Hz}$, armónicos $n \cdot f_0$ espaciados cada `80–165 Hz`.
- **Voz femenina hablada (coreano / inglés / español)**:
  - Conversación neutra: $f_0 \in [175, 270]\text{ Hz}$.
  - Habla expresiva, énfasis emocional o registros agudos habituales en entretenimiento coreano: $f_0 \in [270, 460]\text{ Hz}$.
- **Risa femenina y exclamaciones espontáneas**:
  - Compuesta por trenes de vocalizaciones breves (`60–180 ms` repetidas a `4–6 Hz`, p. ej. *"ha-ha-ha"*).
  - **$f_0$ alcanza habitualmente `300 Hz – 650 Hz`** (con picos puntuales de hasta `750 Hz`).
  - *Implicación crítica para Misoff*: cualquier detector de *voicing* que corte en `300 Hz` o `500 Hz` clasificará erróneamente una risa femenina aguda como "ráfaga no sonora de alta frecuencia" y podría atenuarla. **El detector de periodicidad de Misoff debe cubrir `70 Hz – 800 Hz`.**
- **Canto femenino pop / K-pop**:
  - Rango habitual de pecho/mix/cabeza: `A3 (220 Hz)` hasta `C6 (1046 Hz)`, con vibrato periódico de `4.5 – 6.5 Hz` y serie armónica limpia hasta `12–16 kHz`.

### 5.2. Formantes vocálicos e inteligibilidad ($F_1, F_2, F_3, F_4$)
En voces femeninas (tracto vocal ~15–20% más corto que el masculino):
- **$F_1$ (apertura mandibular)**: **`380 Hz – 980 Hz`** (vocales cerradas `/i, u, ɨ/` cerca de `380–450 Hz`; abierta `/a/` hasta `850–980 Hz`).
- **$F_2$ (posición anteroposterior lingual — núcleo de la inteligibilidad verbal)**: **`1 100 Hz – 2 950 Hz`** (`/u/` redondeada coreana baja a `~950–1150 Hz`; `/i/` anterior sube a `2700–2950 Hz`).
- **$F_3$ (timbre individual / identidad del hablante)**: **`2 700 Hz – 3 850 Hz`**.
- **$F_4$ y *Singer's / Speaker's Brilliance***: **`3 800 Hz – 5 200 Hz`**.

Según el índice clásico de articulación (**ANSI S3.5 / Speech Intelligibility Index, SII**), más del **75% de la inteligibilidad del habla** reside entre **`500 Hz` y `4 000 Hz`**, con máximo peso alrededor de **`1 600 – 2 500 Hz`**. Proteger los picos formánticos armónicos en `350 – 4 000 Hz` garantiza comprensión verbal cristalina incluso cuando se atenúan ruidos de comida simultáneos.

### 5.3. Particularidades fonéticas del coreano, inglés y español frente a detonantes
1. **Contraste triple de oclusivas en coreano (Lenis `/p, t, k/`, Fortis `/p*, t*, k*/`, Aspiradas `/pʰ, tʰ, kʰ/`)**:
   - Las oclusivas *fortis* (`/t*, k*/`) presentan una liberación glotal tensa y muy nítida (`VOT = 5–15 ms`) con un pico de explosión agudo pero **inmediatamente soldado (`< 15 ms`) a una vocal de alta energía armónica**.
   - Las oclusivas *aspiradas* (`/tʰ, kʰ/`) generan `50–90 ms` de aspiración turbulenta en `1.5–7 kHz` antes del inicio del voicing de la vocal siguiente.
2. **Sibilantes (`/s/`, fortis coreana `/s*/`, inglesa `/ʃ/`, africadas `/tɕ, tʃ/`)**:
   - `/s/` y `/s*/` femenina: energía fricativa continua (`50–140 ms`) centrada en **`4 500 – 9 500 Hz`** (en mujeres el centroide espectral de `/s/` suele superar `6 000 – 7 500 Hz`).
   - `/ʃ/` y `/tɕ/` (como en coreano `ㅈ / ㅊ`): energía más baja, **`2 400 – 5 500 Hz`**.

---

## 6. El Problema de Separación Quirúrgica: Cómo Distinguir Consonantes de Detonantes Orales

El mayor reto científico del filtrado de misofonía en tiempo real es que **los chasquidos húmedos, los crujidos y las consonantes oclusivas/fricativas (`/t/`, `/k/`, `/s/`, `/tʃ/`) comparten la banda `1.5 kHz – 10 kHz`**. Una ecualización estática o un *de-esser* simple apaga las consonantes y vuelve la voz gangosa ("lisp effect").

La separación limpia sin artefactos se logra explotando **cinco invariantes físico-fonéticas ortogonales**:

| Dimensión Física | Consonante del Habla (`/t/`, `/k/`, `/s/`, `/tʃ/`) | Detonante Misofónico (Clic de saliva, masticación, crujido) | Discriminador Algorítmico Causal |
| :--- | :--- | :--- | :--- |
| **1. Micro-estructura temporal (`0.3 – 5 ms`)** | Oclusiva: **1 único frente de subida** (`2–5 ms`) + cola suave de aspiración. Fricativa `/s/`: ruido Gaussiano estacionario (`Crest < 3.2`). | Saliva/Crispy: **trenes multifractura** de micro-impulsos ultra-estrechos (`0.4–2.0 ms`, `Crest > 4.5–8.0`, curtosis sub-bloque alta). | Ratio `Peak_0.5ms / RMS_8ms` en paso-alto `> 2 kHz` + contador de micro-picos por ventana de `25 ms`. |
| **2. Perfil espectral vertical (`1.2–4 kHz` vs `4.5–10 kHz`)** | `/s/` tiene pendiente positiva pronunciada (`E[4.5–10k] >> E[1.2–3.5k]`). `/k/` tiene un único *locus* estrecho ligado a $F_2$. | Chasquido húmedo y crujido llenan **simultáneamente** `1.2–4.0 kHz` y `4.0–11 kHz` (trazo vertical plano, `SFM > 0.45`). | Planitud espectral conjunta `1.2–10 kHz` ponderada por balance inter-banda `E[1.2–3.8k] / E[4.2–9.5k]`. |
| **3. Anclaje silábico-prosódico** | Anclada a una vocal sonora antes o después en `< 75 ms` (coarticulación formántica continua). | Ocurre en pausas inter-frase (`> 100 ms` sin $F_0$), o sigue una cadencia mandibular independiente (`0.9–2.2 Hz`) desacoplada de la sílaba. | Envolvente causal `speech_context` + coherencia de trayectoria formántica. |
| **4. Rugosidad de modulación (`15 – 120 Hz`)** | Envolvente de `/s/` o `/ʃ/` es un arco suave unimodal (`10–25 ms` subida/bajada). | Masticación, crujido y carraspeo modulan violentamente la amplitud entre **`20 y 140 Hz`**. | Energía del filtro de modulación de envolvente HF en banda `20–120 Hz`. |
| **5. Coexistencia Voz + Comida simultánea** | Los armónicos vocales forman crestas estrechas en múltiplos exactos $k \cdot f_0$ hasta `4.5 kHz`; el ruido de masticación rellena los **valles inter-armónicos** y la banda `> 3.5 kHz`. | Energía inarmónica difusa e impulsiva entre los dientes del peine vocal. | **Máscara de peine armónico (*Harmonic Comb Shield*)**: protege bins $k \approx n \cdot f_0$ y atenúa selectivamente los valles inter-armónicos + impulsos HF. |

---

## 7. Auditoría Técnica de Misoff v0.1 y Brechas Identificadas (Gap Analysis)

Al contrastar el motor actual (`crates/misoff-core`) con la evidencia científica y acústica anterior, se identifican **6 fortalezas sólidas** que deben conservarse y **6 oportunidades de mejora de alto impacto**:

### 7.1. Fortalezas arquitectónicas actuales a conservar
1. `#![forbid(unsafe_code)]` y **cero asignaciones de memoria** en `MisoffEngine::process_interleaved`.
2. Reconstrucción perfecta `w[n]^2 + w[n+128]^2 = 1.0` (`< -100 dB` de error en reposo: transparencia total cuando no hay detonantes).
3. Coste computacional ultra-bajo (`RTF = 0.00297`, `0.30%` de 1 núcleo CPU, `6–9 µs` por hop).
4. Enlace estéreo coherente (*stereo-linked gains*) que evita bamboleo de imagen espacial.
5. Política estricta de **no-muteo** mediante `naturalness_floor` y cadena obligatoria `HearingSafetyChain` (`<= 0 dB` ganancia, DC blocker `20 Hz`, sanitizador `NaN/Inf`, limitador `-1.0 dBFS`, guardia anti-acople).
6. Interfaz enchufable `TriggerEstimator` lista para inferencia híbrida DSP + red neuronal causal.

### 7.2. Brechas técnicas de Misoff v0.1 a resolver en la siguiente iteración

| # | Componente actual en v0.1 | Limitación física / psicoacústica detectada | Solución rigurosa propuesta |
| :--- | :--- | :--- | :--- |
| **B1** | Ventana simétrica `FFT = 256` (`Δf = 187.5 Hz` a `48 kHz`) en `erb.rs` | `187.5 Hz` por bin es grueso por debajo de `2 kHz`: un solo bin mezcla armónicos de voz con resonancias húmedas bucales (`300–1500 Hz`) y limita la finura del peine armónico. | **WOLA Asimétrica `N = 512`, `Hop = 128`** (Mauler & Martin, 2007): análisis causal de `512` muestras (`Δf = 93.75 Hz`, doble nitidez espectral) + síntesis corta sobre las `256` muestras recientes -> **misma latencia exacta (`5.33 ms`) con el doble de resolución en Hz**. |
| **B2** | Búsqueda de pitch en `75 – 500 Hz` (`features.rs`) | Las risas femeninas agudas (`300–650 Hz`) y el canto pop/K-pop (`500–1000 Hz`) superan `500 Hz`, perdiendo protección vocal parcial. | Extender estimación de pitch/armonicidad a **`70 – 800 Hz`** combinando autocorrelación + *Harmonic Comb Score* en el espectro de `512` puntos. |
| **B3** | `24` bandas ERB desde `80 Hz` (`erb.rs`) y piso fijo `< 350 Hz` (`profile.rs`) | Buena cobertura general, pero poca granularidad entre `1.2–4.0 kHz` (donde chocan formantes $F_2/F_3$ con *crunchy food* `1.25–2.5 kHz`) y sin opción para detonantes graves estructurales (`25–140 Hz`). | Subir a **`32` bandas ERB** (`30 Hz – 20 kHz`) y añadir los perfiles `VoiceCloseMic` (podcasts/YouTube/streams) y `SubBassImpact` (pisadas/bajos `25–150 Hz`). |
| **B4** | Suavizador HF reactivo en `suppressor.rs` | Atenúa rápido (`0.3 ms`), pero las primeras `10–20` muestras (`0.2–0.4 ms`) de un clic de saliva en silencio absoluto aún pueden filtrarse parcialmente. | **Pre-detección gratuita intra-hop**: usar las `128` muestras entrantes en `in_ring` (antes de que salgan por `ola_buf` `128` muestras después) como **lookahead real de `2.67 ms` con `0 ms` de latencia añadida** para aplicar envolvente anticipada al clic desde la muestra `0`. |
| **B5** | Solo atenuación multiplicativa en pausas silenciosas | Según Savard et al. (2022), en silencio total de un podcast, un chasquido reducido `-12 dB` puede seguir reconociéndose como saliva si no hay ningún fondo acústico. | **Separación Transitorio/Estacionario causal** + opción configurable de **Micro-Velo Cálido Adaptativo (*Adaptive Velvet Comfort*)**: inyección opcional ultra-sutil (`-48 a -40 dBFS`, ruido marrón/rosa filtrado `180–2200 Hz`) *solo durante los milisegundos del transitorio atenuado* para borrar la identidad húmeda sin ruido continuo. |
| **B6** | `MisoffNetV1` (`30 -> 32 -> 25` RNN simple sin pesos entrenados aún) | Topología funcional como prueba de concepto, pero sin pipeline de entrenamiento GPU ni separación explícita de máscaras `trigger` vs `speech`. | **`MisoffNetV2` (`44 -> 64 -> Grouped-GRU/TCN -> 32 ERB gains`)** + suite `training/` en PyTorch para entrenar en GPU con FOAMS + habla coreana/inglesa/española + pérdida asimétrica sin muteo. |

---

## 8. Arquitectura DSP de Próxima Generación (Misoff v0.2 / v1.0)

### 8.1. Ventana WOLA Asimétrica de Reconstrucción Exacta (`N = 512`, `M = 128`, Latencia = `256` muestras = `5.33 ms`)

Siguiendo a **Mauler & Martin (2007)** y **Schröter et al. (DeepFilterNet, 2022)**, para un tamaño de FFT $N = 512$, salto $H = 128$ y cola de síntesis efectiva $2H = 256$:

- **Ventana de análisis asimétrica $w_a[n]$** ($n \in [0, 511]$):
  - Para $n \in [0, 255]$ (historia causal pura, cero latencia): rampa suave de subida senoidal/Hann de longitud `384`:
    $$w_a[n] = \sin\left(\frac{\pi (n + 0.5)}{2 \cdot 384}\right), \quad 0 \le n < 384$$
  - Para $n \in [384, 511]$ (región de solapamiento activo de `128` muestras): caída rápida coincidente con el cuarto de ciclo final:
    $$w_a[n] = \sin\left(\frac{\pi (n - 384 + 128 + 0.5)}{256}\right) = \cos\left(\frac{\pi (n - 384 + 0.5)}{256}\right), \quad 384 \le n < 512$$
- **Ventana de síntesis $w_s[n]$** ($n \in [0, 511]$):
  - $w_s[n] = 0$ para $0 \le n < 256$ (descarta la mitad antigua usada solo para ganar resolución espectral).
  - Para $256 \le n < 384$:
    $$w_s[n] = \frac{\sin^2\left(\frac{\pi (n - 256 + 0.5)}{256}\right)}{w_a[n]}$$
  - Para $384 \le n < 512$:
    $$w_s[n] = \cos\left(\frac{\pi (n - 384 + 0.5)}{256}\right)$$

**Propiedad matemática**: para todo $m \in [0, 127]$:
$$w_a[256 + m]\,w_s[256 + m] + w_a[384 + m]\,w_s[384 + m] = \sin^2\left(\frac{\pi(m+0.5)}{256}\right) + \cos^2\left(\frac{\pi(m+0.5)}{256}\right) \equiv 1.0$$

Resultado:
- **Reconstrucción perfecta idéntica a `1.0`** en reposo.
- **Misma latencia algorítmica exacta** (`256` muestras = `5.33 ms`, o `128` muestras = `2.67 ms` con `H = 64`).
- **Doble resolución en frecuencia (`93.75 Hz`/bin)** para distinguir armónicos vocales de resonancias húmedas y acoples.

### 8.2. Separación Causal Transitorio / Tonal / Ruido en el Espectro

Inspirado en la descomposición armónico-percusiva (**Fitzgerald, 2010**) adaptada de forma 100% causal:
- Sea $P[t, k] = |X[t, k]|^2$ el espectrograma de potencia actual.
- **Componente Armónica/Tonal $H[t, k]$**: media/mediana temporal causal corta (`3` hops = `8 ms`) donde además $P[t, k]$ supera a sus vecinos espectrales $k \pm 2$:
  $$T_{\text{tonal}}[t, k] = \text{clamp}\left(\frac{\bar{P}_{\text{time}}[t, k]}{\frac{1}{2}(P[t, k-2] + P[t, k+2]) + \epsilon} - 1.5,\ 0,\ 1\right)$$
- **Componente Impulsiva/Transitoria $I[t, k]$**: exceso vertical instantáneo respecto al piso temporal causal de `25 ms` que ocurre simultáneamente en al menos `40%` de las bandas entre `1.8 kHz` y `10 kHz`:
  $$I[t, k] = \max\left(0,\ \sqrt{P[t, k]} - 1.45\,\bar{M}_{\text{slow}}[t, k]\right)$$

Al atenuar selectivamente la energía asociada a $I[t, k]$ en `1.8 – 12 kHz` mientras se protege $T_{\text{tonal}}[t, k]$ en `80 – 5 000 Hz`, un chasquido que ocurre *exactamente encima* de una vocal cantada o hablada pierde el "clic" viscoso dejando intacto el armónico de la cantante.

### 8.3. Pre-detección sin Latencia Extra (Zero-Cost `2.67 ms` Lookahead)
En `MisoffEngine`, las muestras entran primero a `in_ring` (`128` muestras) y la síntesis WOLA introduce `128` muestras adicionales antes de salir al DAC. Analizando la derivada segunda de alta frecuencia (`> 2.2 kHz`) directamente sobre `in_ring` antes de emitir el bloque actual de `ola_buf`, el atenuador de micro-transitorios dispone de **`2.67 ms` de anticipación real gratuita**, permitiendo iniciar una rampa suave de `0.4 ms` *antes* del pico del clic de saliva, logrando **cero fuga del transitorio inicial** y **cero clics por escalón de ganancia**.

### 8.4. Mapa expandido de `6` Perfiles Clínicos No-Excluyentes

1. **`EatingMouth` (Boca y Masticación — Uso general y vídeos/comidas)**:
   - Foco: `1.2 – 12 kHz` (impulsos húmedos + rugosidad `15–120 Hz` + ritmo `0.9–2.5 Hz`).
   - Escudo vocal máximo en `80 – 3 800 Hz` (`70 – 800 Hz` $f_0$).
2. **`VoiceCloseMic` (Podcasts, YouTube, Streams y K-pop / Mukbangs)**:
   - Foco quirúrgico en *mouth clicks* pre-fonatorios (`2.2 – 14 kHz`, `< 15 ms`), tragos en pausas y exceso de sibilancia áspera (`6.5 – 10 kHz`), con preservación ultra-transparente de música y timbre vocal (`< 0.1 dB` desviación fuera de clics).
3. **`BreathingSniff` (Respiración, Sorbos y Carraspeo)**:
   - Foco: flujo turbulento no sonoro `450 Hz – 6.0 kHz` (`120–900 ms`) y rugosidad faríngea de `25–85 Hz` (carraspeo).
4. **`ClicksTapping` (Teclado Mecánico, Ratón, Bolígrafo, Cubiertos y Envoltorios)**:
   - Foco: ataque ultra-rápido (`< 1 ms`) en `2.0 – 14 kHz` + amortiguación de resonancias inarmónicas de alta $Q$ (`1.6 – 6.5 kHz`, cubiertos/platos).
5. **`SubBassImpact` (Pisadas, Golpes Amortiguados y Bajos Vecinos)**:
   - Foco opcional dedicado en **`25 – 145 Hz`** para transitorios graves no armónicos repetitivos (`1.2 – 2.5 Hz`), desactivado por defecto en los demás perfiles para no restar graves a música o cine.
6. **`Balanced` (Universal Todo el Día)**:
   - Combinación suave de `EatingMouth` + `ClicksTapping` + `BreathingSniff` calibrada para modo transparencia continuo sin fatiga.

---

## 9. Diseño del Micro-Modelo Neuronal Causal (`MisoffNetV2`): Dataset, Pérdida Psicoacústica e Inferencia

### 9.1. Requisitos estrictos de tiempo real
- **Latencia adicional**: **`0.00 ms`** (opera estrictamente sobre el vector de características causal del hop actual de `2.67 ms`).
- **Tamaño de pesos**: `65 000 – 110 000` parámetros (`~110 KB` en `int8/f16` o `~380 KB` en `f32`), residente por completo en caché L2 de cualquier CPU x86/ARM o DSP móvil.
- **Coste por hop (`2.67 ms`)**: `< 120 000` MACs $\approx$ `45 MFLOPS/s` (`< 0.2%` de un núcleo de escritorio o `< 1.5%` de un núcleo móvil eficiente Cortex-A55).
- **Inferencia en `misoff-core`**: Rust puro `#![forbid(unsafe_code)]`, arrays estáticos en pila/struct, cero heap allocations, cero dependencias de ONNX/PyTorch/Python en producción.

### 9.2. Topología de `MisoffNetV2`
1. **Vector de entrada ($D_{\text{in}} = 44$)**:
   - `32` energías log-ERB normalizadas causalmente ($\mu, \sigma$ exponenciales con $\tau = 1.5\text{ s}$).
   - `6` derivadas espectrales agrupadas ($\Delta E$ en sub-graves, graves-voz, medios-formantes, crunch `1.2–2.8k`, wet-click `2.8–8.5k`, aire `8.5–20k`).
   - `6` descriptores psicoacústicos causales: `voicing_70_800`, `pitch_period_norm`, `subframe_impulse_crest`, `mod_roughness_20_120`, `spectral_flatness_1k_10k`, `harmonic_comb_ratio`.
2. **Capas ocultas causales**:
   - `Linear(44 -> 64) + LayerNorm + SiLU`
   - `CausalConv1D(64 -> 64, kernel=3, dilation=1) + SiLU` (contexto inmediato `8 ms` para distinguir explosión de `/t, k/` frente a clic salival multifractura)
   - `GroupedGRU(64 -> 64, groups=2)` (memoria recurrente continua para capturar cadencia masticatoria `0.9–2.2 Hz` y contexto silábico sin ventana larga)
   - `GroupedGRU(64 -> 64, groups=2)`
3. **Cabezas de salida ($D_{\text{out}} = 34$)**:
   - `band_trigger_prob[32]` $\in (0, 1)$ (activación `sigmoid`): probabilidad de energía misofónica aversiva en cada banda ERB.
   - `speech_shield_prob` $\in (0, 1)$: confianza de presencia vocal/musical a proteger.
   - `transient_sting_prob` $\in (0, 1)$: control directo del suavizador sub-milisegundo en dominio temporal.

### 9.3. Construcción del Dataset de Entrenamiento (0 Exposición Humana)
Todo el entrenamiento se ejecuta sintética y programáticamente en GPU (p. ej. RTX 4070 Ti SUPER) mezclando bancos públicos etiquetados:
- **Corpus positivos a preservar intactos ($y_{\text{clean}}$)**:
  - Habla coreana (femenina y masculina conversacional): *Zeroth-Korean* (OpenSLR SLR40), *KsponSpeech* / * Common Voice Korean*.
  - Habla inglesa y española: *DNS-Challenge Clean Speech*, *LibriSpeech*, *Common Voice ES/EN*.
  - Canto, risas y expresiones vocales no verbales: *VocalSet* (canto multipitch), *VocalSound* (risas, suspiros suaves, exclamaciones vocales) y *MUSDB18-HQ* (música instrumental y vocal).
- **Corpus de detonantes misofónicos ($d_{\text{trig}}$)**:
  - **FOAMS (*Free Open-Access Misophonia Stimuli*, Hansen et al., 2024)**: banco estandarizado y validado específicamente para investigación en misofonía.
  - Subconjuntos filtrados de **FSD50K**, **AudioSet** y **ESC-50**: etiquetas `Chewing, mastication`, `Crunch`, `Lip smack`, `Slurp`, `Sniff`, `Throat clearing`, `Computer keyboard`, `Click`, `Cutlery, silverware`, `Crushing / Plastic crinkle`.
- **Simulación de cadena de captura realista (*Data Augmentation*)**:
  - Mezcla $x = y_{\text{clean}} + d_{\text{trig}} + n_{\text{amb}}$ con SNR de detonante entre `-8 dB` y `+20 dB`.
  - Convolución con respuestas impulsivas de sala (RIRs cortas/medias).
  - **Aumentación crítica "YouTube / Close-Mic Compressor"**: pasar el `40%` de las mezclas por un filtro de proximidad cardioide + compresor dinámico rápido (`ratio 4:1`, `release 80 ms`) para enseñar explícitamente a la red cómo suenan los *mouth clicks* inflados por compresión en vídeos reales.

### 9.4. Función de Pérdida Psicoacústica Asimétrica (Entrenamiento sin Muteo)
Un error común en redes de *denoising* es definir el objetivo como $y_{\text{target}} = y_{\text{clean}}$, lo que fuerza a la red a intentar anular a `0.0` los tramos de masticación pura, produciendo artefactos acuosos y cortes bruscos.

En Misoff, el **objetivo de entrenamiento incluye el piso de naturalidad**:
$$y_{\text{target}}(t, f) = Y_{\text{clean}}(t, f) + G_{\text{velvet}}(f) \cdot D_{\text{trig\_smooth}}(t, f)$$
donde $G_{\text{velvet}}(f)$ conserva el cuerpo grave natural (`0.85` en `< 300 Hz`) y atenúa suavemente la banda aversiva `2–12 kHz` al piso objetivo (`0.12 – 0.18`, $\approx -15\text{ a }-18\text{ dB}$) con envolvente desprovista de picos impulsivos.

La función de coste combina cuatro términos:
$$\mathcal{L} = \mathcal{L}_{\text{MR-STFT}}(\hat{y}, y_{\text{target}}) + \lambda_{\text{leak}}\,\mathcal{L}_{\text{HF-leak}} + \lambda_{\text{voice}}\,\mathcal{L}_{\text{formant-preserve}} + \lambda_{\text{smooth}}\,\mathcal{L}_{\Delta G}$$
1. $\mathcal{L}_{\text{MR-STFT}}$: pérdida espectral multi-resolución (ventanas `128, 256, 512, 1024`) en magnitud comprimida $|Y|^{0.3}$ (ley de sonoridad de Stevens).
2. $\mathcal{L}_{\text{HF-leak}}$: penalización asimétrica ($\times 4$) cuando $|\hat{Y}(t,f)| > |Y_{\text{target}}(t,f)|$ durante frames etiquetados con detonante en `2.0 – 12 kHz` (impide que se escapen micro-clics).
3. $\mathcal{L}_{\text{formant-preserve}}$: penalización asimétrica ($\times 5$) a cualquier atenuación no deseada sobre frames con voz limpia en `150 – 4 500 Hz` (garantiza degradación vocal nula).
4. $\mathcal{L}_{\Delta G}$: regularización de variación temporal suave en la ganancia de salida durante liberación (`release`), evitando *pumping*.

---

## 10. Física de Baja Latencia, Efecto Peine y Hoja de Ruta Multiplataforma / Modo Transparencia (Auriculares)

### 10.1. Límites psicofísicos del retardo en modo transparencia (Stone & Moore, 1999, 2002, 2008)
Cuando un auricular capta el sonido exterior con un micrófono y lo reproduce en el canal auditivo con un retardo total $\tau$ (ADC + buffer + DSP + DAC), ese sonido procesado se suma acústicamente dentro del oído con:
1. El sonido exterior directo que atraviesa pasivamente las almohadillas de silicona ($s_{\text{leak}}(t)$).
2. La propia voz del usuario transmitida instantáneamente por conducción ósea craneal ($s_{\text{bone}}(t)$).

La interferencia entre dos señales de amplitud comparable separadas por $\tau$ segundos crea un **filtro peine (*comb filter*)** con cancelaciones en:
$$f_m = \frac{2m + 1}{2\tau}, \quad m = 0, 1, 2, \dots \quad (\text{espaciado entre muescas } \Delta f_{\text{comb}} = \frac{1}{\tau})$$

- Si $\tau = 25\text{ ms}$: muescas cada **`40 Hz`** a lo largo de toda la banda vocal $\rightarrow$ sonido hueco, tubular/metálico y fuerte incomodidad al hablar.
- Si $\tau = 10\text{ ms}$: muescas cada `100 Hz` $\rightarrow$ tolerable **únicamente en auriculares cerrados (in-ear sellados con ANC)** donde el aislamiento pasivo $> 20\text{ dB}$ en medios/agudos evita que $s_{\text{leak}}$ compita en amplitud con la señal procesada.
- Si $\tau \le 5\text{ ms}$ (idealmente **`1.5 – 4.5 ms`**): umbral aceptable incluso en acoplamientos semi-abiertos o ventilados (Stone & Moore, 2008).

### 10.2. Presupuesto real de latencia y arquitectura óptima por plataforma

| Plataforma / Escenario | Ruta de Audio Óptima | Tamaño Hop / Quantum | Latencia Algorítmica DSP | Latencia Total Estimada (E2E) | Idoneidad |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Linux Escritorio (Vídeos / Apps)** | Módulo nativo **`libpipewire-0.3` (`pw_filter`)** (sustituyendo o complementando `libpulse-simple`) | `64` o `128` frames @ `48 kHz` | `2.67 – 5.33 ms` | **`5.3 – 10.6 ms`** (auricular cableado/USB) | Sincronía labial perfecta; cero configuración manual. |
| **Windows 10/11 (Vídeos / Apps)** | **WASAPI `IAudioClient3` Low-Latency** + **Process Loopback API** (captura directa sin drivers virtuales externos) | `128` frames @ `48 kHz` | `5.33 ms` | **`10 – 16 ms`** | Funciona de serie sin obligar al usuario a instalar VB-Cable. |
| **Android (Multimedia y Transparencia cableada/USB-C)** | **Oboe / AAudio (`LowLatency` + `Exclusive`)** + `AudioPlaybackCapture` (Android 10+) vía `misoff-ffi` | `64` o `96` o `128` frames @ `48 kHz` | `2.67 – 5.33 ms` | **`9 – 15 ms`** (con IEMs USB-C / jack) | Viable hoy para multimedia y primeras pruebas de passthrough cableado. |
| **iPhone / iOS (Secundaria)** | **CoreAudio `AVAudioEngine` / `AUv3`** (`.xcframework` desde `misoff-ffi`, `ioBufferDuration = 2.67 ms`) | `128` frames @ `48 kHz` | `5.33 ms` | **`8 – 13 ms`** (cableado) | Excelente para reproductor integrado y modo transparencia con auriculares con cable. |
| **Futuro Modo Transparencia TWS Inalámbrico (estilo AirPods)** | **Ejecución `#![no_std]` On-Chip en el DSP del propio auricular** (o LE Audio LC3plus ultra-low-latency como puente) | `32` o `64` muestras @ `48 kHz` en el chip del auricular | **`1.33 – 2.67 ms`** | **`2.0 – 4.2 ms`** (mic auricular $\rightarrow$ DSP interno $\rightarrow$ driver auricular) | **Solución definitiva sin efecto peine**: Bluetooth clásico A2DP/HFP (`80–250 ms`) no sirve para transparencia; el motor ligero de Misoff debe correr dentro del auricular o vía enlace `< 10 ms`. |

### 10.3. Dos funciones esenciales para el futuro Modo Transparencia todo el día
1. **Detector de Auto-Voz (*Own-Voice Protection*)**: cuando el usuario habla o come él mismo, la correlación entre energía grave de oído interno (`100–400 Hz`) y micrófono exterior sube abruptamente; atenuar ligeramente el canal grave de auto-monitoreo evita el molesto efecto de oclusión.
2. **Preservación de Alertas de Seguridad Vial (*Safety Siren / Horn Bypass*)**: en uso callejero, sirenas de emergencia (`500 – 1 800 Hz` barrido tonal continuo > `80 dB SPL`), cláxones y alarmas de incendio (`~3 000 – 3 500 Hz` patrón temporal ISO 8201 T3) poseen alta tonalidad periódica sostenida y nunca deben suprimirse (aunque se proteja el tímpano limitando su pico máximo a `<= 85 dBA`).

---

## 11. Seguridad Auditiva Nivel Médico: Normativa WHO-ITU H.870, NIOSH, Hiperacusia y TTTS

Para garantizar la meta de **"respetar todas las reglas de seguridad para un canal auditivo sano y hacer un producto extremadamente beneficioso para todos"**, la cadena `HearingSafetyChain` de Misoff debe evolucionar para cumplir cuatro estándares audiológicos:

### 11.1. Límite de Dosis Acústica Acumulada (WHO-ITU-T H.870 & NIOSH)
- **Estándar OMS / ITU-T H.870**: dosis semanal segura máxima de **`1.6 Pa²h`** (equivalente a `80 dBA` durante `40 horas/semana`, o `85 dBA` según NIOSH con tasa de intercambio de `3 dB`: cada `+3 dB` reduce a la mitad el tiempo seguro de exposición).
- **Perfil Sensible / Hiperacusia en Misoff**: techo recomendado equivalente a **`<= 75 dBA`** continuos (`0.4 Pa²h`/semana) con alertas suaves no intrusivas de descanso auditivo tras sesiones prolongadas.

### 11.2. Limitación True-Peak 4× (ITU-R BS.1770-4)
Un limitador muestra-a-muestra a `48 kHz` puede dejar escapar **picos inter-muestra (*inter-sample peaks*)** de hasta `+2.5 dB` al reconstruirse la onda analógica en el filtro paso-bajo del DAC del auricular.
- Implementar en `safety.rs` un estimador **True-Peak polifásico 4×** ligero (filtro FIR de 12 taps por fase = 48 multiplicaciones por muestra, insignificante en CPU) garantiza que el voltaje analógico real entregado al auricular jamás supere `safety_ceiling_db` (`-1.0 dBFS` por defecto, ajustable hasta `-12.0 dBFS` para pacientes con hiperacusia).

### 11.3. Protección contra Shock Acústico y TTTS (*Acoustic Slew-Rate Guard*)
De acuerdo con **ETSI EG 202 518** y **Westcott (2006)**, el trauma de shock acústico y el espasmo del tensor del tímpano en usuarios de auriculares no dependen solo del nivel máximo absoluto, sino de la **velocidad de salto de presión sonora ($\Delta L / \Delta t$)** cuando irrumpe un sonido agudo inesperado (un grito en un stream, caída de micrófono, acople o anuncio estridente):
- Si la energía en `1.0 – 8.0 kHz` salta más de **`+18 dB` en menos de `5 ms`** superando `-18 dBFS`, el guardia anti-shock amortigua instantáneamente el frente de subida limitando la pendiente inicial a una transición orgánica de `12–20 ms`, protegiendo el reflejo estapedial y el músculo tensor del tímpano (cuyo tiempo de latencia biológica fisiológica es de `25–40 ms` y no llega a tiempo por sí solo ante impulsos digitales!).

### 11.4. Garantías invariantes ya presentes y obligatorias
- **Ganancia máxima $\le 0.0\text{ dB}$** en toda banda de la ruta de supresión (imposibilidad matemática de amplificar un sonido por error del estimador).
- **Bloqueo DC a `20 Hz`** para evitar desplazamiento asimétrico de la membrana del transductor del auricular.
- **Sanitización estricta `NaN / Inf / subnormales`** antes del DAC.
- **Cancelador estrecho anti-acople (Howling Notch Guard)** obligatorio siempre que la entrada sea un micrófono físico.

---

## 12. Protocolo Clínico y Ético de Validación con Exposición Humana Mínima

El diseño experimental de Misoff prioriza **no provocar sufrimiento innecesario a ningún voluntario con misofonía**:

### 12.1. Puerta Automática Previa (95%+ del desarrollo — 0 Humanos)
Ninguna versión candidata pasa a escucha humana sin superar simultáneamente estas métricas objetivas automatizadas (`misoff bench` ampliado):
1. **Transparencia en reposo y música**: error de reconstrucción WOLA `< -90 dB`; desviación espectral en música armónica `< 0.15 dB`.
2. **Preservación de habla limpia (masculina, femenina aguda `180–450 Hz` y risa `300–650 Hz`)**:
   - `SI-SDR >= 22 dB` en tramos de voz sin detonantes.
   - Pérdida de energía en formantes vocales (`350 – 3 800 Hz`) `< 0.4 dB`.
   - Preservación de consonantes oclusivas/sibilantes aisladas: atenuación accidental `< 1.5 dB`.
3. **Alivio efectivo de detonantes**:
   - Reducción de picos impulsivos en `2.0 – 10.0 kHz` de **`10 a 18 dB`** en chasquidos húmedos y crujidos.
   - Reducción de curtosis temporal sub-banda `>= 60%` y reducción de rugosidad `15–120 Hz` `>= 50%`.
4. **Invariante de No-Muteo**:
   - Cero huecos artificiales (`0` frames consecutivos caídos a `< -65 dBFS` cuando la entrada supera `-40 dBFS`); piso orgánico continuo respetado.
5. **Seguridad auditiva**: True-Peak 4× `<= safety_ceiling_db` ante impulsos `+12 dBFS` y acoples sostenidos.

### 12.2. Fenotipado sin Audio y Micro-Sesiones Seguras con Voluntarios
1. **Perfilado previo mediante cuestionario (0 audio)**:
   - El voluntario indica sus familias de detonantes y sensibilidad general (basado en dominios de la escala **S-Five**, Vitoratou et al., 2023) para preseleccionar su perfil (`EatingMouth`, `VoiceCloseMic`, `BreathingSniff`, `ClicksTapping`, `SubBassImpact`) e intensidad inicial.
2. **Revisión técnica previa por oyente no misofónico**:
   - Un desarrollador o colaborador *sin misofonía* escucha el fragmento procesado de `15–20 s` (p. ej. clip real de integrantes de TWICE conversando, riendo y comiendo cerca del micrófono) para verificar ausencia total de clics, *pumping* o distorsión vocal.
3. **Micro-prueba controlada con el paciente voluntario (`15–20 s` máx.)**:
   - **Nunca se reproduce el clip original sin filtrar**.
   - Se inicia con el archivo ya aliviado, volumen al `40–50%` y tecla/botón de parada instantánea bajo el dedo del propio voluntario.
   - Se recogen únicamente **3 puntuaciones rápidas (`0–10`)**:
     - $M \in [0,10]$: *Malestar misofónico percibido* (objetivo: $M \le 1$, idealmente $0$).
     - $C \in [0,10]$: *Claridad de voces, consonantes y risas* (objetivo: $C \ge 9$).
     - $N \in [0,10]$: *Naturalidad / sensación de no perderse nada* (objetivo: $N \ge 8.5$).
   - Si $M = 0$ y $C \ge 9$, **la prueba termina con éxito sin repetir escuchas**.

---

## 13. Especificación Accionable de Implementación por Bloques

Esta sección estructura exactamente los cambios de código recomendados sobre el workspace actual de Misoff para ejecutarse de forma modular y verificable:

### Bloque A — Motor WOLA Asimétrico `512/128`, `32` Bandas ERB y Pitch Vocal `70–800 Hz`
- **Archivos objetivo**: `crates/misoff-core/src/erb.rs`, `crates/misoff-core/src/features.rs`, `crates/misoff-core/src/lib.rs`.
- **Cambios exactos**:
  1. Pasar a `ANALYSIS_FFT_SIZE = 512` (`Δf = 93.75 Hz`), `SYNTH_ACTIVE_LEN = 256`, `HOP_SIZE = 128` con par de ventanas asimétricas `(window_analysis[512], window_synthesis[512])` que cumplan `w_a[256+m]*w_s[256+m] + w_a[384+m]*w_s[384+m] == 1.0`, conservando `algorithmic_latency_samples() == 256` (`5.33 ms` a `48 kHz`).
  2. Expandir `NUM_ERB_BANDS` de `24` a `32` cubriendo `30 Hz – 20 000 Hz` con mayor densidad entre `1 000 Hz` y `6 000 Hz`.
  3. Ampliar `compute_voicing` en `features.rs` para cubrir **`70 Hz – 800 Hz`** (`lag_min` a `24 kHz` = `30` muestras $\rightarrow 800\text{ Hz}$; `lag_max` = `342` muestras $\rightarrow 70\text{ Hz}$) reforzado con un *Harmonic Comb Score* en los bins de `93.75 Hz`, y añadir un escenario sintético `female_laughter_high_pitch` (`320–620 Hz`) en `synth_bench.rs`.

### Bloque B — Pre-detección Intra-Hop (`2.67 ms` Lookahead Gratuito), Separación Transitorio/Tonal y Micro-Velo Opcional
- **Archivos objetivo**: `crates/misoff-core/src/features.rs`, `crates/misoff-core/src/suppressor.rs`, `crates/misoff-core/src/profile.rs`.
- **Cambios exactos**:
  1. Detectar micro-impulsos `> 2.2 kHz` directamente sobre `in_ring` (`128` muestras antes de la salida WOLA) para anticipar la envolvente de `soften_hf_transients_hop` y eliminar el escape del primer milisegundo del clic de saliva.
  2. Añadir descomposición causal `bin_transient_ratio[257]` vs `bin_tonality[257]` para que los picos armónicos vocales mantengan ganancia cercana a `1.0` incluso mientras se atenúan los valles inter-armónicos ruidosos/impulsivos.
  3. Añadir parámetro opcional `comfort_velvet_level: f32` (`0.0` por defecto = apagado; hasta `-42 dBFS` máximo) que inyecte ruido marrón/rosa cálido filtrado (`180 – 2 200 Hz`, PRNG determinista sin heap) modulado estrictamente por la envolvente de atenuación activa durante pausas sin voz.

### Bloque C — Perfiles `VoiceCloseMic` y `SubBassImpact` + Perfiles Personalizados de Usuario
- **Archivos objetivo**: `crates/misoff-core/src/profile.rs`, `crates/misoff-ffi/include/misoff.h`, `crates/misoff-cli/src/main.rs`, `crates/misoff-gui/src/main.rs`.
- **Cambios exactos**:
  1. Añadir `TriggerProfileId::VoiceCloseMic = 4` (optimizado para YouTube/podcasts/streams/TWICE: máxima sensibilidad a clics `2.5–14 kHz` de `< 15 ms` y tragos en pausa, mínima intervención en música/ambiente) y `TriggerProfileId::SubBassImpact = 5` (sensibilidad focalizada en impactos no armónicos `25–145 Hz` permitiendo piso de `-14 dB` en sub-graves).
  2. Permitir guardar/cargar presets de calibración personal en JSON (`~/.config/misoff/presets.json` en Linux / `%APPDATA%\misoff\presets.json` en Windows).

### Bloque D — Seguridad Auditiva Médica (True-Peak 4×, Anti-Shock TTTS y Dosis H.870)
- **Archivos objetivo**: `crates/misoff-core/src/safety.rs`, `crates/misoff-core/src/lib.rs`, `crates/misoff-gui/src/main.rs`.
- **Cambios exactos**:
  1. Sustituir el detector de pico simple por un estimador **True-Peak polifásico 4×** (FIR 12-tap × 4 fases).
  2. Añadir **Acoustic Slew-Rate Guard** frente a saltos `> +18 dB / 5 ms` en `1–8 kHz` para prevenir shock acústico y espasmo del tensor del tímpano.
  3. Añadir contador acumulativo ligero de exposición sonora (`dose_pct_weekly` según ITU-T H.870) visible en la pestaña *Diagnóstico y Salud* de la GUI.

### Bloque E — Pipeline `MisoffNetV2` en GPU + Backends Nativos de Latencia Mínima
- **Archivos objetivo**: `crates/misoff-core/src/estimator.rs`, nueva carpeta opcional `training/` (PyTorch offline, fuera del binario de producción), `crates/misoff-audio/src/`.
- **Cambios exactos**:
  1. Actualizar `HybridNeuralEstimator` a la arquitectura `MisoffNetV2` (`44 -> Conv1D(k=3) -> 2×GroupedGRU(64) -> 34`) zero-alloc en Rust + script Python/PyTorch de entrenamiento con pérdida asimétrica sin muteo y exportación directa a `.misoffnet`.
  2. Añadir backend nativo **`libpipewire-0.3` filter stream** en Linux (`quantum 64/128`), **WASAPI Process Loopback + `IAudioClient3`** en Windows y plantilla de módulo **Android Oboe C++/JNI** consumiendo `crates/misoff-ffi/include/misoff.h`.

---

## 14. Bibliografía Científica y Técnica

1. **Swedo, S. E., Baguley, D. M., Denys, D., Dixon, L. J., Erfanian, M., Fioretti, A., Jastreboff, P. J., Kumar, S., Rosenthal, M. Z., Rouw, R., Schiller, D., Simner, J., Storch, E. A., Taylor, S., Vander Werff, K. R., Altimus, C. M., & Raver, S. M. (2022).** *Consensus Definition of Misophonia: A Delphi Study.* Frontiers in Neuroscience, 16, 841816. `DOI: 10.3389/fnins.2022.841816`
2. **Kumar, S., Tansley-Hancock, O., Sedley, W., Winston, J. S., Callaghan, M. F., Allen, M., Cope, T. E., Gander, P. E., Bamiou, D.-E., & Griffiths, T. D. (2017).** *The Brain Basis for Misophonia.* Current Biology, 27(4), 527–533. `DOI: 10.1016/j.cub.2016.12.048`
3. **Kumar, S., Dheerendra, P., Erfanian, M., Benzaquén, E., Sedley, W., Gander, P. E., Lad, M., Bamiou, D.-E., & Griffiths, T. D. (2021).** *The Motor Basis for Misophonia.* The Journal of Neuroscience, 41(26), 5762–5770. `DOI: 10.1523/JNEUROSCI.0261-21.2021`
4. **Vitoratou, S., Hayes, C., Uglik-Marucha, N., Pearson, O., Graham, T., & Gregory, J. (2023).** *Misophonia in the UK: Prevalence and norms from the S-Five in a UK representative sample.* PLOS ONE, 18(3), e0282777. `DOI: 10.1371/journal.pone.0282777`
5. **Savard, M.-A., Sares, A. G., Coffey, E. B. J., & Deroche, M. L. D. (2022).** *Specificity of Affective Responses in Misophonia Depends on Trigger Identification.* Frontiers in Neuroscience, 16, 879583. `DOI: 10.3389/fnins.2022.879583`
6. **Enzler, F., Loriot, C., Fournier, P., & Noreña, A. J. (2021).** *A psychoacoustic test for misophonia assessment.* Scientific Reports, 11, 11044. `DOI: 10.1038/s41598-021-90355-8`
7. **Hansen, H. A., Leber, A. B., & Saygin, Z. M. (2021).** *What sound sources trigger misophonia? Not just chewing and breathing.* Journal of Clinical Psychology, 77(11), 2609–2625. `DOI: 10.1002/jclp.23196`
8. **Hansen, H. A., et al. (2024).** *FOAMS: Free Open-Access Misophonia Stimuli — A standardized database of misophonia trigger sounds.* Behavior Research Methods / Open Science Framework.
9. **Edelstein, M., Brang, D., Rouw, R., & Ramachandran, V. S. (2013).** *Misophonia: physiological investigations and case descriptions.* Frontiers in Human Neuroscience, 7, 296. `DOI: 10.3389/fnhum.2013.00296`
10. **Schröder, A., Vulink, N., & Denys, D. (2013).** *Misophonia: Diagnostic Criteria for a New Psychiatric Disorder.* PLOS ONE, 8(1), e54706. `DOI: 10.1371/journal.pone.0054706`
11. **Jastreboff, M. M., & Jastreboff, P. J. (2002 / 2014).** *Decreased Sound Tolerance and Tinnitus Retraining Therapy (TRT).* Australian and New Zealand Journal of Audiology / Seminars in Hearing, 35(2), 105–120.
12. **Westcott, M., Sanchez, T. G., Diges, I., Saba, C., Dineen, R., McNeill, C., Chiam, A., O'Keefe, M., & Sharples, T. (2013).** *Tonic tensor tympani syndrome in tinnitus and hyperacusis patients: A multi-clinic prevalence study.* Noise & Health, 15(63), 117–128. `DOI: 10.4103/1463-1741.110295`
13. **Duizer, L. (2001).** *A review of acoustic research for studying the sensory perception of crisp, crunchy and crackly textures.* Trends in Food Science & Technology, 12(1), 17–24. `DOI: 10.1016/S0924-2244(01)00050-4`
14. **Zampini, M., & Spence, C. (2004).** *The role of auditory cues in modulating the perceived crispness and staleness of potato chips.* Journal of Sensory Studies, 19(5), 347–362. `DOI: 10.1111/j.1745-459x.2004.080403.x`
15. **Stone, M. A., & Moore, B. C. J. (1999).** *Tolerable hearing aid delays. I. Estimation of limits imposed by the auditory path alone using simulated hearing losses.* Ear and Hearing, 20(3), 182–192. `DOI: 10.1097/00003446-199906000-00002`
16. **Stone, M. A., Moore, B. C. J., Meisenbacher, K., & Derleth, R. P. (2008).** *Tolerable hearing aid delays. V. Estimation of limits for open canal fittings.* Ear and Hearing, 29(4), 601–617. `DOI: 10.1097/AUD.0b013e3181734ef2`
17. **Mauler, D., & Martin, R. (2007).** *A low delay, variable resolution, perfect reconstruction spectral analysis-synthesis system for speech enhancement.* Proceedings of the 15th European Signal Processing Conference (EUSIPCO), 222–226.
18. **Fitzgerald, D. (2010).** *Harmonic/Percussive Separation using Median Filtering.* Proceedings of the 13th International Conference on Digital Audio Effects (DAFx-10).
19. **Valin, J.-M. (2018).** *A Hybrid DSP/Deep Learning Approach to Real-Time Full-Band Speech Enhancement (RNNoise).* IEEE 20th International Workshop on Multimedia Signal Processing (MMSP). `arXiv:1709.08243`
20. **Schröter, H., Escalante-B., A. N., Rosenkranz, T., & Maier, A. (2022).** *DeepFilterNet: A Low Complexity Speech Enhancement Framework for Full-Band Audio based on Deep Filtering.* IEEE ICASSP 2022. `arXiv:2110.05588`
21. **Fastl, H., & Zwicker, E. (2007).** *Psychoacoustics: Facts and Models* (3rd ed.). Springer.
22. **ITU-T Recommendation H.870 / World Health Organization (2018).** *Guidelines for safe listening devices/systems.* International Telecommunication Union, Geneva.
23. **ITU-R Recommendation BS.1770-4 (2015).** *Algorithms to measure audio programme loudness and true-peak audio level.* International Telecommunication Union.
24. **Cho, T., Jun, S.-A., & Ladefoged, P. (2002).** *Acoustic and aerodynamic correlates of Korean stops and fricatives.* Journal of Phonetics, 30(2), 193–228. `DOI: 10.1006/jpho.2001.0153`
