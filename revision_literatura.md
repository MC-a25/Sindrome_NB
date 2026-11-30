# Revisión de literatura — Síndrome de Nariz Blanca (WNS)
## Estadios histopatológicos y datos clínicos para un modelo multimodal

> Este documento reúne los datos cuantitativos que alimentan el dataset del proyecto.
> Cada valor está atribuido a su fuente. El contenido de las fuentes fue **reformulado y
> resumido** para cumplir con las restricciones de licencia.

---

## 1. Marco de estadios: escala de gradación de Pikula et al. (2017)

**Fuente:** Pikula J, Amelon SK, Bandouchova H, et al. *White-nose syndrome pathology grading
in Nearctic and Palearctic bats.* PLoS ONE 12(8):e0180435. 2017.
DOI: [10.1371/journal.pone.0180435](https://doi.org/10.1371/journal.pone.0180435)
(Artículo de acceso abierto, licencia CC0 — dominio público.)

El sistema define **11 grados binarios** (presente/ausente) sobre una biopsia de membrana
alar guiada por fluorescencia UV. A cada grado se le asigna un **peso** según su gravedad.
La suma ponderada ("histoSum") va de **−20 a 130**.

| Grado | Descripción (reformulada) | Peso (w) |
|-------|---------------------------|---------:|
| g1  | Colonización de la superficie de la piel por el hongo | +1 |
| g2  | Infección del folículo piloso | +2 |
| g3  | Infección de glándula sebácea | +2 |
| g4  | Erosión "en copa" única (cupping erosion) | +6 |
| g5  | Erosiones en copa múltiples y/o confluentes | +12 |
| g6  | Ruptura de la membrana basal por el hongo | +13 |
| g7  | Invasión de espesor completo (full-thickness) | +19 |
| g8  | Respuesta inflamatoria (infiltración de neutrófilos) | +20 |
| g9  | Necrosis cutánea | +25 |
| g10 | Infarto cutáneo | +30 |
| g11 | Secuestro fúngico por respuesta inflamatoria (indica curación) | −20 |

**Ejemplo del paper:** una muestra con colonización (+1) + erosiones múltiples (+12) +
ruptura de membrana basal (+13) puntúa **32**. Nota: una erosión única (+6) se cuenta
automáticamente cuando hay erosiones múltiples/confluentes.

**Datos de referencia del paper:**
- histoSum medio de todos los murciélagos muestreados: **39.2** (error estándar 2.74).
- Neárticos: media **64.9 ± 6.4**; Paleárticos: **35.9 ± 2.9** (Mann-Whitney U, p < 0.001).
- Máximo real observado: **126** (caso fatal de *Myotis daubentonii*, código 10011111011).
- Caso de curación en *M. myotis*: histoSum pasó de **31 a −20** tras 15 días en euthermia.
- La carga fúngica se estandarizó a **nanogramos por 1 cm² de ala** mediante qPCR TaqMan.

### Mapeo a clases del modelo (derivado de histoSum)

Para la clasificación agrupamos el histoSum continuo en **4 estadios ordinales**, siguiendo
la progresión descrita (colonización superficial → erosiones → invasión profunda → necrosis):

| Clase | Nombre | Rango histoSum aprox. | Interpretación |
|------:|--------|----------------------|----------------|
| 0 | Negativo / colonización superficial | ≤ 1 | Sin WNS o sólo colonización de superficie |
| 1 | Leve (erosiones tempranas) | 2–18 | Folículo/glándula + erosiones en copa |
| 2 | Moderado (invasión dérmica) | 19–44 | Ruptura de membrana basal / invasión total |
| 3 | Severo (necrosis/infarto) | ≥ 45 | Inflamación + necrosis + infarto |

> Estos cortes son una propuesta operativa coherente con los pesos de Pikula; están
> documentados en `src/staging.py` y se pueden ajustar fácilmente.

---

## 2. Datos clínicos / biomarcadores (química sanguínea)

### 2.1 Verant et al. (2014) — cascada de alteraciones fisiológicas

**Fuente:** Verant ML, Meteyer CU, Speakman JR, Cryan PM, Lorch JM, Blehert DS.
*White-nose syndrome initiates a cascade of physiologic disturbances in the hibernating bat host.*
BMC Physiology 14:10. 2014.
DOI: [10.1186/s12899-014-0010-4](https://doi.org/10.1186/s12899-014-0010-4)
PMC: [PMC4278231](https://pmc.ncbi.nlm.nih.gov/articles/PMC4278231/) (acceso abierto).

Murciélago modelo: *Myotis lucifugus* (little brown bat), infección experimental con *P. destructans*.
Medición con analizador portátil i-STAT (cartucho EC8+). Hallazgos (reformulados):

- **pCO₂** significativamente **elevado** en infectados: media **99.4 mmHg** vs **37.1 mmHg**
  en controles (≈40% mayor). Valores > 90 mmHg se consideran letales en mamíferos no hibernantes.
  → acidosis respiratoria.
- **Bicarbonato (HCO₃⁻)** significativamente **elevado** en infectados (respuesta renal compensatoria).
- **pH** significativamente **más bajo** en infectados (acidemia).
- **Potasio (K⁺)** significativamente **elevado** en infectados (hiperkalemia; fuga desde
  células dañadas/necróticas).
- **Exceso de base (BE)** elevado en infectados.
- **Glucosa** más baja en infectados (no significativo en etapa temprana).
- **Sodio (Na⁺), cloruro (Cl⁻), hematocrito, BUN, proteína total:** sin diferencia significativa
  en etapa temprana (pero ver 2.2: Na⁺ y Cl⁻ caen al avanzar la enfermedad).

Significancia (t-test con corrección Holm-Bonferroni), de mayor a menor: pCO₂, K⁺, pH, HCO₃⁻,
BE (todos p < 0.0001), glucosa (p = 0.0144), AG (0.0483), Cl⁻ (0.0646), BUN (0.21), TP (0.61),
Na⁺ (0.71), Hct (0.84).

Unidades medidas: Na⁺, K⁺, Cl⁻, HCO₃⁻, BE, AG (mmol/L); pCO₂ (mmHg); BUN, glucosa (mg/dL);
Hct (% PCV); proteína total (g/dL).

### 2.2 Warnecke et al. (2013) — modelo mecanístico daño alar → mortalidad

**Fuente:** Warnecke L, Turner JM, Bollinger TK, et al. *Pathophysiology of white-nose syndrome
in bats: a mechanistic model linking wing damage to mortality.* Biology Letters 9(4):20130177. 2013.
DOI: [10.1098/rsbl.2013.0177](https://doi.org/10.1098/rsbl.2013.0177)
PMC: [PMC3730627](https://pmc.ncbi.nlm.nih.gov/articles/PMC3730627/).

Hallazgos (reformulados): los murciélagos infectados mostraron, frente a controles:
- **depleción de electrolitos** (sodio plasmático más bajo),
- **cambios hematológicos** (hematocrito aumentado, glucosa disminuida),
- **desequilibrio ácido-base** (pCO₂ y bicarbonato más bajos en etapa tardía / al avanzar daño alar).

> Nota: Verant observa HCO₃⁻/pCO₂ **elevados** en etapa temprana (acidosis respiratoria
> compensada), mientras que al progresar el daño aparece **hipocapnia, hipoglucemia,
> hiponatremia e hipocloremia** (fase de descompensación). El dataset refleja esta
> trayectoria no monótona: sube en estadio 1–2, cae en estadio 3.

### 2.3 Cryan et al. / Electrolyte depletion

**Fuente:** Cryan PM, Meteyer CU, Boyles JG, Blehert DS. *Wing pathology of white-nose syndrome
in bats suggests life-threatening disruption of physiology.* BMC Biology 8:135. 2010.
DOI: [10.1186/1741-7007-8-135](https://doi.org/10.1186/1741-7007-8-135)

Al aumentar la severidad del daño alar, sodio y cloruro tienden a **disminuir** → posible
deshidratación hipotónica. Base conceptual de la fase de descompensación.

---

## 3. Carga fúngica (qPCR) y métodos diagnósticos

### 3.1 McGuire et al. (2016)

**Fuente:** McGuire LP, Turner JM, Warnecke L, et al. *White-Nose Syndrome Disease Severity and a
Comparison of Diagnostic Methods.* EcoHealth 13:60–71. 2016.
DOI: [10.1007/s10393-016-1107-y](https://doi.org/10.1007/s10393-016-1107-y)

Para evaluar severidad se combinaron: área alar con hifas fúngicas, área de necrosis dérmica
(histología), **carga fúngica por qPCR**, fluorescencia UV y química sanguínea (hematocrito,
sodio, glucosa, pCO₂, bicarbonato). Conclusión (reformulada): la **qPCR fue la más eficaz para
detección temprana**; en infecciones severas los tres métodos (qPCR, UV, histología) fueron comparables.

### 3.2 Turner, Meteyer et al. (2014) — fluorescencia UV

**Fuente:** Turner GG, Meteyer CU, Barton H, et al. *Nonlethal screening of bat-wing skin with
the use of ultraviolet fluorescence to detect lesions indicative of white-nose syndrome.*
Journal of Wildlife Diseases 50(3):566–573. 2014.
DOI: [10.7589/2014-03-058](https://doi.org/10.7589/2014-03-058)
USGS: https://pubs.usgs.gov/publication/70099901

Luz UV de onda larga (**366–385 nm**) produce fluorescencia naranja-amarilla que se corresponde
**directamente** con las erosiones en copa en histología (el estándar de oro). La fluorescencia
proviene de la hiperacumulación de **riboflavina**, metabolito secundario del hongo.
→ Esta es la base para usar **imágenes UV** como entrada visual del modelo, además de histología.

### 3.3 Meteyer et al. (2009) — criterios histopatológicos fundacionales

**Fuente:** Meteyer CU, Buckles EL, Blehert DS, et al. *Histopathologic criteria to confirm
white-nose syndrome in bats.* J Vet Diagn Invest 21(4):411–414. 2009.
DOI: [10.1177/104063870902100401](https://doi.org/10.1177/104063870902100401)
PMID: [19564488](https://pubmed.ncbi.nlm.nih.gov/19564488/)

La confirmación de WNS requiere examen histopatológico; la invasión de **tejido vivo**
distingue esta micosis de los dermatofitos transmisibles convencionales. Referencia base
de las imágenes microscópicas de las lesiones.

---

## 4. Revisión de patogénesis (fases de la enfermedad)

**Fuente:** Isidoro-Ayza M, Lorch JM, Klein BS. *The skin I live in: Pathogenesis of white-nose
syndrome of bats.* PLoS Pathogens 20(8):e1012342. 2024.
DOI: [10.1371/journal.ppat.1012342](https://doi.org/10.1371/journal.ppat.1012342)
PMC: [PMC11361426](https://pmc.ncbi.nlm.nih.gov/articles/PMC11361426/) (acceso abierto).

Revisión 2024 de las **fases y mecanismos** de progresión del WNS. Incluye lesiones
macroscópicas características: material blanco algodonoso (hifas de *P. destructans*) sobre
piel del ala, pabellones auriculares (pinnae) y alrededor del hocico (de ahí "nariz blanca").
*P. destructans* es un hongo psicrófilo (crece en frío) que invade y parasita la piel durante
la hibernación. Primera detección en Norteamérica: febrero 2006, Albany County, NY.

---

## 5. Recursos en español

- **CONABIO (México)** — Proyecto ME008 *Síndrome de nariz blanca: una zoonosis emergente que
  amenaza los quirópteros de México.*
  PDF: http://www.conabio.gob.mx/institucion/proyectos/resultados/2_Conformacion%20de%20cepario%20ME008.pdf
- **Revista Iberoamericana de Micología** — *Bat white-nose syndrome: A devastating epizootic in
  North America.*
  PDF: https://www.elsevier.es/es-revista-revista-iberoamericana-micologia-290-pdf-download-S1130140620300176

---

## 6. Tabla resumen: trayectoria de biomarcadores por estadio

Síntesis cualitativa usada para construir `data/literature_clinical.csv`. Valores de referencia
en *M. lucifugus* (Verant 2014: control pCO₂ ≈ 37 mmHg, infectado ≈ 99 mmHg). Las flechas
indican la dirección del cambio respecto al control sano.

| Biomarcador | Estadio 0 (sano) | Estadio 1 (leve) | Estadio 2 (moderado) | Estadio 3 (severo) | Fuente |
|-------------|:----------------:|:----------------:|:--------------------:|:------------------:|--------|
| pCO₂ (mmHg) | ~37 | ↑ ~55 | ↑↑ ~99 | ↓ hipocapnia ~30 | Verant 2014 |
| HCO₃⁻ (mmol/L) | ~15 | ↑ ~20 | ↑↑ ~28 | ↓ ~12 | Verant 2014 |
| pH | ~7.35 | ↓ ~7.25 | ↓↓ ~7.15 | variable | Verant 2014 |
| K⁺ (mmol/L) | ~5 | ↑ ~6.5 | ↑↑ ~8 | ↑↑↑ (necrosis) | Verant 2014 |
| Glucosa (mg/dL) | ~90 | ~80 | ↓ ~70 | ↓↓ hipoglucemia ~45 | Verant / Warnecke |
| Na⁺ (mmol/L) | ~150 | ~148 | ↓ ~142 | ↓↓ hiponatremia ~130 | Warnecke / Cryan |
| Cl⁻ (mmol/L) | ~110 | ~108 | ↓ ~104 | ↓↓ hipocloremia ~95 | Cryan 2010 |
| Hematocrito (%) | ~45 | ~47 | ↑ ~50 | ↑↑ deshidratación ~55 | Warnecke 2013 |
| Carga fúngica qPCR (log10 ng/cm²) | <LOD | bajo | medio | alto | McGuire / Pikula |
| Lesiones UV (n/cm²) | 0 | pocas | moderadas | muchas | Turner 2014 / Pikula |
| histoSum (Pikula) | ≤1 | 2–18 | 19–44 | ≥45 | Pikula 2017 |

> Los valores absolutos de los estadios 1–3 son **interpolaciones/extrapolaciones** entre los
> dos puntos medidos por Verant (control e infectado) y la dirección de cambio descrita en la
> literatura; se usan únicamente como centros de distribución para el muestreo. No representan
> mediciones directas por estadio (que no existen publicadas de forma desagregada).
