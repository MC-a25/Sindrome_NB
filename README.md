# WNS-MultiModal: Clasificación de estadios del Síndrome de Nariz Blanca en murciélagos

Modelo de **fusión multimodal** (imagen + datos clínicos) para clasificar el estadio del
Síndrome de Nariz Blanca (White-Nose Syndrome, WNS) causado por *Pseudogymnoascus destructans*
en murciélagos, usando como marco de estadios el **sistema de gradación histopatológica de
Pikula et al. (2017)** y datos clínicos/biomarcadores extraídos de la literatura.

## Idea general

```
          ┌────────────────────┐
Imagen ──▶│ CNN (EfficientNet / │──▶ embedding visual ─┐
(histo/UV)│ DenseNet) sin cabeza│    (p.ej. 1280)      │
          └────────────────────┘                       │
                                                        ├─▶ proyección ─▶ concat ─▶ FC + Dropout ─▶ estadio
          ┌────────────────────┐                       │
Clínica ─▶│ MLP (biomarcadores) │──▶ embedding clínico ─┘
(tabla)   │ + máscara faltantes │    (p.ej. 128)
          └────────────────────┘
(texto opcional) ─▶ BETO / BioClinicalBERT ─▶ embedding textual ─┘
```

Los tres principios clave de medicina están implementados:
1. **Congelar pesos** de CNN/transformer al inicio (`--freeze-epochs`).
2. **Normalizar tamaños** de los vectores con capas de proyección antes de concatenar.
3. **Manejo de datos faltantes** con imputación + máscara de ausencia por biomarcador.

## Estructura

```
wns-multimodal/
├── README.md
├── requirements.txt
├── docs/
│   ├── revision_literatura.md      # Revisión de literatura + fuente de cada dato
│   └── estado_del_arte.md          # Matriz de revisión + gap de investigación
├── data/
│   ├── literature_clinical.csv     # Biomarcadores por estadio (de la literatura)
│   ├── pikula_grades.csv           # Los 11 grados de Pikula + pesos + estadio
│   └── README.md                   # Cómo conseguir/organizar las imágenes
├── src/
│   ├── config.py                   # Hiperparámetros y rutas
│   ├── staging.py                  # Escala de Pikula -> clases
│   ├── clinical_data.py            # Carga literatura + genera dataset tabular
│   ├── uv_quant.py                 # Cuantifica % área UV (equivalente a countcolors)
│   ├── dataset.py                  # Dataset multimodal (imagen + tabla [+ texto])
│   ├── model.py                    # Ramas + fusión
│   ├── train.py                    # Loop con congelamiento de pesos
│   └── evaluate.py                 # Métricas + matriz de confusión
├── notebooks/
│   └── 01_colab_quickstart.ipynb   # Para correr en Google Colab
└── tests/
    └── test_smoke.py               # Prueba rápida de que todo encaja
```

## Uso rápido

```bash
pip install -r requirements.txt

# 1. Generar el dataset tabular derivado de la literatura
python -m src.clinical_data --out data/clinical_dataset.csv --n-per-class 60

# 2. Entrenar (modo solo-tabla, sin imágenes, para probar el pipeline)
python -m src.train --mode clinical --epochs 20

# 3. (Opcional) Cuantificar área de fluorescencia UV de tus imágenes (como countcolors)
python -m src.uv_quant --dir data/images --out data/uv_area.csv

# 4. Entrenar multimodal (cuando tengas imágenes en data/images/<stage>/)
python -m src.train --mode multimodal --freeze-epochs 5 --epochs 30
```

## Preprocesamiento de imágenes UV (`src.uv_quant`)

Réplica en Python del paquete de R **`countcolors`** (Hooper et al. 2020): sobre una foto del
ala transiluminada con UV (366–385 nm), cuenta la **fracción de píxeles con fluorescencia
naranja-amarilla** (las erosiones en copa de *P. destructans*), excluyendo el fondo. El
resultado se integra como el biomarcador **`uv_area`** de la rama clínica. Ver justificación en
`docs/estado_del_arte.md` §3.2.

## Importante sobre los datos

Este proyecto **NO inventa** biomarcadores arbitrarios. Los rangos de cada parámetro clínico
por estadio provienen de valores publicados (ver `docs/revision_literatura.md`, con cita y DOI
de cada fuente). El generador tabular muestrea dentro de esos rangos reales para producir
registros sintéticos *realistas* que te permiten entrenar el pipeline hoy; cuando consigas
tus propios registros de la literatura o de campo, reemplazas `data/literature_clinical.csv`
y vuelves a generar.

Ver `docs/revision_literatura.md` para la revisión completa con todas las fuentes.
