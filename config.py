"""Configuracion central: rutas, hiperparametros y definicion de features."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# --- Rutas ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
LITERATURE_CLINICAL = DATA_DIR / "literature_clinical.csv"
PIKULA_GRADES = DATA_DIR / "pikula_grades.csv"
IMAGES_DIR = DATA_DIR / "images"          # data/images/<stage>/*.png (opcional)
ARTIFACTS_DIR = ROOT / "artifacts"        # modelos entrenados, graficas

# --- Clases (estadios de Pikula agrupados) -------------------------------
STAGE_NAMES = {
    0: "Negativo / colonizacion superficial",
    1: "Leve (erosiones tempranas)",
    2: "Moderado (invasion dermica)",
    3: "Severo (necrosis / infarto)",
}
NUM_CLASSES = len(STAGE_NAMES)

# Orden canonico de los biomarcadores tabulares (debe coincidir con el CSV).
# El modelo recibe este vector + una mascara de presencia del mismo tamano.
BIOMARKERS = [
    "pCO2",
    "HCO3",
    "pH",
    "K",
    "glucose",
    "Na",
    "Cl",
    "hematocrit",
    "fungal_load_log",
    "uv_lesions",
    "uv_area",          # % de area alar con fluorescencia UV (via src.uv_quant / countcolors)
    "histosum",
]
NUM_BIOMARKERS = len(BIOMARKERS)


@dataclass
class ModelConfig:
    # Rama imagen
    cnn_backbone: str = "efficientnet_b0"   # timm: efficientnet_b0, densenet121, resnet50
    image_proj_dim: int = 256               # proyeccion del embedding visual
    pretrained: bool = True

    # Rama clinica tabular (MLP)
    mlp_hidden: tuple[int, ...] = (128, 128)
    clinical_proj_dim: int = 128

    # Rama texto (opcional)
    use_text: bool = False
    text_model: str = "dccuchile/bert-base-spanish-wwm-cased"  # BETO (es)
    text_proj_dim: int = 128

    # Fusion
    fusion: str = "concat"                  # "concat" | "cross_attention"
    fusion_hidden: int = 256
    dropout: float = 0.3
    num_classes: int = NUM_CLASSES


@dataclass
class TrainConfig:
    mode: str = "multimodal"                # "clinical" | "image" | "multimodal"
    epochs: int = 30
    freeze_epochs: int = 5                  # epocas con CNN/transformer congelados
    batch_size: int = 16
    lr: float = 1e-3
    lr_backbone: float = 1e-5               # LR menor para pesos preentrenados
    weight_decay: float = 1e-4
    val_split: float = 0.2
    seed: int = 42
    num_workers: int = 2
    image_size: int = 224
    device: str = "auto"                    # "auto" | "cpu" | "cuda"
    n_per_class: int = 60                   # tamano del dataset sintetico-literatura
    model: ModelConfig = field(default_factory=ModelConfig)
