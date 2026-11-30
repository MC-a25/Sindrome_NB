"""Pruebas de humo: verifican que las piezas encajan sin necesitar GPU ni descargas.

Las pruebas que requieren 'torch'/'timm' se saltan automaticamente si no estan
instalados, para que el test corra en cualquier entorno.
"""
from __future__ import annotations

import importlib.util

import pytest

from src import config
from src.clinical_data import generate
from src.staging import histosum_from_grades, stage_from_histosum

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TIMM = importlib.util.find_spec("timm") is not None


def test_pikula_example_scores_32():
    # Ejemplo textual del paper: colonizacion + erosiones multiples + ruptura basal.
    hs = histosum_from_grades({"g1": 1, "g5": 1, "g6": 1})
    assert hs == 32


def test_stage_cuts():
    assert stage_from_histosum(1) == 0
    assert stage_from_histosum(10) == 1
    assert stage_from_histosum(31) == 2
    assert stage_from_histosum(70) == 3


def test_generate_shape_and_classes():
    df = generate(n_per_class=15, seed=0)
    assert len(df) == 15 * config.NUM_CLASSES
    assert set(df["stage"].unique()) == set(range(config.NUM_CLASSES))
    for bm in config.BIOMARKERS:
        assert bm in df.columns


def test_generate_has_missing_values():
    df = generate(n_per_class=40, seed=1, missing_rate=0.2)
    # Debe haber faltantes en al menos un biomarcador (no en histosum).
    maskable = [b for b in config.BIOMARKERS if b != "histosum"]
    assert df[maskable].isna().sum().sum() > 0


HAS_PIL = importlib.util.find_spec("PIL") is not None


@pytest.mark.skipif(not HAS_PIL, reason="Pillow no instalado")
def test_uv_quant_fraction(tmp_path):
    """Crea una imagen con fondo blanco + ala gris + parche naranja-amarillo y
    verifica que uv_quant mide una fraccion de fluorescencia razonable."""
    import numpy as np
    from PIL import Image

    from src.uv_quant import quantify_uv_area

    h = w = 100
    arr = np.ones((h, w, 3), dtype=np.uint8) * 255   # fondo blanco (se excluye)
    # Ala gris (dentro del rango 'wing', fuera del rango de fluorescencia):
    arr[20:80, 20:80] = (120, 120, 120)
    # Parche fluorescente naranja-amarillo (dentro del rango por defecto):
    # RGB normalizado ~ (0.32, 0.36, 0.30) -> *255 ~ (82, 92, 77)
    arr[30:50, 30:50] = (82, 92, 77)
    img_path = tmp_path / "wing.png"
    Image.fromarray(arr).save(img_path)

    res = quantify_uv_area(img_path)
    wing_px = 60 * 60            # 3600 px de ala (no fondo)
    patch_px = 20 * 20          # 400 px fluorescentes
    assert res.wing_pixels == wing_px
    assert res.fluorescent_pixels == patch_px
    assert abs(res.fluorescence_fraction - patch_px / wing_px) < 1e-6


@pytest.mark.skipif(not HAS_TORCH, reason="torch no instalado")
def test_clinical_branch_forward():
    import torch

    from src.dataset import ClinicalStats, WNSDataset, split_df
    from src.model import MultiModalWNS

    df = generate(n_per_class=20, seed=2)
    train_df, _ = split_df(df, 0.2, 2)
    stats = ClinicalStats.fit(train_df)
    ds = WNSDataset(train_df, stats, mode="clinical", train=True)
    item = ds[0]
    assert item["clinical"].shape[0] == config.NUM_BIOMARKERS
    assert item["clinical_mask"].shape[0] == config.NUM_BIOMARKERS

    model = MultiModalWNS(config.ModelConfig(), mode="clinical")
    batch = {
        "clinical": item["clinical"].unsqueeze(0).repeat(4, 1),
        "clinical_mask": item["clinical_mask"].unsqueeze(0).repeat(4, 1),
    }
    logits = model(batch)
    assert logits.shape == (4, config.NUM_CLASSES)


@pytest.mark.skipif(not (HAS_TORCH and HAS_TIMM), reason="torch/timm no instalados")
def test_multimodal_forward_with_zero_images():
    import torch

    from src.model import MultiModalWNS

    model = MultiModalWNS(config.ModelConfig(pretrained=False), mode="multimodal")
    batch = {
        "image": torch.zeros(2, 3, 224, 224),
        "clinical": torch.zeros(2, config.NUM_BIOMARKERS),
        "clinical_mask": torch.ones(2, config.NUM_BIOMARKERS),
    }
    logits = model(batch)
    assert logits.shape == (2, config.NUM_CLASSES)
