"""Dataset multimodal de PyTorch: tabla clinica (+imagen opcional).

- Estandariza biomarcadores (z-score) con estadisticos del split de entrenamiento.
- Imputacion de faltantes: los NaN se rellenan con 0 (= la media, tras estandarizar)
  y se entrega una mascara de presencia (1=presente, 0=ausente) al modelo.
- Imagenes: si existe data/images/<stage>/<archivo>, se cargan y transforman;
  si no, la rama de imagen recibe un tensor de ceros (modo solo-clinico).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import config


class ClinicalStats:
    """Media/desviacion por biomarcador, calculadas solo con el train split."""

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = mean
        self.std = np.where(std < 1e-6, 1.0, std)

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "ClinicalStats":
        arr = df[config.BIOMARKERS].to_numpy(dtype=float)
        return cls(np.nanmean(arr, axis=0), np.nanstd(arr, axis=0))

    def transform(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mask = (~np.isnan(arr)).astype(np.float32)
        z = (np.nan_to_num(arr, nan=0.0) - self.mean) / self.std
        z = z * mask  # los ausentes quedan en 0 (media)
        return z.astype(np.float32), mask


def _build_transform(image_size: int, train: bool):
    from torchvision import transforms
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(0.1, 0.1, 0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class WNSDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        stats: ClinicalStats,
        mode: str = "multimodal",
        image_size: int = 224,
        train: bool = True,
        images_dir: Path | None = None,
    ):
        self.df = df.reset_index(drop=True)
        self.stats = stats
        self.mode = mode
        self.use_image = mode in ("image", "multimodal")
        self.image_size = image_size
        self.images_dir = images_dir or config.IMAGES_DIR
        self._transform = _build_transform(image_size, train) if self.use_image else None

        # Indice de imagenes por estadio (si existen).
        self._images_by_stage: dict[int, list[Path]] = {}
        if self.use_image and self.images_dir.exists():
            for stage in range(config.NUM_CLASSES):
                d = self.images_dir / str(stage)
                if d.exists():
                    self._images_by_stage[stage] = sorted(
                        p for p in d.iterdir()
                        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
                    )

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, stage: int, idx: int) -> torch.Tensor:
        from PIL import Image
        paths = self._images_by_stage.get(stage, [])
        if paths:
            img = Image.open(paths[idx % len(paths)]).convert("RGB")
            return self._transform(img)
        # Sin imagenes disponibles: tensor de ceros (la rama aun aporta su sesgo).
        return torch.zeros(3, self.image_size, self.image_size)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        stage = int(row["stage"])
        raw = row[config.BIOMARKERS].to_numpy(dtype=float)
        values, mask = self.stats.transform(raw)

        item = {
            "clinical": torch.from_numpy(values),
            "clinical_mask": torch.from_numpy(mask),
            "label": torch.tensor(stage, dtype=torch.long),
        }
        if self.use_image:
            item["image"] = self._load_image(stage, idx)
        return item


def split_df(df: pd.DataFrame, val_split: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split estratificado por estadio."""
    rng = np.random.default_rng(seed)
    train_parts, val_parts = [], []
    for stage, grp in df.groupby("stage"):
        idx = rng.permutation(len(grp))
        n_val = max(1, int(len(grp) * val_split))
        val_parts.append(grp.iloc[idx[:n_val]])
        train_parts.append(grp.iloc[idx[n_val:]])
    train = pd.concat(train_parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val = pd.concat(val_parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return train, val
