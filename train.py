"""Loop de entrenamiento con congelamiento inicial de los backbones preentrenados.

Estrategia (Principio 1 del plan):
  - Epocas [0, freeze_epochs): CNN/transformer congelados, solo se entrena la
    fusion y las proyecciones -> evita que gradientes iniciales destruyan los
    pesos preentrenados.
  - Epocas [freeze_epochs, fin): se descongelan los backbones con un LR menor.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import config
from .clinical_data import generate
from .dataset import ClinicalStats, WNSDataset, split_df
from .model import MultiModalWNS


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def class_weights(df: pd.DataFrame, device: torch.device) -> torch.Tensor:
    counts = df["stage"].value_counts().sort_index()
    freq = counts.reindex(range(config.NUM_CLASSES), fill_value=0).to_numpy(dtype=float)
    w = 1.0 / np.clip(freq, 1, None)
    w = w / w.sum() * config.NUM_CLASSES
    return torch.tensor(w, dtype=torch.float32, device=device)


def move_batch(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


def run_epoch(model, loader, criterion, optimizer, device, train: bool,
              grad_clip: float = 1.0):
    model.train(train)
    # Si la CNN esta congelada permanentemente, mantener su BatchNorm en eval.
    if getattr(model, "eval_backbones", False):
        model.set_backbones_eval()
    total_loss, correct, n = 0.0, 0, 0
    torch.set_grad_enabled(train)
    for batch in loader:
        batch = move_batch(batch, device)
        labels = batch["label"]
        logits = model(batch)
        loss = criterion(logits, labels)
        if train:
            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping: evita que al descongelar la CNN los gradientes
            # desestabilicen el entrenamiento (loss explosiva).
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        n += labels.size(0)
    torch.set_grad_enabled(True)
    return total_loss / n, correct / n


def build_optimizer(model: MultiModalWNS, cfg) -> torch.optim.Optimizer:
    """Dos grupos de LR: cabeza/proyecciones (lr) y backbones (lr_backbone)."""
    backbone_ids = {id(p) for p in model.backbone_parameters()}
    groups = [
        {"params": [p for p in model.parameters() if id(p) not in backbone_ids],
         "lr": cfg.lr},
        {"params": model.backbone_parameters(), "lr": cfg.lr_backbone},
    ]
    return torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)


def train(cfg) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = resolve_device(cfg.device)
    print(f"Dispositivo: {device} | modo: {cfg.mode}")

    # 1. Datos (derivados de la literatura)
    df = generate(n_per_class=cfg.n_per_class, seed=cfg.seed)
    train_df, val_df = split_df(df, cfg.val_split, cfg.seed)
    stats = ClinicalStats.fit(train_df)
    print(f"Train={len(train_df)}  Val={len(val_df)}")

    train_ds = WNSDataset(train_df, stats, cfg.mode, cfg.image_size, train=True)
    val_ds = WNSDataset(val_df, stats, cfg.mode, cfg.image_size, train=False)

    # ¿Hay imagenes reales? Si no, no tiene sentido descongelar la CNN: entrenarla
    # con entradas en cero corrompe las estadisticas de BatchNorm y desestabiliza.
    images_available = bool(getattr(train_ds, "_images_by_stage", {}))
    if cfg.mode in ("image", "multimodal") and not images_available:
        print("AVISO: no se encontraron imagenes en data/images/. La rama CNN se "
              "mantendra congelada (freeze permanente). Usa --mode clinical para "
              "entrenar solo con biomarcadores, o agrega imagenes para fine-tuning.")
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                          num_workers=cfg.num_workers)
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=cfg.num_workers)

    # 2. Modelo
    model = MultiModalWNS(cfg.model, mode=cfg.mode).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_df, device))

    # Si no hay imagenes reales, congelamos la CNN de forma permanente.
    has_backbone = cfg.mode in ("image", "multimodal") and images_available
    if cfg.mode in ("image", "multimodal") and not images_available:
        model.freeze_backbones()
        model.eval_backbones = True  # marcar para no actualizar BN
    if has_backbone and cfg.freeze_epochs > 0:
        model.freeze_backbones()
        print(f"Backbones congelados durante {cfg.freeze_epochs} epocas.")
    optimizer = build_optimizer(model, cfg)

    # 3. Entrenamiento
    best_val_acc, best_state = 0.0, None
    history = []
    for epoch in range(cfg.epochs):
        if has_backbone and epoch == cfg.freeze_epochs:
            model.unfreeze_backbones()
            optimizer = build_optimizer(model, cfg)
            print(f"[epoca {epoch}] Backbones descongelados (fine-tuning).")

        tr_loss, tr_acc = run_epoch(model, train_dl, criterion, optimizer, device, True)
        va_loss, va_acc = run_epoch(model, val_dl, criterion, optimizer, device, False)
        history.append({"epoch": epoch, "train_acc": tr_acc, "val_acc": va_acc})
        print(f"epoca {epoch:02d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} "
              f"| val loss {va_loss:.3f} acc {va_acc:.3f}")

        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # 4. Guardar
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.ARTIFACTS_DIR / f"wns_{cfg.mode}.pt"
    torch.save({
        "state_dict": best_state or model.state_dict(),
        "stats_mean": stats.mean, "stats_std": stats.std,
        "mode": cfg.mode, "biomarkers": config.BIOMARKERS,
        "best_val_acc": best_val_acc,
    }, out)
    print(f"\nMejor val acc: {best_val_acc:.3f}  ->  guardado en {out}")
    return {"best_val_acc": best_val_acc, "history": history}


def parse_args(cfg: config.TrainConfig) -> config.TrainConfig:
    p = argparse.ArgumentParser(description="Entrena el modelo multimodal WNS.")
    p.add_argument("--mode", choices=["clinical", "image", "multimodal"], default=cfg.mode)
    p.add_argument("--epochs", type=int, default=cfg.epochs)
    p.add_argument("--freeze-epochs", type=int, default=cfg.freeze_epochs)
    p.add_argument("--batch-size", type=int, default=cfg.batch_size)
    p.add_argument("--lr", type=float, default=cfg.lr)
    p.add_argument("--n-per-class", type=int, default=cfg.n_per_class)
    p.add_argument("--device", default=cfg.device)
    p.add_argument("--backbone", default=cfg.model.cnn_backbone)
    p.add_argument("--fusion", choices=["concat", "cross_attention"], default=cfg.model.fusion)
    a = p.parse_args()
    cfg.mode, cfg.epochs, cfg.freeze_epochs = a.mode, a.epochs, a.freeze_epochs
    cfg.batch_size, cfg.lr, cfg.n_per_class = a.batch_size, a.lr, a.n_per_class
    cfg.device = a.device
    cfg.model.cnn_backbone, cfg.model.fusion = a.backbone, a.fusion
    return cfg


if __name__ == "__main__":
    train(parse_args(config.TrainConfig()))
