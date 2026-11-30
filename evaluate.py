"""Evaluacion: metricas por clase, reporte y matriz de confusion."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from .clinical_data import generate
from .dataset import ClinicalStats, WNSDataset, split_df
from .model import MultiModalWNS
from .train import move_batch, resolve_device


def evaluate(checkpoint: Path, device_choice: str = "auto") -> dict:
    device = resolve_device(device_choice)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    mode = ckpt["mode"]

    df = generate(n_per_class=config.TrainConfig().n_per_class, seed=config.TrainConfig().seed)
    _, val_df = split_df(df, config.TrainConfig().val_split, config.TrainConfig().seed)
    stats = ClinicalStats(np.asarray(ckpt["stats_mean"]), np.asarray(ckpt["stats_std"]))
    val_ds = WNSDataset(val_df, stats, mode, train=False)
    val_dl = DataLoader(val_ds, batch_size=32, shuffle=False)

    model = MultiModalWNS(config.ModelConfig(), mode=mode).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    preds, labels = [], []
    with torch.no_grad():
        for batch in val_dl:
            batch = move_batch(batch, device)
            logits = model(batch)
            preds.append(logits.argmax(1).cpu().numpy())
            labels.append(batch["label"].cpu().numpy())
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)

    acc = float((preds == labels).mean())
    print(f"Accuracy global: {acc:.3f}\n")

    # Matriz de confusion (sin sklearn)
    k = config.NUM_CLASSES
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
    print("Matriz de confusion (filas=verdadero, columnas=predicho):")
    header = "        " + " ".join(f"p{c:>4}" for c in range(k))
    print(header)
    for r in range(k):
        print(f"v{r:>2} | " + " ".join(f"{cm[r, c]:>5}" for c in range(k)))

    print("\nPor clase:")
    for c in range(k):
        tp = cm[c, c]
        prec = tp / cm[:, c].sum() if cm[:, c].sum() else 0.0
        rec = tp / cm[c, :].sum() if cm[c, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        print(f"  [{c}] {config.STAGE_NAMES[c]:<38} "
              f"prec={prec:.2f} rec={rec:.2f} f1={f1:.2f}")

    try:
        _plot_confusion(cm)
    except Exception as exc:  # matplotlib opcional
        print(f"(No se genero grafica: {exc})")

    return {"accuracy": acc, "confusion": cm.tolist()}


def _plot_confusion(cm: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(config.NUM_CLASSES))
    ax.set_yticks(range(config.NUM_CLASSES))
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Verdadero")
    ax.set_title("Matriz de confusion — estadios WNS")
    for i in range(config.NUM_CLASSES):
        for j in range(config.NUM_CLASSES):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    fig.colorbar(im)
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.ARTIFACTS_DIR / "confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"\nGrafica guardada en {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evalua un checkpoint entrenado.")
    p.add_argument("--checkpoint", type=Path, default=config.ARTIFACTS_DIR / "wns_clinical.pt")
    p.add_argument("--device", default="auto")
    a = p.parse_args()
    evaluate(a.checkpoint, a.device)
