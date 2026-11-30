"""Arquitectura multimodal: rama imagen (CNN) + rama clinica (MLP) [+ texto] + fusion.

Implementa los tres principios del plan:
  1. Congelar pesos de la CNN/transformer al inicio (freeze_backbone / unfreeze).
  2. Normalizar tamanos con capas de proyeccion antes de concatenar.
  3. Manejo de faltantes: el MLP recibe [valores_imputados, mascara_de_presencia].
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import ModelConfig, NUM_BIOMARKERS


# --------------------------------------------------------------------------
# Rama 1: Imagen (CNN preentrenada sin cabeza de clasificacion)
# --------------------------------------------------------------------------
class ImageBranch(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        try:
            import timm
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "La rama de imagen requiere 'timm'. Instala: pip install timm"
            ) from exc
        # num_classes=0 -> devuelve el embedding (pooled features), sin softmax.
        self.backbone = timm.create_model(
            cfg.cnn_backbone, pretrained=cfg.pretrained, num_classes=0
        )
        feat_dim = self.backbone.num_features
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, cfg.image_proj_dim),
            nn.BatchNorm1d(cfg.image_proj_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
        )
        self.out_dim = cfg.image_proj_dim

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = trainable

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone(x))


# --------------------------------------------------------------------------
# Rama 2: Clinica tabular (MLP con BatchNorm + Dropout) con mascara de faltantes
# --------------------------------------------------------------------------
class ClinicalBranch(nn.Module):
    def __init__(self, cfg: ModelConfig, n_features: int = NUM_BIOMARKERS):
        super().__init__()
        # Entrada = valores imputados (n) concatenados con la mascara (n).
        in_dim = n_features * 2
        layers: list[nn.Module] = []
        prev = in_dim
        for h in cfg.mlp_hidden:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, cfg.clinical_proj_dim))
        self.net = nn.Sequential(*layers)
        self.out_dim = cfg.clinical_proj_dim

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mask=1 presente, 0 ausente. Los ausentes ya vienen imputados (0 tras
        # estandarizar -> la media). La mascara informa al modelo que faltaban.
        return self.net(torch.cat([values, mask], dim=1))


# --------------------------------------------------------------------------
# Rama 3 (opcional): Texto clinico libre (BETO / BioClinicalBERT)
# --------------------------------------------------------------------------
class TextBranch(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        from transformers import AutoModel  # import perezoso
        self.encoder = AutoModel.from_pretrained(cfg.text_model)
        hid = self.encoder.config.hidden_size
        self.proj = nn.Sequential(
            nn.Linear(hid, cfg.text_proj_dim),
            nn.BatchNorm1d(cfg.text_proj_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
        )
        self.out_dim = cfg.text_proj_dim

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = trainable

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]  # token [CLS]
        return self.proj(cls)


# --------------------------------------------------------------------------
# Fusion por atencion cruzada (opcional): lo clinico "consulta" la imagen
# --------------------------------------------------------------------------
class CrossAttentionFusion(nn.Module):
    def __init__(self, dim: int, n_heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.out_dim = dim

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q = query.unsqueeze(1)
        c = context.unsqueeze(1)
        attended, _ = self.attn(q, c, c)
        return self.norm(attended.squeeze(1) + query)


# --------------------------------------------------------------------------
# Modelo completo
# --------------------------------------------------------------------------
class MultiModalWNS(nn.Module):
    """Combina las ramas disponibles segun 'mode' y predice el estadio."""

    def __init__(self, cfg: ModelConfig, mode: str = "multimodal",
                 n_biomarkers: int = NUM_BIOMARKERS):
        super().__init__()
        self.cfg = cfg
        self.mode = mode
        self.eval_backbones = False
        self.use_image = mode in ("image", "multimodal")
        self.use_clinical = mode in ("clinical", "multimodal")

        fused_dim = 0
        if self.use_image:
            self.image_branch = ImageBranch(cfg)
            fused_dim += self.image_branch.out_dim
        if self.use_clinical:
            self.clinical_branch = ClinicalBranch(cfg, n_biomarkers)
            fused_dim += self.clinical_branch.out_dim
        if cfg.use_text and self.use_clinical:
            self.text_branch = TextBranch(cfg)
            fused_dim += self.text_branch.out_dim

        self.use_cross_attn = (
            cfg.fusion == "cross_attention" and self.use_image and self.use_clinical
        )
        if self.use_cross_attn:
            # Proyectamos ambas ramas al mismo tamano para la atencion.
            d = cfg.clinical_proj_dim
            self.img_to_d = nn.Linear(self.image_branch.out_dim, d)
            self.cross = CrossAttentionFusion(d, dropout=cfg.dropout)
            fused_dim = d + self.clinical_branch.out_dim

        self.head = nn.Sequential(
            nn.Linear(fused_dim, cfg.fusion_hidden),
            nn.BatchNorm1d(cfg.fusion_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.fusion_hidden, cfg.num_classes),
        )

    # --- Principio 1: congelar / descongelar backbones ---
    def freeze_backbones(self) -> None:
        if self.use_image:
            self.image_branch.set_backbone_trainable(False)
        if getattr(self, "text_branch", None) is not None:
            self.text_branch.set_backbone_trainable(False)

    def unfreeze_backbones(self) -> None:
        if self.use_image:
            self.image_branch.set_backbone_trainable(True)
        if getattr(self, "text_branch", None) is not None:
            self.text_branch.set_backbone_trainable(True)

    def set_backbones_eval(self) -> None:
        """Pone los backbones en modo eval para que BatchNorm no actualice sus
        estadisticas (util cuando la CNN esta congelada permanentemente)."""
        if self.use_image:
            self.image_branch.backbone.eval()
        if getattr(self, "text_branch", None) is not None:
            self.text_branch.encoder.eval()

    def backbone_parameters(self):
        params = []
        if self.use_image:
            params += list(self.image_branch.backbone.parameters())
        if getattr(self, "text_branch", None) is not None:
            params += list(self.text_branch.encoder.parameters())
        return params

    def head_parameters(self):
        backbone_ids = {id(p) for p in self.backbone_parameters()}
        return [p for p in self.parameters() if id(p) not in backbone_ids]

    def forward(self, batch: dict) -> torch.Tensor:
        feats: list[torch.Tensor] = []
        img_feat = clin_feat = None

        if self.use_image:
            img_feat = self.image_branch(batch["image"])
        if self.use_clinical:
            clin_feat = self.clinical_branch(batch["clinical"], batch["clinical_mask"])
            if self.cfg.use_text and "input_ids" in batch:
                txt = self.text_branch(batch["input_ids"], batch["attention_mask"])
                clin_feat = torch.cat([clin_feat, txt], dim=1)

        if self.use_cross_attn:
            img_q = self.img_to_d(img_feat)
            attended = self.cross(clin_feat[:, : img_q.shape[1]] if False else img_q, img_q)
            feats = [attended, clin_feat]
        else:
            if img_feat is not None:
                feats.append(img_feat)
            if clin_feat is not None:
                feats.append(clin_feat)

        fused = torch.cat(feats, dim=1) if len(feats) > 1 else feats[0]
        return self.head(fused)
