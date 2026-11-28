"""Fusion model family for frozen image embeddings plus clinical metadata.

Every variant shares the same components and differs only in how they are
combined, so a comparison isolates the fusion mechanism:

* image encoder:   768-d embedding -> Linear -> ReLU -> Dropout -> d-dim image token
* clinical tokens: one linear encoder per feature group, giving 3 d-dim tokens
                   age = [age_scaled, age_reliable], sex = one-hot (5), site = one-hot (17)
* head:            Linear -> ReLU -> Dropout -> Linear (7 classes)

Fusion modes:
  image      image token only (image-only arm of the same network)
  clinical   mean of the clinical tokens (metadata-only arm)
  concat     [image; age; sex; site] concatenated
  gated      image + sigmoid(W[image; c]) * c, where c is the mean clinical token
  attention  multi-head attention: the image token queries [image, age, sex, site];
             residual + LayerNorm. The per-instance attention weights are the
             modality weighting described in the synopsis (Objective 3).

Reliability extension (not in the synopsis):
  reliability_mask=True  clinical tokens whose reliability flag is 0 are excluded:
                         key-padding mask (attention) or masked mean (gated, clinical).
                         With every flag 0 the clinical inputs cannot influence the
                         output; for "gated" the output equals the image-only path exactly.
  mask_p > 0             training-time augmentation: each clinical feature is
                         independently replaced by its "missing" encoding with
                         probability mask_p (active only in train mode).
"""
from __future__ import annotations

import torch
from torch import nn

N_CLASSES = 7
MODES = ("image", "clinical", "concat", "gated", "attention")


class ClinicalLayout:
    """Column positions in the 26-d clinical vector, read from its feature names."""

    def __init__(self, names: list[str]):
        idx = {n: i for i, n in enumerate(names)}
        self.n_features = len(names)
        self.age_scaled, self.age_reliable = idx["age_scaled"], idx["age_reliable"]
        self.sex = [i for n, i in idx.items() if n.startswith("sex__")]
        self.site = [i for n, i in idx.items() if n.startswith("localization__")]
        self.reliability = [idx["age_reliable"], idx["sex_reliable"], idx["localization_reliable"]]
        self.sex_missing = idx["sex___MISSING_"]
        self.site_missing = idx["localization___MISSING_"]
        if len(self.sex) + len(self.site) + 4 != len(names):
            raise ValueError("Unexpected clinical feature layout")

    def missing_encoding(self, age_fill: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Per feature group k (age, sex, site): which columns change when k is missing, and to what.

        Matches ClinicalPreprocessor's encoding of a missing value: training-median
        age with age_reliable=0; the __MISSING__ one-hot column with reliability 0.
        """
        change = torch.zeros(3, self.n_features, dtype=torch.bool)
        value = torch.zeros(3, self.n_features)
        change[0, [self.age_scaled, self.age_reliable]] = True
        value[0, self.age_scaled] = age_fill
        for k, cols, missing in ((1, self.sex, self.sex_missing), (2, self.site, self.site_missing)):
            change[k, cols + [self.reliability[k]]] = True
            value[k, missing] = 1.0
        return change, value


def apply_missing(x_clin: torch.Tensor, drop: torch.Tensor, change: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Encode feature group k as missing in every row where drop[:, k] is True."""
    for k in range(drop.shape[1]):
        x_clin = torch.where(drop[:, k:k + 1] & change[k], value[k], x_clin)
    return x_clin


class FusionNet(nn.Module):
    def __init__(self, clin_names: list[str], mode: str, *, reliability_mask: bool = False,
                 mask_p: float = 0.0, age_fill: float = 0.0, d: int = 128, heads: int = 4,
                 img_dim: int = 768):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if reliability_mask and mode not in ("clinical", "gated", "attention"):
            raise ValueError("reliability_mask applies to clinical, gated and attention modes only")
        self.mode, self.reliability_mask, self.mask_p = mode, reliability_mask, mask_p
        self.layout = ClinicalLayout(clin_names)
        change, value = self.layout.missing_encoding(age_fill)
        self.register_buffer("change", change)
        self.register_buffer("value", value)

        L = self.layout
        self.image_enc = nn.Sequential(nn.Linear(img_dim, d), nn.ReLU(), nn.Dropout(0.3))
        self.age_enc = nn.Linear(2, d)
        self.sex_enc = nn.Linear(len(L.sex), d)
        self.site_enc = nn.Linear(len(L.site), d)
        if mode == "gated":
            self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
        if mode == "attention":
            self.attn = nn.MultiheadAttention(d, heads, dropout=0.1, batch_first=True)
            self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(4 * d if mode == "concat" else d, 64), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(64, N_CLASSES))

    def clinical_tokens(self, x_clin: torch.Tensor) -> torch.Tensor:
        L = self.layout
        return torch.stack([self.age_enc(x_clin[:, [L.age_scaled, L.age_reliable]]),
                            self.sex_enc(x_clin[:, L.sex]),
                            self.site_enc(x_clin[:, L.site])], dim=1)  # (B, 3, d)

    def fuse(self, x_img: torch.Tensor, x_clin: torch.Tensor):
        """Return (fused representation, attention weights over [image, age, sex, site] or None)."""
        if self.training and self.mask_p > 0:
            drop = torch.rand(x_clin.shape[0], 3, device=x_clin.device) < self.mask_p
            x_clin = apply_missing(x_clin, drop, self.change, self.value)
        available = x_clin[:, self.layout.reliability] > 0.5  # (B, 3)

        img = self.image_enc(x_img)
        if self.mode == "image":
            return img, None
        clin = self.clinical_tokens(x_clin)
        if self.reliability_mask:
            w = available.unsqueeze(-1).float()
            clin_mean = (clin * w).sum(1) / w.sum(1).clamp(min=1.0)  # zero when nothing is available
        else:
            clin_mean = clin.mean(1)

        if self.mode == "clinical":
            return clin_mean, None
        if self.mode == "concat":
            return torch.cat([img, clin.flatten(1)], dim=1), None
        if self.mode == "gated":
            return img + self.gate(torch.cat([img, clin_mean], dim=1)) * clin_mean, None

        tokens = torch.cat([img.unsqueeze(1), clin], dim=1)  # (B, 4, d)
        key_padding_mask = None
        if self.reliability_mask:  # True = ignore; the image token is always attendable
            key_padding_mask = torch.cat([torch.zeros_like(available[:, :1]), ~available], dim=1)
        out, weights = self.attn(img.unsqueeze(1), tokens, tokens, key_padding_mask=key_padding_mask,
                                 need_weights=True, average_attn_weights=True)
        return self.norm(img + out[:, 0]), weights[:, 0]  # weights: (B, 4)

    def forward(self, x_img: torch.Tensor, x_clin: torch.Tensor) -> torch.Tensor:
        return self.head(self.fuse(x_img, x_clin)[0])


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
