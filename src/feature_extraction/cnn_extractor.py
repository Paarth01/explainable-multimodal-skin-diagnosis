"""Frozen ImageNet CNN features (ResNet-50, EfficientNet-B0) for the synopsis baselines.

Controlled preprocessing: every backbone sees the same pixels as the cached
DINOv2 embeddings, using DINOv2's own processor (shortest edge 256, bicubic,
centre crop 224, rescale to [0, 1]). Only the final normalisation is
model-specific, taken from each model's preprocessor config, because the
pretrained weights expect it. (EfficientNet-B0's std of about 0.479 = sqrt of
the ImageNet std is inherited from the original Keras model.)

Representation: the model's global-average-pooled output (pooler_output) with
the ImageNet classification head removed. Weights are frozen and the model is
in eval mode. No HAM10000 label touches the backbone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from transformers import AutoImageProcessor, AutoModel

from src.feature_extraction.dinov2_extractor import _load_rgb

GEOMETRY = {"repo": "facebook/dinov2-base", "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415"}
BACKBONES = {
    "resnet50": {"repo": "microsoft/resnet-50", "revision": "34c2154c194f829b11125337b98c8f5f9965ff19",
                 "weights_file": "model.safetensors", "dim": 2048},
    "efficientnet_b0": {"repo": "google/efficientnet-b0", "revision": "3d8d75d0812b65064f0151b456f869c6344bf20c",
                        "weights_file": "pytorch_model.bin", "dim": 1280},
}


def load_geometry_processor():
    """DINOv2's processor without normalisation: identical resize and crop to the cached embeddings."""
    return AutoImageProcessor.from_pretrained(GEOMETRY["repo"], revision=GEOMETRY["revision"],
                                              local_files_only=True, do_normalize=False)


def load_backbone(name: str):
    """Return (frozen eval-mode model, normalisation mean (3,), std (3,)). Fails if any weight is missing."""
    spec = BACKBONES[name]
    model, info = AutoModel.from_pretrained(spec["repo"], revision=spec["revision"], local_files_only=True,
                                            output_loading_info=True)
    if info["missing_keys"]:
        raise RuntimeError(f"{name}: weights missing for {info['missing_keys'][:5]} (would be random)")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    proc = AutoImageProcessor.from_pretrained(spec["repo"], revision=spec["revision"], local_files_only=True)
    return model, torch.tensor(proc.image_mean, dtype=torch.float32), torch.tensor(proc.image_std, dtype=torch.float32)


def pixel_values(images, geometry, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    px = geometry(images=images, return_tensors="pt")["pixel_values"]
    return (px - mean[:, None, None]) / std[:, None, None]


def extract(frame: pd.DataFrame, images_dir, name: str, geometry, model, mean, std,
            batch_size: int = 16, progress_every: int = 50) -> np.ndarray:
    """Pooled features for every row of ``frame`` (needs ``image_file``), in row order."""
    dim = BACKBONES[name]["dim"]
    out = np.empty((len(frame), dim), dtype=np.float32)
    files = frame["image_file"].tolist()
    for b, start in enumerate(range(0, len(files), batch_size)):
        images = [_load_rgb(f"{images_dir}/{f}") for f in files[start:start + batch_size]]
        with torch.inference_mode():
            pooled = model(pixel_values=pixel_values(images, geometry, mean, std)).pooler_output.flatten(1)
        if pooled.shape != (len(images), dim) or not torch.isfinite(pooled).all():
            raise RuntimeError(f"{name}: bad features for rows {start}..{start + len(images)}: {tuple(pooled.shape)}")
        out[start:start + len(images)] = pooled.numpy()
        if b % progress_every == 0:
            print(f"{name}: {start + len(images)}/{len(files)}", flush=True)
    return out
