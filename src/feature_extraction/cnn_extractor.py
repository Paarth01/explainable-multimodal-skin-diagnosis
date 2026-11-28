"""Frozen ImageNet CNN features (ResNet-50, EfficientNet-B0) for the synopsis baselines.

Controlled preprocessing: every backbone sees the same pixels as the cached
DINOv2 embeddings, using DINOv2's own processor (shortest edge 256, bicubic,
centre crop 224, rescale to [0, 1]). Normalisation is then done by each model's
OWN processor with resizing, cropping and rescaling disabled, so the model's
native normalisation code runs verbatim. This matters for EfficientNet-B0: its
HF processor (include_top=True) divides by image_std twice, i.e. (x - mean) / std**2
with std ~0.479, which equals standard ImageNet normalisation. A single manual
division would feed inputs at about half the expected scale.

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
    """Return (frozen eval-mode model, the model's own image processor). Fails if any weight is missing."""
    spec = BACKBONES[name]
    model, info = AutoModel.from_pretrained(spec["repo"], revision=spec["revision"], local_files_only=True,
                                            output_loading_info=True)
    if info["missing_keys"]:
        raise RuntimeError(f"{name}: weights missing for {info['missing_keys'][:5]} (would be random)")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, AutoImageProcessor.from_pretrained(spec["repo"], revision=spec["revision"], local_files_only=True)


def normalisation_record(proc) -> dict:
    """What the native processor does to [0, 1] pixels, for the feature manifest."""
    std = np.asarray(proc.image_std, dtype=np.float64)
    include_top = bool(getattr(proc, "include_top", False))
    return {"processor": type(proc).__name__, "image_mean": list(proc.image_mean), "image_std": std.tolist(),
            "include_top": include_top, "effective_std": (std * std if include_top else std).round(6).tolist(),
            "applied_by": "the model's own processor (do_resize/do_center_crop/do_rescale disabled)"}


def pixel_values(images, geometry, proc) -> torch.Tensor:
    """Shared DINOv2 resize + crop, then the model's native normalisation."""
    px = geometry(images=images, return_tensors="pt")["pixel_values"]
    return proc(images=list(px.numpy()), do_resize=False, do_center_crop=False, do_rescale=False,
                return_tensors="pt")["pixel_values"]


def extract(frame: pd.DataFrame, images_dir, name: str, geometry, model, proc,
            batch_size: int = 16, progress_every: int = 50) -> np.ndarray:
    """Pooled features for every row of ``frame`` (needs ``image_file``), in row order."""
    dim = BACKBONES[name]["dim"]
    out = np.empty((len(frame), dim), dtype=np.float32)
    files = frame["image_file"].tolist()
    for b, start in enumerate(range(0, len(files), batch_size)):
        images = [_load_rgb(f"{images_dir}/{f}") for f in files[start:start + batch_size]]
        with torch.inference_mode():
            pooled = model(pixel_values=pixel_values(images, geometry, proc)).pooler_output.flatten(1)
        if pooled.shape != (len(images), dim) or not torch.isfinite(pooled).all():
            raise RuntimeError(f"{name}: bad features for rows {start}..{start + len(images)}: {tuple(pooled.shape)}")
        out[start:start + len(images)] = pooled.numpy()
        if b % progress_every == 0:
            print(f"{name}: {start + len(images)}/{len(files)}", flush=True)
    return out
