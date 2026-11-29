from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


DEFAULT_MODEL_ID = "facebook/dinov2-base"
DEFAULT_REVISION = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"  # the revision of the cached embeddings (provenance.md)
EXPECTED_HIDDEN_SIZE = 768


def load_dinov2(model_id: str = DEFAULT_MODEL_ID, device: str = "cpu", revision: str | None = DEFAULT_REVISION):
    """Load the pretrained DINOv2 model and its official image processor at a pinned revision."""
    if device != "cpu":
        raise ValueError("This project implementation is intentionally CPU-only.")
    processor = AutoImageProcessor.from_pretrained(model_id, revision=revision)
    model = AutoModel.from_pretrained(model_id, revision=revision)
    model.to(torch.device("cpu"))
    model.eval()

    hidden_size = getattr(model.config, "hidden_size", None)
    if hidden_size != EXPECTED_HIDDEN_SIZE:
        raise ValueError(
            f"Expected ViT-B/14 hidden size {EXPECTED_HIDDEN_SIZE}, got {hidden_size}"
        )
    return processor, model


def _atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temp, path)


def _load_rgb(image_path: Path) -> Image.Image:
    with Image.open(image_path) as image:
        return image.convert("RGB")


def extract_partition(
    manifest_csv: str | Path,
    images_dir: str | Path,
    output_dir: str | Path,
    partition: str,
    processor,
    model,
    batch_size: int = 2,
    model_id: str = DEFAULT_MODEL_ID,
    num_threads: int | None = None,
    model_revision: str | None = None,
) -> dict:
    """Extract CLS embeddings, checkpointing after each batch for safe resumption."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    if num_threads is not None:
        if num_threads < 1:
            raise ValueError("num_threads must be >= 1")
        torch.set_num_threads(num_threads)

    frame = pd.read_csv(manifest_csv)
    required = {"image_id", "image_file", "dx"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"{partition}: manifest is empty")
    if frame["image_id"].astype(str).duplicated().any():
        raise ValueError(f"{partition}: duplicate image IDs in manifest")

    hidden_size = int(model.config.hidden_size)
    if hidden_size != EXPECTED_HIDDEN_SIZE:
        raise ValueError(f"Expected hidden size 768, got {hidden_size}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    embedding_path = out / f"dinov2_{partition}_embeddings.npy"
    progress_path = out / f"dinov2_{partition}_progress.json"
    ids_path = out / f"dinov2_{partition}_index.csv"
    metadata_path = out / f"dinov2_{partition}_manifest.json"

    ids = frame["image_id"].astype(str).tolist()
    labels = frame["dx"].astype(str).tolist()
    total = len(frame)

    start = 0
    if progress_path.exists() and embedding_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if (progress.get("model_id") != model_id or progress.get("image_ids") != ids
                or progress.get("model_revision", model_revision) != model_revision):
            raise ValueError(
                f"{partition}: existing checkpoint does not match model or image order. "
                "Move the old checkpoint files before restarting."
            )
        if progress.get("hidden_size") != hidden_size:
            raise ValueError("Checkpoint embedding dimension mismatch")
        start = int(progress.get("completed_rows", 0))
        if not 0 <= start <= total:
            raise ValueError("Invalid checkpoint completed_rows value")
        embeddings = np.lib.format.open_memmap(
            embedding_path, mode="r+", dtype=np.float32, shape=(total, hidden_size)
        )
    else:
        embeddings = np.lib.format.open_memmap(
            embedding_path, mode="w+", dtype=np.float32, shape=(total, hidden_size)
        )
        _atomic_json(progress_path, {
            "model_id": model_id,
            "model_revision": model_revision,
            "hidden_size": hidden_size,
            "image_ids": ids,
            "completed_rows": 0,
        })

    model.eval()
    images_root = Path(images_dir)

    for batch_start in range(start, total, batch_size):
        batch_end = min(batch_start + batch_size, total)
        batch_rows = frame.iloc[batch_start:batch_end]
        images = [
            _load_rgb(images_root / str(filename))
            for filename in batch_rows["image_file"].tolist()
        ]

        inputs = processor(images=images, return_tensors="pt")
        inputs = {key: value.to(torch.device("cpu")) for key, value in inputs.items()}

        with torch.inference_mode():
            outputs = model(**inputs)
            cls_features = outputs.last_hidden_state[:, 0, :]
            cls_features = cls_features.to(torch.float32).cpu().numpy()

        if cls_features.shape != (len(images), hidden_size):
            raise RuntimeError(
                f"Unexpected embedding shape {cls_features.shape}; "
                f"expected {(len(images), hidden_size)}"
            )
        if not np.isfinite(cls_features).all():
            raise RuntimeError(f"{partition}: non-finite embedding values in rows {batch_start}:{batch_end}")

        embeddings[batch_start:batch_end] = cls_features
        embeddings.flush()

        _atomic_json(progress_path, {
            "model_id": model_id,
            "model_revision": model_revision,
            "hidden_size": hidden_size,
            "image_ids": ids,
            "completed_rows": batch_end,
        })
        print(f"{partition}: extracted {batch_end}/{total}")

    del embeddings

    index = pd.DataFrame({
        "row_index": np.arange(total, dtype=np.int64),
        "image_id": ids,
        "dx": labels,
    })
    for col in ("lesion_id", "split", "sha256"):
        if col in frame.columns:
            index[col] = frame[col].values
    index.to_csv(ids_path, index=False)

    metadata = {
        "partition": partition,
        "model_id": model_id,
        "model_revision": model_revision,
        "embedding_file": embedding_path.name,
        "index_file": ids_path.name,
        "rows": total,
        "embedding_dimension": hidden_size,
        "representation": "last_hidden_state CLS token",
        "device": "cpu",
        "checkpoint_completed_rows": total,
        "test_partition_used_for_training_or_tuning": False,
    }
    _atomic_json(metadata_path, metadata)
    return metadata
