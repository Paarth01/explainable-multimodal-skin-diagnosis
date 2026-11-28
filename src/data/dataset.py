"""Aligned loading of cached image embeddings, clinical features and labels.

Every source is joined to the split CSV by ``image_id``. The split CSV is the
authoritative row order. Labels and lesion IDs are cross-checked across all
sources, so a reordered or mismatched file raises an error instead of being
silently misaligned.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.baselines.image_baseline import CLASSES, encode_labels

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "HAM10000"
EMBEDDING_DIMS = {"dinov2": 768, "resnet50": 2048, "efficientnet_b0": 1280}  # frozen image backbones
EMBEDDING_DIM = EMBEDDING_DIMS["dinov2"]
SPLITS = ("train", "validation", "test")


@dataclass
class Split:
    image_id: np.ndarray   # (N,) str
    lesion_id: np.ndarray  # (N,) str
    y: np.ndarray          # (N,) int64 index into CLASSES
    x_img: np.ndarray      # (N, D) float32 frozen image embedding (D depends on the backbone)
    x_clin: np.ndarray     # (N, F) float32 train-fitted clinical features
    clin_names: list[str]  # column names of x_clin, in order
    meta: pd.DataFrame     # split CSV rows (age, sex, localization, dataset, dx_type, ...)

    def __len__(self) -> int:
        return len(self.y)


def _align(frame: pd.DataFrame, meta: pd.DataFrame, source: str) -> pd.DataFrame:
    """Return ``frame`` reordered to ``meta``'s image_id order.

    Requires an exact one-to-one match, plus identical dx and lesion_id values
    where ``frame`` carries them.
    """
    frame = frame.astype({"image_id": str})
    if frame["image_id"].duplicated().any():
        raise ValueError(f"{source}: duplicate image_id values")
    ids = meta["image_id"].tolist()
    if set(frame["image_id"]) != set(ids):
        raise ValueError(f"{source}: image_id set differs from the split CSV")
    aligned = frame.set_index("image_id").loc[ids].reset_index()
    for col in ("dx", "lesion_id"):
        if col in aligned and not (aligned[col].astype(str).to_numpy() == meta[col].astype(str).to_numpy()).all():
            raise ValueError(f"{source}: {col} disagrees with the split CSV")
    return aligned


def load_split(name: str, data_dir: str | Path = DATA_DIR, backbone: str = "dinov2") -> Split:
    """Load one partition (train, validation or test) with all sources aligned."""
    if name not in SPLITS:
        raise ValueError(f"Unknown split {name!r}; expected one of {SPLITS}")
    if backbone not in EMBEDDING_DIMS:
        raise ValueError(f"Unknown backbone {backbone!r}; expected one of {list(EMBEDDING_DIMS)}")
    data_dir = Path(data_dir)

    meta = pd.read_csv(data_dir / f"{name}.csv").astype({"image_id": str, "lesion_id": str, "dx": str})
    if meta["image_id"].duplicated().any():
        raise ValueError(f"{name}.csv: duplicate image_id values")

    feat_dir = data_dir / "image_features"
    embeddings = np.load(feat_dir / f"{backbone}_{name}_embeddings.npy")
    index = pd.read_csv(feat_dir / f"{backbone}_{name}_index.csv")
    dim = EMBEDDING_DIMS[backbone]
    if embeddings.shape != (len(index), dim):
        raise ValueError(f"{name}: {backbone} embeddings {embeddings.shape} do not match index rows {len(index)} x {dim}")
    if not np.array_equal(np.sort(index["row_index"].to_numpy()), np.arange(len(index))):
        raise ValueError(f"{name}: embedding row_index is not a permutation of 0..N-1")
    index = _align(index, meta, f"{name} embedding index")
    x_img = embeddings[index["row_index"].to_numpy()].astype(np.float32)

    clin_dir = data_dir / "clinical_features"
    clin_names = json.loads((clin_dir / "clinical_preprocessing_manifest.json").read_text(encoding="utf-8"))["feature_names"]
    clinical = _align(pd.read_csv(clin_dir / f"clinical_features_{name}.csv"), meta, f"{name} clinical features")
    missing = [c for c in clin_names if c not in clinical.columns]
    if missing:
        raise ValueError(f"{name} clinical features: missing columns {missing}")
    x_clin = clinical[clin_names].to_numpy(np.float32)

    for label, arr in (("image embeddings", x_img), ("clinical features", x_clin)):
        if not np.isfinite(arr).all():
            raise ValueError(f"{name}: non-finite values in {label}")

    return Split(
        image_id=meta["image_id"].to_numpy(),
        lesion_id=meta["lesion_id"].to_numpy(),
        y=encode_labels(meta["dx"]),
        x_img=x_img,
        x_clin=x_clin,
        clin_names=list(clin_names),
        meta=meta,
    )


def concat(a: Split, b: Split) -> Split:
    if a.clin_names != b.clin_names:
        raise ValueError("Cannot concatenate splits with different clinical feature schemas")
    if set(a.image_id) & set(b.image_id):
        raise ValueError("Cannot concatenate splits that share image IDs")
    arrays = {f: np.concatenate([getattr(a, f), getattr(b, f)]) for f in ("image_id", "lesion_id", "y", "x_img", "x_clin")}
    return Split(**arrays, clin_names=a.clin_names, meta=pd.concat([a.meta, b.meta], ignore_index=True))


def load_dev(data_dir: str | Path = DATA_DIR, backbone: str = "dinov2") -> Split:
    """Development pool for cross-validation: train + validation (never test)."""
    return concat(load_split("train", data_dir, backbone), load_split("validation", data_dir, backbone))


def make_cv_folds(dev: Split, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Assign each development image to a lesion-grouped, class-stratified fold."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(dev), -1, dtype=np.int64)
    for k, (_, held_out) in enumerate(splitter.split(np.zeros(len(dev)), dev.y, dev.lesion_id)):
        fold[held_out] = k
    folds = pd.DataFrame({
        "image_id": dev.image_id,
        "lesion_id": dev.lesion_id,
        "dx": [CLASSES[i] for i in dev.y],
        "fold": fold,
    })
    check_folds(folds, n_splits)
    return folds


def check_folds(folds: pd.DataFrame, n_splits: int) -> None:
    if set(folds["fold"]) != set(range(n_splits)):
        raise ValueError(f"Fold labels must be exactly 0..{n_splits - 1}")
    if (folds.groupby("lesion_id")["fold"].nunique() > 1).any():
        raise ValueError("A lesion appears in more than one fold")
    classes_per_fold = folds.groupby("fold")["dx"].nunique()
    if (classes_per_fold < len(CLASSES)).any():
        raise ValueError(f"Some folds miss a class: {classes_per_fold.to_dict()}")


def load_folds(dev: Split, path: str | Path = DATA_DIR / "cv_folds.csv") -> np.ndarray:
    """Fold index per row of ``dev``, read from the saved fold file and checked against it."""
    path = Path(path)
    manifest = path.with_name("cv_folds_manifest.json")
    if manifest.exists():
        expected = json.loads(manifest.read_text(encoding="utf-8"))["fold_file_sha256"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path.name} does not match the SHA-256 recorded in {manifest.name}")
    folds = pd.read_csv(path)
    meta = pd.DataFrame({"image_id": dev.image_id, "lesion_id": dev.lesion_id, "dx": [CLASSES[i] for i in dev.y]})
    aligned = _align(folds, meta, "cv_folds")
    check_folds(aligned, int(aligned["fold"].max()) + 1)
    return aligned["fold"].to_numpy(np.int64)
