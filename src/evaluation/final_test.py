"""Helpers for the one-shot P5 test evaluation (docs/p5_test_protocol.md).

* Label-free test loading: test.csv and the index files are read WITHOUT the dx
  column (prediction phase).
* Per-member transforms: raw inputs -> the member's own scaler and clinical
  preprocessor. The same function serves the integrity gate and the test.
* Test masks for 50% degradation (P5_SEED), deterministic at 0% or 100%.
* Lesion-grouped bootstrap as integer weights. Resampling lesions with
  replacement is equivalent to weighting each image by the number of times its
  lesion was drawn. All B resamples then share one weight matrix, and confusion
  matrices for every resample come from one matrix product.
* Paired comparisons with the protocol's p formula.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines.image_baseline import encode_labels
from src.evaluation.degradation import degrade

N_CLASSES = 7
P5_SEED = 20261129
P5_BOOT_SEED = 20261130
B = 5000
TEST_META_COLUMNS = ["image_id", "lesion_id", "age", "sex", "localization"]  # no dx


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- label-free loading
def load_test_inputs(data_dir, backbone: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Raw test metadata (no dx) and raw embeddings in test.csv row order."""
    data_dir = Path(data_dir)
    meta = pd.read_csv(data_dir / "test.csv", usecols=TEST_META_COLUMNS).astype({"image_id": str, "lesion_id": str})
    if "dx" in meta.columns or meta["image_id"].duplicated().any():
        raise ValueError("test metadata must be label-free with unique image IDs")
    feat = data_dir / "image_features"
    index = pd.read_csv(feat / f"{backbone}_test_index.csv", usecols=["row_index", "image_id"]).astype({"image_id": str})
    emb = np.load(feat / f"{backbone}_test_embeddings.npy")
    if emb.shape[0] != len(index) or not np.array_equal(np.sort(index["row_index"].to_numpy()), np.arange(len(index))):
        raise ValueError(f"{backbone} test embeddings and index disagree")
    if set(index["image_id"]) != set(meta["image_id"]) or index["image_id"].duplicated().any():
        raise ValueError(f"{backbone} test index image IDs differ from test.csv")
    rows = index.set_index("image_id").loc[meta["image_id"], "row_index"].to_numpy()
    x = emb[rows].astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"{backbone}: non-finite test embeddings")
    return meta.reset_index(drop=True), x


def load_test_labels(data_dir, image_ids) -> tuple[np.ndarray, np.ndarray]:
    """Scoring phase only: labels and lesion IDs aligned to ``image_ids``."""
    frame = pd.read_csv(Path(data_dir) / "test.csv", usecols=["image_id", "lesion_id", "dx"]).astype(str)
    frame = frame.set_index("image_id").loc[list(image_ids)]
    return encode_labels(frame["dx"]), frame["lesion_id"].to_numpy()


# ---------------------------------------------------------------- member transforms and masks
def member_inputs(raw_x_img: np.ndarray, raw_meta: pd.DataFrame, scaler, clinical) -> tuple[np.ndarray, np.ndarray]:
    """Exactly prepare_fold's transform: the member's scaler and fold-fitted clinical preprocessor."""
    return (scaler.transform(raw_x_img).astype(np.float32),
            clinical.transform(raw_meta.reset_index(drop=True)).to_numpy(np.float32))


def test_drop(n: int, rate: float, draw: int) -> np.ndarray:
    """(n, 3) degradation mask for joint ``rate`` (same rate for age, sex, site)."""
    if rate in (0.0, 1.0):
        return np.full((n, 3), rate == 1.0)
    return np.random.default_rng([P5_SEED, draw]).random((n, 3)) < rate


def degraded_meta(raw_meta: pd.DataFrame, rate: float, state: str, draw: int = 0) -> pd.DataFrame:
    return degrade(raw_meta.reset_index(drop=True), test_drop(len(raw_meta), rate, draw), state)


# ---------------------------------------------------------------- bootstrap and metrics
def bootstrap_weights(groups: np.ndarray, n_boot: int = B, seed: int = P5_BOOT_SEED) -> np.ndarray:
    """(n_boot, N) image weights: the number of times each image's lesion is drawn in each resample."""
    _, gi = np.unique(np.asarray(groups), return_inverse=True)
    g = gi.max() + 1
    rng = np.random.default_rng(seed)
    counts = np.stack([np.bincount(rng.integers(0, g, g), minlength=g) for _ in range(n_boot)])
    return counts[:, gi].astype(np.float64)


def confusion(weights: np.ndarray, y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Weighted confusion matrices: weights (..., N) -> (..., 7, 7) with rows = true class."""
    onehot = np.zeros((len(y), N_CLASSES * N_CLASSES))
    onehot[np.arange(len(y)), y * N_CLASSES + pred] = 1.0
    return (weights @ onehot).reshape(*weights.shape[:-1], N_CLASSES, N_CLASSES)


def scores_from_confusion(cm: np.ndarray) -> dict[str, np.ndarray]:
    """Balanced accuracy and macro-F1, matching sklearn (balanced_accuracy_score over present
    classes; f1_score(labels=0..6, average='macro', zero_division=0)), plus per-class recall."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support, predicted = cm.sum(-1), cm.sum(-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, tp / support, np.nan)
        denom = 2 * tp + (predicted - tp) + (support - tp)
        f1 = np.where(denom > 0, 2 * tp / denom, 0.0)
    return {"balanced_accuracy": np.nanmean(recall, axis=-1), "macro_f1": f1.mean(-1), "recall": recall}


def arm_scores(proba: np.ndarray, y: np.ndarray, weights: np.ndarray) -> dict:
    """Point scores on the full test set and bootstrap distributions for one set of probabilities."""
    pred = proba.argmax(1)
    point = scores_from_confusion(confusion(np.ones(len(y)), y, pred))
    boot = scores_from_confusion(confusion(weights, y, pred))
    return {"point": point, "boot": boot}


def paired(a_point: float, b_point: float, a_boot: np.ndarray, b_boot: np.ndarray) -> dict:
    """Uncentred paired bootstrap: percentile 95% CI and the protocol's two-sided p (+1 correction)."""
    d = np.asarray(a_boot) - np.asarray(b_boot)
    n = len(d)
    p = min(1.0, 2 * min((1 + np.sum(d <= 0)) / (n + 1), (1 + np.sum(d >= 0)) / (n + 1)))
    low, high = np.percentile(d, [2.5, 97.5])
    return {"mean_difference": float(a_point - b_point), "ci95_low": float(low), "ci95_high": float(high),
            "p_value": float(p), "n_boot": n}
