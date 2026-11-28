"""Controlled metadata degradation for P4 (evaluation only; never used in training).

A degraded copy of the evaluation fold's RAW metadata is re-encoded with the fold's
own fitted ClinicalPreprocessor, exactly as real inference input would be:

  missing  value absent (NaN)             age: training median, flag 0; sex/site: __MISSING__, flag 0
  unknown  recorded as "unknown"          sex/site: __UNKNOWN__, flag 0 (age has no unknown state: NaN)
  unseen   category never seen in training  sex/site: __UNSEEN__, flag 0 (age: NaN)

Masks are missing completely at random (MCAR), independent across the feature groups
(age, sex, site). Common random numbers: for each (fold, draw), one uniform matrix u is
drawn and a group is degraded where u < rate. Masks are therefore nested across rates
(25% is a subset of 50%), identical across states at the same rate, and identical for
every model and training seed (fully paired). Partial rates are averaged over N_DRAWS
draws, and the per-draw SD is kept; rates of 0 or 1 are deterministic.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src.baselines.image_baseline import CLASSES
from src.evaluation.metrics import evaluate

STATES = ("missing", "unknown", "unseen")
UNSEEN_VALUE = "p4_unseen_category"  # not a HAM10000 localization or sex value
JOINT_RATES = (0.25, 0.5, 0.75, 1.0)
N_DRAWS = 5
P4_SEED = 20261128
SCALARS = ("balanced_accuracy", "macro_f1", "macro_auroc")


def conditions() -> dict[str, tuple[str, tuple[float, float, float]]]:
    """name -> (state, MCAR rate for (age, sex, site)). Order is fixed (it enters the mask seed)."""
    out = {}
    for state in STATES:
        for r in JOINT_RATES:
            out[f"joint{round(r * 100)}_{state}"] = (state, (r, r, r))
    out["age100"] = ("missing", (1.0, 0.0, 0.0))  # age has only the missing state
    for state in STATES:
        out[f"sex100_{state}"] = (state, (0.0, 1.0, 0.0))
        out[f"site100_{state}"] = (state, (0.0, 0.0, 1.0))
    return out


def draw_mask(n: int, rates, rng: np.random.Generator) -> np.ndarray:
    """(n, 3) boolean: True = degrade that feature group for that image."""
    return rng.random((n, 3)) < np.asarray(rates, dtype=np.float64)


def mask_uniforms(k: int, draw: int, n: int) -> np.ndarray:
    """Common random numbers for fold k and mask draw ``draw`` (shared by every rate and state)."""
    return np.random.default_rng([P4_SEED, k, draw]).random((n, 3))


def degrade(meta: pd.DataFrame, drop: np.ndarray, state: str) -> pd.DataFrame:
    """Copy of the raw metadata with the selected values replaced according to ``state``."""
    if state not in STATES:
        raise ValueError(f"state must be one of {STATES}")
    m = meta.copy()
    m["age"] = pd.to_numeric(m["age"], errors="coerce").astype(float)
    m.loc[drop[:, 0], "age"] = np.nan
    value = {"missing": np.nan, "unknown": "unknown", "unseen": UNSEEN_VALUE}[state]
    for k, col in ((1, "sex"), (2, "localization")):
        m[col] = m[col].astype(object)
        m.loc[drop[:, k], col] = value
    return m


def evaluate_degraded(predict: Callable[[np.ndarray, np.ndarray], np.ndarray], fd, reliability_cols) -> dict:
    """Metrics on the evaluation fold for every degradation condition (mean over mask draws).

    ``predict(x_img, x_clin)`` returns class probabilities; ``fd`` is a training.cv.FoldData;
    ``reliability_cols`` are the positions of the 3 reliability flags in x_clin.
    """
    out = {}
    n = len(fd.outer.y)
    uniforms = [mask_uniforms(fd.k, d, n) for d in range(N_DRAWS)]
    for name, (state, rates) in conditions().items():
        draws = 1 if all(r in (0.0, 1.0) for r in rates) else N_DRAWS
        rows = []
        for d in range(draws):
            drop = uniforms[d] < np.asarray(rates, dtype=np.float64)
            x_clin = fd.clinical.transform(degrade(fd.outer.meta, drop, state)).to_numpy(np.float32)
            m = evaluate(fd.outer.y, predict(fd.outer.x_img, x_clin))
            rows.append({**{k: m[k] for k in SCALARS},
                         "per_class_recall": {c: m["classification_report"][c]["recall"] for c in CLASSES},
                         "unavailable_fraction": float((x_clin[:, reliability_cols] < 0.5).mean())})
        out[name] = {
            "state": state, "rates": list(rates), "draws": draws,
            **{k: float(np.mean([r[k] for r in rows])) for k in SCALARS + ("unavailable_fraction",)},
            "balanced_accuracy_draw_sd": float(np.std([r["balanced_accuracy"] for r in rows], ddof=1)) if draws > 1 else 0.0,
            "per_class_recall": {c: float(np.mean([r["per_class_recall"][c] for r in rows])) for c in CLASSES},
        }
    return out
