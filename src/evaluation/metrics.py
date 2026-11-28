"""Evaluation from class probabilities, lesion-grouped CIs and CV significance tests.

Label-based metrics reuse ``src.baselines.image_baseline.metrics``, so every
model is scored with the same definitions as the v1 baseline.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss, roc_auc_score

from src.baselines.image_baseline import CLASSES, metrics as label_metrics

N_CLASSES = len(CLASSES)


def check_proba(y, proba) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.int64)
    proba = np.asarray(proba, dtype=np.float64)
    if proba.shape != (len(y), N_CLASSES):
        raise ValueError(f"proba must have shape ({len(y)}, {N_CLASSES}), got {proba.shape}")
    if y.size and (y.min() < 0 or y.max() >= N_CLASSES):
        raise ValueError("y contains labels outside 0..6")
    if not np.isfinite(proba).all() or (proba < 0).any() or not np.allclose(proba.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Each proba row must be a probability distribution (non-negative, sums to 1)")
    # Remove float32 / CSV-rounding drift so every metric sees exact distributions.
    return y, proba / proba.sum(axis=1, keepdims=True)


def expected_calibration_error(y, proba, n_bins: int = 15) -> float:
    """Top-label ECE with equal-width confidence bins."""
    y, proba = check_proba(y, proba)
    confidence = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y
    bins = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in np.unique(bins):
        in_bin = bins == b
        ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def per_class_auroc(y, proba) -> dict[str, float]:
    """One-vs-rest AUROC per class; NaN for a class that is absent (or the only class) in y."""
    y, proba = check_proba(y, proba)
    out = {}
    for k, name in enumerate(CLASSES):
        positive = y == k
        out[name] = float(roc_auc_score(positive, proba[:, k])) if 0 < positive.sum() < len(y) else float("nan")
    return out


def evaluate(y, proba) -> dict:
    """All headline metrics for one set of predictions. Predicted class = argmax."""
    y, proba = check_proba(y, proba)
    result = label_metrics(y, proba.argmax(axis=1))
    auroc = per_class_auroc(y, proba)
    result["per_class_auroc"] = auroc
    result["macro_auroc"] = float(np.nanmean(list(auroc.values())))
    result["ece"] = expected_calibration_error(y, proba)
    result["brier"] = float(np.mean(np.sum((proba - np.eye(N_CLASSES)[y]) ** 2, axis=1)))
    result["log_loss"] = float(log_loss(y, proba, labels=np.arange(N_CLASSES)))
    return result


# Scalar metrics usable with grouped_bootstrap_ci and for paired comparisons.
SCALAR_METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "balanced_accuracy": lambda y, p: balanced_accuracy_score(y, p.argmax(axis=1)),
    "macro_f1": lambda y, p: f1_score(y, p.argmax(axis=1), labels=np.arange(N_CLASSES), average="macro", zero_division=0),
    "accuracy": lambda y, p: float(np.mean(p.argmax(axis=1) == y)),
}


def grouped_bootstrap_ci(y, proba, groups, metric: Callable, n_boot: int = 1000,
                         alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile bootstrap CI that resamples whole groups (lesions) with replacement.

    Images of the same lesion are correlated. Resampling single images would
    treat them as independent and make the interval too narrow.
    """
    y, proba = check_proba(y, proba)
    _, group_index = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(group_index, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(group_index))[:-1])
    rng = np.random.default_rng(seed)
    samples = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        samples[i] = metric(y[idx], proba[idx])
    low, high = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return {"estimate": float(metric(y, proba)), "ci_low": float(low), "ci_high": float(high),
            "n_boot": n_boot, "alpha": alpha, "n_groups": len(members)}


def corrected_resampled_ttest(differences, n_train: int, n_test: int) -> dict:
    """Corrected resampled t-test for paired scores from cross-validation.

    Nadeau & Bengio (2003): the variance is inflated by ``n_test / n_train``,
    because CV training sets overlap and the runs are not independent. A plain
    paired t-test ignores this and overstates significance.

    J must count distinct train/test partitions. One k-fold partition gives J = k.
    r repeats count (J = r * k, Bouckaert & Frank, 2004) only if each repeat
    re-partitions the data. Repeating model seeds on the same folds does NOT add
    partitions: average over seeds within each fold first (see training.cv.compare).
    """
    d = np.asarray(differences, dtype=np.float64)
    if d.ndim != 1 or len(d) < 2:
        raise ValueError("Need at least two paired differences")
    j = len(d)
    se = np.sqrt((1.0 / j + n_test / n_train) * d.var(ddof=1))
    if se == 0:  # identical difference in every pair: the limit t -> +/-inf (p -> 0), or no difference at all
        t, p = (0.0, 1.0) if d.mean() == 0 else (float(np.sign(d.mean()) * np.inf), 0.0)
    else:
        t = d.mean() / se
        p = float(2 * stats.t.sf(abs(t), df=j - 1))
    half_width = float(stats.t.ppf(0.975, df=j - 1) * se)  # 95% CI with the same corrected SE
    return {"mean_difference": float(d.mean()), "t": float(t), "df": j - 1, "p_value": p, "n_pairs": j,
            "ci95_low": float(d.mean()) - half_width, "ci95_high": float(d.mean()) + half_width}


def holm_adjust(p_values) -> list[float]:
    """Holm-Bonferroni adjusted p-values (family-wise error control) in the input order."""
    p = np.asarray(p_values, dtype=np.float64)
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()
