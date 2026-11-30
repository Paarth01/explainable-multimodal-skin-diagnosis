"""P9 improvement study: grids, Stage C selection, tau operating points (plan: docs/results.md, P9).

Everything here works on development cross-validation records only.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve

from src.baselines.image_baseline import CLASSES
from src.data.p9_features import FEATURE_SETS
from src.evaluation.metrics import evaluate
from src.training.fusion_experiments import RECIPE

MASK_P = 0.25
ARMS = {  # name: (mode, reliability_mask, mask_p, clinical_off) - the runs/p3_fusion configurations
    "fusion_image": ("image", False, 0.0, False),
    "concat": ("concat", False, 0.0, False),
    "attention": ("attention", False, 0.0, False),
    "attention_maskaug": ("attention", False, MASK_P, False),  # the pre-declared prototype arm
}
RECIPES = {  # R1 is the P3 recipe; order = tie-break order after the feature set
    "R1": dict(RECIPE),
    "R2": {**RECIPE, "weight_decay": 1e-2},
    "R3": {**RECIPE, "lr": 3e-4},
    "R4": {**RECIPE, "lr": 3e-4, "weight_decay": 1e-2},
}
TAUS = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
SEEDS = [0, 1, 2]
CANDIDATES = [(f, r) for f in FEATURE_SETS for r in RECIPES]  # tie-break order: lower F index, then P3 recipe first


def candidate_name(feature_set: str, recipe: str) -> str:
    return f"{feature_set}_{recipe}"


def inner_score(run: dict) -> float:
    """Selection criterion of one run: mean of inner-fold balanced accuracy and macro-F1 (tau = 0)."""
    m = run["selection"]["inner_metrics"]
    return (m["balanced_accuracy"] + m["macro_f1"]) / 2


def select_per_fold(results_by_candidate: dict, folds: list[int], seeds: list[int] = SEEDS) -> dict:
    """{fold: (chosen candidate, {candidate: score})}; score = inner_score averaged over seeds; ties -> earlier
    candidate in CANDIDATES order. `results_by_candidate` maps candidate names to run_cv results of ONE arm."""
    chosen = {}
    for k in folds:
        scores = {}
        for f, r in CANDIDATES:
            name = candidate_name(f, r)
            runs = {(x["seed"], x["fold"]): x for x in results_by_candidate[name]["runs"]}
            scores[name] = float(np.mean([inner_score(runs[(s, k)]) for s in seeds]))
        best = None
        for f, r in CANDIDATES:  # strict ">" keeps the earlier (simpler) candidate on ties
            name = candidate_name(f, r)
            if best is None or scores[name] > scores[best]:
                best = name
        chosen[k] = (best, scores)
    return chosen


def select_pooled(results_by_candidate: dict, folds: list[int], seeds: list[int] = SEEDS) -> tuple[str, dict]:
    """Stage D: one candidate for the prototype, by inner_score averaged over all (fold, seed) cells; same tie order."""
    scores = {}
    for f, r in CANDIDATES:
        name = candidate_name(f, r)
        runs = {(x["seed"], x["fold"]): x for x in results_by_candidate[name]["runs"]}
        scores[name] = float(np.mean([inner_score(runs[(s, k)]) for k in folds for s in seeds]))
    best = None
    for f, r in CANDIDATES:
        name = candidate_name(f, r)
        if best is None or scores[name] > scores[best]:
            best = name
    return best, scores


def adjust(proba: np.ndarray, prior: np.ndarray, tau: float) -> np.ndarray:
    """softmax(log p - tau * log prior): tau = 0 leaves p unchanged (the balanced rule of the class-weighted loss);
    tau = -1 undoes the class weighting (the plain-accuracy rule)."""
    z = np.log(np.clip(proba, 1e-12, None)) - tau * np.log(prior)[None, :]
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def mel_sensitivity_at_specificity(y: np.ndarray, proba: np.ndarray, specificity: float = 0.80) -> float:
    """Largest melanoma sensitivity with specificity >= `specificity`, from this run's own ROC (descriptive, as P8 §E)."""
    mel = CLASSES.index("mel")
    fpr, tpr, _ = roc_curve((y == mel).astype(int), proba[:, mel], drop_intermediate=False)
    return float(tpr[(1 - fpr) >= specificity].max())


def tau_table(runs: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict:
    """runs: (y, proba, training-fold prior) per (seed, fold). Mean over runs of the decision metrics at each tau."""
    mel = CLASSES.index("mel")
    table = {}
    for tau in TAUS:
        rows = []
        for y, p, prior in runs:
            m = evaluate(y, adjust(p, prior, tau))
            rows.append({"balanced_accuracy": m["balanced_accuracy"], "macro_f1": m["macro_f1"],
                         "accuracy": m["accuracy"], "mel_recall": m["classification_report"][CLASSES[mel]]["recall"]})
        table[str(tau)] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    return table
