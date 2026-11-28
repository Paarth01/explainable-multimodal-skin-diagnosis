"""Cross-validation runner shared by every experiment.

Protocol (identical for all models):
  * outer fold k: held-out evaluation fold
  * inner fold (k + 1) % K: model selection only (hyperparameters, early stopping)
  * training folds: the remaining K - 2 folds
Preprocessing is fitted on the training folds only (image StandardScaler,
clinical preprocessor). The test split is never loaded here.
"""
from __future__ import annotations

import json
import platform
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.preprocessing import StandardScaler

from src.baselines.image_baseline import CLASSES
from src.data.dataset import PROJECT_ROOT, Split
from src.evaluation.metrics import SCALAR_METRICS, corrected_resampled_ttest, evaluate, grouped_bootstrap_ci
from src.preprocessing import ClinicalPreprocessor

SUMMARY_KEYS = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "macro_precision",
                "macro_recall", "macro_auroc", "ece", "brier", "log_loss")


@dataclass
class FoldData:
    k: int
    inner_k: int
    train: Split
    inner: Split
    outer: Split


def subset(s: Split, idx: np.ndarray) -> Split:
    return Split(image_id=s.image_id[idx], lesion_id=s.lesion_id[idx], y=s.y[idx], x_img=s.x_img[idx],
                 x_clin=s.x_clin[idx], clin_names=s.clin_names, meta=s.meta.iloc[idx].reset_index(drop=True))


def prepare_fold(dev: Split, folds: np.ndarray, k: int) -> FoldData:
    n_folds = int(folds.max()) + 1
    inner_k = (k + 1) % n_folds
    parts = {
        "train": subset(dev, np.flatnonzero((folds != k) & (folds != inner_k))),
        "inner": subset(dev, np.flatnonzero(folds == inner_k)),
        "outer": subset(dev, np.flatnonzero(folds == k)),
    }
    scaler = StandardScaler().fit(parts["train"].x_img)
    clinical = ClinicalPreprocessor().fit(parts["train"].meta)
    if clinical.get_feature_names_out() != dev.clin_names:
        raise ValueError(f"Fold {k}: clinical feature schema differs from the stored schema")
    for name, s in parts.items():
        parts[name] = replace(s, x_img=scaler.transform(s.x_img).astype(np.float32),
                              x_clin=clinical.transform(s.meta).to_numpy(np.float32))
    return FoldData(k=k, inner_k=inner_k, **parts)


def environment() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", "src", "scripts", "tests")),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_threads": torch.get_num_threads(),
    }


def summarize(runs: list[dict], predictions: pd.DataFrame, n_boot: int = 1000) -> dict:
    summary = {}
    for key in SUMMARY_KEYS:
        v = np.array([r["metrics"][key] for r in runs], dtype=float)
        summary[key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                        "min": float(v.min()), "max": float(v.max())}
    summary["per_class_mean"] = {
        c: {"recall": float(np.mean([r["metrics"]["classification_report"][c]["recall"] for r in runs])),
            "f1": float(np.mean([r["metrics"]["classification_report"][c]["f1-score"] for r in runs])),
            "auroc": float(np.nanmean([r["metrics"]["per_class_auroc"][c] for r in runs]))}
        for c in CLASSES
    }
    # Pooled out-of-fold predictions per seed (every dev image predicted once), lesion-grouped 95% CI.
    pooled = {}
    proba_cols = [f"p_{c}" for c in CLASSES]
    for seed, df in predictions.groupby("seed"):
        y = df["y_true"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        proba = df[proba_cols].to_numpy()
        proba = proba / proba.sum(axis=1, keepdims=True)  # undo CSV rounding drift
        pooled[str(seed)] = {m: grouped_bootstrap_ci(y, proba, df["lesion_id"].to_numpy(), SCALAR_METRICS[m], n_boot=n_boot)
                             for m in ("balanced_accuracy", "macro_f1")}
    summary["pooled_oof_by_seed"] = pooled
    return summary


def run_cv(name: str, fit_predict: Callable[[FoldData, int], tuple[np.ndarray, dict]],
           fold_data: list[FoldData], seeds: list[int], out_dir: Path, config: dict) -> dict:
    """Run ``fit_predict`` on every (seed, outer fold) and save predictions and results.

    ``fit_predict(fold, seed)`` must train on ``fold.train``, select on
    ``fold.inner`` and return ``(probabilities for fold.outer, selection info)``.
    """
    env = environment()
    runs, frames = [], []
    for seed in seeds:
        for fd in fold_data:
            start = time.time()
            proba, selection = fit_predict(fd, seed)
            metrics = evaluate(fd.outer.y, proba)
            runs.append({"seed": seed, "fold": fd.k, "inner_fold": fd.inner_k, "n_train": len(fd.train),
                         "n_inner": len(fd.inner), "n_outer": len(fd.outer),
                         "seconds": round(time.time() - start, 2), "selection": selection, "metrics": metrics})
            frame = pd.DataFrame({"seed": seed, "fold": fd.k, "image_id": fd.outer.image_id,
                                  "lesion_id": fd.outer.lesion_id, "y_true": [CLASSES[i] for i in fd.outer.y]})
            frames.append(pd.concat([frame, pd.DataFrame(proba, columns=[f"p_{c}" for c in CLASSES])], axis=1))
            print(f"[{name}] seed {seed} fold {fd.k}: bal_acc={metrics['balanced_accuracy']:.4f} "
                  f"macro_f1={metrics['macro_f1']:.4f} auroc={metrics['macro_auroc']:.4f} ({runs[-1]['seconds']}s)")

    predictions = pd.concat(frames, ignore_index=True)
    results = {"experiment": name, "config": config, "protocol": __doc__.strip(), "seeds": seeds,
               "environment": env, "summary": summarize(runs, predictions), "runs": runs}
    target = Path(out_dir) / name
    target.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(target / "predictions.csv", index=False, float_format="%.6f")
    (target / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def compare(a: dict, b: dict, metric: str) -> dict:
    """Paired comparison A - B over matching (seed, fold) runs, with the corrected t-test."""
    score_b = {(r["seed"], r["fold"]): r["metrics"][metric] for r in b["runs"]}
    pairs = [(r["metrics"][metric], score_b[(r["seed"], r["fold"])]) for r in a["runs"]]
    diffs = [x - y for x, y in pairs]
    n_train = float(np.mean([r["n_train"] for r in a["runs"]]))
    n_test = float(np.mean([r["n_outer"] for r in a["runs"]]))
    return {"a": a["experiment"], "b": b["experiment"], "metric": metric,
            **corrected_resampled_ttest(diffs, n_train=n_train, n_test=n_test)}
