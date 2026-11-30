"""Cross-validation runner shared by every experiment.

Protocol (identical for all models):
  * outer fold k: held-out evaluation fold
  * inner fold (k + 1) % K: model selection only (hyperparameters, early stopping)
  * training folds: the remaining K - 2 folds
Preprocessing is fitted on the training folds only (image StandardScaler,
clinical preprocessor). The test split is never loaded here.
"""
from __future__ import annotations

import hashlib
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
from src.data.dataset import DATA_DIR, PROJECT_ROOT, Split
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
    clinical: ClinicalPreprocessor  # fitted on the training folds; needed to encode masked/degraded metadata

    @property
    def age_fill(self) -> float:
        """age_scaled value given to a missing age (training-fold median, standardised)."""
        c = self.clinical
        return float((c.age_median_ - c.age_mean_) / c.age_scale_)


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
    return FoldData(k=k, inner_k=inner_k, clinical=clinical, **parts)


def environment() -> dict:
    def git(*args):
        """Git output, or None if git is unavailable (never reported as a clean tree)."""
        try:
            p = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True)
        except OSError:
            return None
        return p.stdout.strip() if p.returncode == 0 else None

    status = git("status", "--porcelain", "--", "src", "scripts", "tests")
    folds_file = DATA_DIR / "cv_folds.csv"
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "cv_folds_sha256": hashlib.sha256(folds_file.read_bytes()).hexdigest() if folds_file.exists() else None,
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
    folds = sorted({r["fold"] for r in runs})
    for key in SUMMARY_KEYS:
        v = np.array([r["metrics"][key] for r in runs], dtype=float)
        fold_means = [np.mean([r["metrics"][key] for r in runs if r["fold"] == f]) for f in folds]
        summary[key] = {"mean": float(v.mean()),
                        "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,  # over all (seed, fold) runs
                        "sd_between_folds": float(np.std(fold_means, ddof=1)) if len(folds) > 1 else 0.0,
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
        proba = df[proba_cols].to_numpy()  # check_proba renormalises CSV rounding drift
        pooled[str(seed)] = {m: grouped_bootstrap_ci(y, proba, df["lesion_id"].to_numpy(), SCALAR_METRICS[m], n_boot=n_boot)
                             for m in ("balanced_accuracy", "macro_f1")}
    summary["pooled_oof_by_seed"] = pooled
    return summary


def run_cv(name: str, fit_predict: Callable[[FoldData, int], tuple[np.ndarray, dict]],
           fold_data: list[FoldData], seeds: list[int], out_dir: Path, config: dict,
           predictions_format: str = "csv") -> dict:
    """Run ``fit_predict`` on every (seed, outer fold) and save predictions and results.

    ``fit_predict(fold, seed)`` must train on ``fold.train``, select on
    ``fold.inner`` and return ``(probabilities for fold.outer, selection info)``.
    ``predictions_format="npz"`` (P9) stores the outer-fold probabilities as float32 in a compressed
    predictions.npz instead of the full-precision predictions.csv; the metrics are computed in memory either way.
    """
    if predictions_format not in ("csv", "npz"):
        raise ValueError(f"unknown predictions_format {predictions_format!r}")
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
    if predictions_format == "csv":
        predictions.to_csv(target / "predictions.csv", index=False)  # full precision, so AUROC / log loss can be re-scored
    else:
        text = lambda col: np.asarray(predictions[col].astype(str).tolist(), dtype=str)  # fixed-width, no pickle
        np.savez_compressed(target / "predictions.npz", seed=predictions["seed"].to_numpy(np.int64),
                            fold=predictions["fold"].to_numpy(np.int64), image_id=text("image_id"),
                            lesion_id=text("lesion_id"), y_true=text("y_true"),
                            proba=predictions[[f"p_{c}" for c in CLASSES]].to_numpy(np.float32))
    (target / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def compare(a: dict, b: dict, metric: str) -> dict:
    """Paired comparison A - B with the corrected resampled t-test.

    Every seed reuses the same fold partition, so runs on one fold are not
    independent repeats (they share train, selection and test data). Each
    model's score is therefore averaged over seeds within each outer fold, and
    the test uses the K fold-level differences (J = K, df = K - 1). Seed-to-seed
    spread is reported separately.
    """
    runs_a = {(r["seed"], r["fold"]): r for r in a["runs"]}
    runs_b = {(r["seed"], r["fold"]): r for r in b["runs"]}
    if runs_a.keys() != runs_b.keys():
        raise ValueError(f"{a['experiment']} and {b['experiment']} were run on different (seed, fold) sets")
    folds_a, folds_b = a["environment"].get("cv_folds_sha256"), b["environment"].get("cv_folds_sha256")
    if folds_a and folds_b and folds_a != folds_b:
        raise ValueError(f"{a['experiment']} and {b['experiment']} used different fold files")
    seeds = sorted({s for s, _ in runs_a})
    folds = sorted({f for _, f in runs_a})
    diff = {key: runs_a[key]["metrics"][metric] - runs_b[key]["metrics"][metric] for key in runs_a}
    fold_diffs = [float(np.mean([diff[(s, f)] for s in seeds])) for f in folds]
    seed_sd = float(np.mean([np.std([diff[(s, f)] for s in seeds], ddof=1) for f in folds])) if len(seeds) > 1 else 0.0
    n_train = float(np.mean([r["n_train"] for r in a["runs"]]))
    n_test = float(np.mean([r["n_outer"] for r in a["runs"]]))
    return {"a": a["experiment"], "b": b["experiment"], "metric": metric,
            "a_commit": a["environment"]["git_commit"], "b_commit": b["environment"]["git_commit"],
            "cv_folds_sha256": folds_a or folds_b,
            "fold_differences": fold_diffs, "mean_within_fold_seed_sd": seed_sd, "n_seeds": len(seeds),
            **corrected_resampled_ttest(fold_diffs, n_train=n_train, n_test=n_test)}
