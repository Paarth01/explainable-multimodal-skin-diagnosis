"""P2 baselines under the shared CV protocol (5 lesion-grouped folds x seeds; test never used).

Models:
  majority         training-fold class prior for every image (sanity floor)
  image_logreg     class-balanced logistic regression on DINOv2 CLS; C chosen on the inner fold
  clinical_logreg  the same on the 26 clinical features (metadata-only)
  image_mlp        v1 MLP architecture and recipe; early stopping on the inner fold

Results are written to runs/p2_baselines/<model>/ and are never overwritten.
--check-v1 instead verifies that the shared trainer reproduces artifacts/image_baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from src.baselines.image_baseline import CLASSES, MLP
from src.data.dataset import load_dev, load_folds, load_split
from src.training.cv import compare, prepare_fold, run_cv
from src.training.trainer import predict_proba, train_classifier

C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
MLP_RECIPE = {"hidden": 256, "epochs": 100, "batch_size": 128, "lr": 1e-3, "weight_decay": 1e-4, "patience": 12}


def majority(fd, seed):
    prior = np.bincount(fd.train.y, minlength=len(CLASSES)) / len(fd.train.y)
    return np.tile(prior, (len(fd.outer), 1)), {"train_prior": prior.round(6).tolist()}


def logreg(feature: str):
    def fit_predict(fd, seed):
        X = {part: getattr(getattr(fd, part), feature) for part in ("train", "inner", "outer")}
        grid, best = {}, None
        for C in C_GRID:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X["train"], fd.train.y)
            score = float(f1_score(fd.inner.y, clf.predict(X["inner"]), average="macro", zero_division=0))
            grid[str(C)] = {"inner_macro_f1": score,
                            "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught)}
            if best is None or score > best[0]:
                best = (score, C, clf)
        _, C, clf = best
        if list(clf.classes_) != list(range(len(CLASSES))):
            raise RuntimeError("Unexpected class order in logistic regression")
        return clf.predict_proba(X["outer"]), {"selected_C": C, "grid": grid}
    return fit_predict


def image_mlp(fd, seed):
    recipe = {k: v for k, v in MLP_RECIPE.items() if k != "hidden"}
    model, info = train_classifier(lambda: MLP(MLP_RECIPE["hidden"]), (fd.train.x_img,), fd.train.y,
                                   (fd.inner.x_img,), fd.inner.y, seed=seed, **recipe)
    return predict_proba(model, (fd.outer.x_img,)), info


MODELS = {
    "majority": (majority, {"description": "Predicts the training-fold class prior"}),
    "image_logreg": (logreg("x_img"), {"description": "Logistic regression on standardized DINOv2 CLS",
                                       "class_weight": "balanced", "C_grid": C_GRID, "selection": "inner-fold macro-F1"}),
    "clinical_logreg": (logreg("x_clin"), {"description": "Logistic regression on 26 fold-refitted clinical features",
                                           "class_weight": "balanced", "C_grid": C_GRID, "selection": "inner-fold macro-F1"}),
    "image_mlp": (image_mlp, {"description": "v1 MLP on standardized DINOv2 CLS", **MLP_RECIPE,
                              "loss": "class-weighted cross-entropy", "selection": "early stopping on inner-fold macro-F1"}),
}


def check_v1() -> bool:
    """Shared trainer + v1 MLP on the original split with seed 42 must reproduce the v1 artifacts."""
    train, val = load_split("train"), load_split("validation")
    scaler = StandardScaler().fit(train.x_img)
    xt, xv = (scaler.transform(s.x_img).astype(np.float32) for s in (train, val))
    recipe = {k: v for k, v in MLP_RECIPE.items() if k != "hidden"}
    model, info = train_classifier(lambda: MLP(256), (xt,), train.y, (xv,), val.y, seed=42, **recipe)
    pred = np.array(CLASSES)[predict_proba(model, (xv,)).argmax(1)]

    v1 = pd.read_csv(ROOT / "artifacts" / "image_baseline" / "mlp_validation_predictions.csv")
    v1_training = json.loads((ROOT / "artifacts" / "image_baseline" / "validation_metrics.json").read_text())["models"]["mlp"]["training"]
    checks = {
        "same validation images and order": v1["image_id"].tolist() == val.image_id.tolist(),
        "identical predictions": bool((pred == v1["y_pred"].to_numpy()).all()),
        "same best epoch": info["best_epoch"] == v1_training["best_epoch"],
        "same epochs run": info["epochs_run"] == v1_training["epochs_run"],
        "same best macro-F1": abs(info["best_select_macro_f1"] - v1_training["best_validation_macro_f1"]) < 1e-12,
    }
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    print(f"new: best epoch {info['best_epoch']}, macro-F1 {info['best_select_macro_f1']:.6f}; "
          f"v1: best epoch {v1_training['best_epoch']}, macro-F1 {v1_training['best_validation_macro_f1']:.6f}")
    return all(checks.values())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "p2_baselines")
    p.add_argument("--check-v1", action="store_true")
    args = p.parse_args()

    if args.check_v1:
        sys.exit(0 if check_v1() else 1)

    existing = [m for m in args.models if (args.out_dir / m / "results.json").exists()]
    if existing:
        sys.exit(f"Results already exist for {existing}; refusing to overwrite. Use a new --out-dir.")

    dev = load_dev()
    folds = load_folds(dev)
    fold_data = [prepare_fold(dev, folds, k) for k in range(int(folds.max()) + 1)]
    for name in args.models:
        fit_predict, config = MODELS[name]
        run_cv(name, fit_predict, fold_data, args.seeds, args.out_dir, config)

    results = {m: json.loads((args.out_dir / m / "results.json").read_text())
               for m in MODELS if (args.out_dir / m / "results.json").exists()}
    print(f"\n{'model':16s} {'bal_acc':>15s} {'macro_f1':>15s} {'macro_auroc':>15s} {'ece':>15s}")
    for m, r in results.items():
        s = r["summary"]
        print(f"{m:16s} " + " ".join(f"{s[k]['mean']:.4f}±{s[k]['sd']:.4f}".rjust(15)
                                    for k in ("balanced_accuracy", "macro_f1", "macro_auroc", "ece")))
    if {"image_mlp", "image_logreg"} <= results.keys():
        comparisons = [compare(results["image_mlp"], results["image_logreg"], metric)
                       for metric in ("balanced_accuracy", "macro_f1", "macro_auroc")]
        (args.out_dir / "comparisons.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
        for c in comparisons:
            print(f"{c['a']} - {c['b']} [{c['metric']}]: {c['mean_difference']:+.4f}, t={c['t']:.2f}, p={c['p_value']:.4f}")


if __name__ == "__main__":
    main()
