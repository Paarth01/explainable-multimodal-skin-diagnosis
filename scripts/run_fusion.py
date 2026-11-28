"""P3 fusion experiments on frozen DINOv2 features, using the shared CV protocol (test never used).

Every model is a FusionNet trained with the same recipe as P2 image_mlp (AdamW,
class-weighted CE, early stopping on inner-fold macro-F1). Note: FusionNet's
image arm (768->128, head 128->64->7) is smaller than P2 image_mlp
(768->256->128->7), so fusion_image - image_mlp compares two architectures.

Pre-registered analysis (original plan d462957, amended before the full run):
  PRIMARY (synopsis H1): attention - fusion_image, attention - concat, concat - fusion_image.
    Primary metrics: balanced accuracy and macro-F1. Holm correction across the
    3 comparisons within each metric. Decision rule (intersection-union):
      "improvement"  Holm p < 0.05 and mean difference > 0 on BOTH metrics
      "worse"        Holm p < 0.05 and mean difference < 0 on BOTH metrics
      "equivalent"   95% CI within (-SESOI, +SESOI) on BOTH metrics, SESOI = 0.02
      "inconclusive" otherwise
    Macro AUROC, ECE: descriptive only.
  SECONDARY (exploratory, uncorrected): see SECONDARY below.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.baselines.image_baseline import CLASSES
from src.data.dataset import load_dev, load_folds
from src.evaluation.metrics import holm_adjust
from src.models.fusion import FusionNet, attention_contributions, count_parameters
from src.training.cv import compare, prepare_fold, run_cv
from src.training.trainer import predict_proba, train_classifier

D, HEADS = 128, 4
MASK_P = 0.25  # fixed a priori, not tuned; its effect is examined in P4
RECIPE = {"epochs": 100, "batch_size": 128, "lr": 1e-3, "weight_decay": 1e-4, "patience": 12}  # = P2 image_mlp
TOKENS = ("image", "age", "sex", "site")
SESOI = 0.02
PRIMARY_METRICS = ("balanced_accuracy", "macro_f1")
DESCRIPTIVE_METRICS = ("macro_auroc",)

EXPERIMENTS = {  # name: (mode, reliability_mask, mask_p, clinical_off)
    "fusion_image": ("image", False, 0.0, False),
    "fusion_clinical": ("clinical", False, 0.0, False),
    "concat": ("concat", False, 0.0, False),
    "gated": ("gated", False, 0.0, False),
    "attention": ("attention", False, 0.0, False),
    "attention_noclin": ("attention", True, 0.0, True),
    "concat_maskaug": ("concat", False, MASK_P, False),
    "gated_maskaug": ("gated", False, MASK_P, False),
    "attention_maskaug": ("attention", False, MASK_P, False),
    "attention_relmask": ("attention", True, MASK_P, False),
    "gated_relmask": ("gated", True, MASK_P, False),
}
PRIMARY = [("attention", "fusion_image"), ("attention", "concat"), ("concat", "fusion_image")]
SECONDARY = [
    ("attention", "attention_noclin"),        # metadata effect within the attention architecture
    ("attention_noclin", "fusion_image"),     # architecture effect without metadata
    ("gated", "fusion_image"),
    ("fusion_image", "image_mlp"),            # FusionNet image arm vs P2 head (architecture comparison)
    ("attention_maskaug", "attention"),       # cost of masking augmentation on clean data
    ("concat_maskaug", "concat"),
    ("gated_maskaug", "gated"),
    ("attention_relmask", "attention_maskaug"),  # reliability mask beyond augmentation (clean data)
    ("gated_relmask", "gated_maskaug"),
]


def attention_summary(model: FusionNet, split) -> dict:
    """Attention weights of the image query and the size of each token's contribution, on the evaluation fold.

    Weights are not importance: the image also enters through the residual, and
    value-vector norms differ between tokens. Contribution norms show both.
    """
    x_img, x_clin = torch.tensor(split.x_img), torch.tensor(split.x_clin)
    with torch.inference_mode():
        _, w = model.fuse(x_img, x_clin)
    w = w.numpy().astype(np.float64)
    c = attention_contributions(model, x_img, x_clin)
    contrib = c["tokens"].numpy().astype(np.float64)
    return {
        "tokens": list(TOKENS),
        "weights_overall": w.mean(0).round(4).tolist(),
        "weights_by_true_class": {k: w[split.y == i].mean(0).round(4).tolist() for i, k in enumerate(CLASSES)},
        "residual_image_norm_mean": round(float(c["residual"].mean()), 4),
        "token_contribution_norm_mean": contrib.mean(0).round(4).tolist(),
        "out_proj_bias_norm": round(c["bias"], 4),
    }


def fusion(mode: str, reliability_mask: bool, mask_p: float, clinical_off: bool):
    def fit_predict(fd, seed):
        def make():
            return FusionNet(fd.train.clin_names, mode, reliability_mask=reliability_mask, mask_p=mask_p,
                             age_fill=fd.age_fill, clinical_off=clinical_off, d=D, heads=HEADS)
        model, info = train_classifier(make, (fd.train.x_img, fd.train.x_clin), fd.train.y,
                                       (fd.inner.x_img, fd.inner.x_clin), fd.inner.y, seed=seed, **RECIPE)
        info["parameters"] = count_parameters(model)
        info["age_fill"] = fd.age_fill
        if mode == "attention":
            info["attention_on_outer"] = attention_summary(model, fd.outer)
        return predict_proba(model, (fd.outer.x_img, fd.outer.x_clin)), info
    return fit_predict


def decide(rows: dict) -> str:
    """Pre-registered intersection-union decision from the two primary-metric rows of one comparison."""
    b, f = rows["balanced_accuracy"], rows["macro_f1"]
    if all(r["p_holm"] < 0.05 and r["mean_difference"] > 0 for r in (b, f)):
        return "improvement"
    if all(r["p_holm"] < 0.05 and r["mean_difference"] < 0 for r in (b, f)):
        return "worse"
    if all(-SESOI < r["ci95_low"] and r["ci95_high"] < SESOI for r in (b, f)):
        return "equivalent"
    return "inconclusive"


def comparisons(results: dict) -> dict:
    rows, skipped = [], []

    def add(a, b, metric, family):
        try:
            r = compare(results[a], results[b], metric)
        except ValueError as e:
            skipped.append({"a": a, "b": b, "metric": metric, "reason": str(e)})
            return None
        pa, pb = results[a]["summary"]["per_class_mean"], results[b]["summary"]["per_class_mean"]
        r.update(family=family, p_holm=None,
                 per_class_recall_difference={c: round(pa[c]["recall"] - pb[c]["recall"], 4) for c in CLASSES})
        rows.append(r)
        return r

    decisions = {}
    primary_complete = all(a in results and b in results for a, b in PRIMARY)
    for metric in PRIMARY_METRICS + DESCRIPTIVE_METRICS:
        family = "primary" if metric in PRIMARY_METRICS else "primary_descriptive"
        family_rows = [add(a, b, metric, family) for a, b in PRIMARY if a in results and b in results]
        if metric in PRIMARY_METRICS and primary_complete and all(family_rows):
            for r, p in zip(family_rows, holm_adjust([r["p_value"] for r in family_rows])):
                r["p_holm"] = p
    if primary_complete:
        for a, b in PRIMARY:
            by_metric = {r["metric"]: r for r in rows if (r["a"], r["b"]) == (a, b) and r["p_holm"] is not None}
            if set(PRIMARY_METRICS) <= by_metric.keys():
                decisions[f"{a} - {b}"] = decide(by_metric)
    for a, b in SECONDARY:
        if a in results and b in results:
            for metric in PRIMARY_METRICS + DESCRIPTIVE_METRICS:
                add(a, b, metric, "secondary")
    return {"decision_rule": __doc__.split("Pre-registered analysis")[1].strip(), "sesoi": SESOI,
            "primary_family_complete": primary_complete, "decisions": decisions,
            "comparisons": rows, "skipped": skipped}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--models", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "p3_fusion")
    p.add_argument("--p2-dir", type=Path, default=ROOT / "runs" / "p2_baselines")
    args = p.parse_args()

    existing = [m for m in args.models if (args.out_dir / m / "results.json").exists()]
    if existing:
        sys.exit(f"Results already exist for {existing}; refusing to overwrite. Use a new --out-dir.")

    dev = load_dev()
    folds = load_folds(dev)
    fold_data = [prepare_fold(dev, folds, k) for k in range(int(folds.max()) + 1)]
    for name in args.models:
        mode, reliability_mask, mask_p, clinical_off = EXPERIMENTS[name]
        config = {"mode": mode, "reliability_mask": reliability_mask, "mask_p": mask_p, "clinical_off": clinical_off,
                  "d": D, "heads": HEADS, "masking_state": "__MISSING__ (age: training-fold median, flag 0)",
                  **RECIPE, "loss": "class-weighted cross-entropy", "selection": "early stopping on inner-fold macro-F1"}
        run_cv(name, fusion(mode, reliability_mask, mask_p, clinical_off), fold_data, args.seeds, args.out_dir, config)

    results = {m: json.loads((args.out_dir / m / "results.json").read_text()) for m in EXPERIMENTS
               if (args.out_dir / m / "results.json").exists()}
    if (args.p2_dir / "image_mlp" / "results.json").exists():
        results["image_mlp"] = json.loads((args.p2_dir / "image_mlp" / "results.json").read_text())

    print(f"\n{'model':20s} {'params':>8s} {'bal_acc':>15s} {'macro_f1':>15s} {'macro_auroc':>15s} {'ece':>7s}")
    for m, r in results.items():
        s = r["summary"]
        params = r["runs"][0]["selection"].get("parameters", "")
        print(f"{m:20s} {params!s:>8s} " + " ".join(f"{s[k]['mean']:.4f}±{s[k]['sd']:.4f}".rjust(15)
                                                    for k in PRIMARY_METRICS + DESCRIPTIVE_METRICS)
              + f" {s['ece']['mean']:7.4f}")
    report = comparisons(results)
    (args.out_dir / "comparisons.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print()
    for c in report["comparisons"]:
        holm = f" holm={c['p_holm']:.4f}" if c["p_holm"] is not None else ""
        print(f"[{c['family']}] {c['a']} - {c['b']} [{c['metric']}]: {c['mean_difference']:+.4f} "
              f"CI [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}] p={c['p_value']:.4f}{holm}")
    print("\nDecisions:", json.dumps(report["decisions"], indent=2))
    for s in report["skipped"]:
        print("SKIPPED:", s)


if __name__ == "__main__":
    main()
