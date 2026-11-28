"""P3 fusion experiments on frozen DINOv2 features, using the shared CV protocol (test never used).

Every model is a FusionNet with the same encoders, head and training recipe as
the P2 image MLP. Only the fusion mechanism and the reliability options differ.

Pre-registered comparisons (fixed before any P3 result existed):
  PRIMARY (synopsis H1; Holm-corrected within each metric):
    attention - fusion_image   does attention fusion beat image-only, same network
    attention - concat         does attention matter beyond concatenation
    concat    - fusion_image   does metadata help with simple fusion
  SECONDARY (reported uncorrected, exploratory):
    gated - fusion_image, fusion_image - image_mlp (P2), and the extension
    controls attention_maskaug - attention, attention_relmask - attention_maskaug,
    concat_maskaug - concat, gated_relmask - gated
Metrics: balanced accuracy and macro-F1 (primary), macro AUROC (secondary).
Robustness to missing metadata is evaluated in P4; these runs use clean data.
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
from src.models.fusion import FusionNet, count_parameters
from src.training.cv import compare, prepare_fold, run_cv
from src.training.trainer import predict_proba, train_classifier

D, HEADS = 128, 4
MASK_P = 0.25  # fixed a priori, not tuned; its effect is examined in P4
RECIPE = {"epochs": 100, "batch_size": 128, "lr": 1e-3, "weight_decay": 1e-4, "patience": 12}  # = P2 image_mlp
TOKENS = ("image", "age", "sex", "site")

EXPERIMENTS = {  # name: (mode, reliability_mask, mask_p)
    "fusion_image": ("image", False, 0.0),
    "fusion_clinical": ("clinical", False, 0.0),
    "concat": ("concat", False, 0.0),
    "gated": ("gated", False, 0.0),
    "attention": ("attention", False, 0.0),
    "concat_maskaug": ("concat", False, MASK_P),
    "attention_maskaug": ("attention", False, MASK_P),
    "attention_relmask": ("attention", True, MASK_P),
    "gated_relmask": ("gated", True, MASK_P),
}
PRIMARY = [("attention", "fusion_image"), ("attention", "concat"), ("concat", "fusion_image")]
SECONDARY = [("gated", "fusion_image"), ("fusion_image", "image_mlp"), ("attention_maskaug", "attention"),
             ("attention_relmask", "attention_maskaug"), ("concat_maskaug", "concat"), ("gated_relmask", "gated")]
METRICS = ("balanced_accuracy", "macro_f1", "macro_auroc")


def attention_summary(model: FusionNet, split) -> dict:
    """Mean attention of the image query over [image, age, sex, site] on the evaluation fold."""
    with torch.inference_mode():
        _, w = model.fuse(torch.tensor(split.x_img), torch.tensor(split.x_clin))
    w = w.numpy().astype(np.float64)
    return {"tokens": list(TOKENS), "overall": w.mean(0).round(4).tolist(),
            "by_true_class": {c: w[split.y == i].mean(0).round(4).tolist() for i, c in enumerate(CLASSES)}}


def fusion(mode: str, reliability_mask: bool, mask_p: float):
    def fit_predict(fd, seed):
        def make():
            return FusionNet(fd.train.clin_names, mode, reliability_mask=reliability_mask, mask_p=mask_p,
                             age_fill=fd.age_fill, d=D, heads=HEADS)
        model, info = train_classifier(make, (fd.train.x_img, fd.train.x_clin), fd.train.y,
                                       (fd.inner.x_img, fd.inner.x_clin), fd.inner.y, seed=seed, **RECIPE)
        info["parameters"] = count_parameters(model)
        info["age_fill"] = fd.age_fill
        if mode == "attention":
            info["attention_on_outer"] = attention_summary(model, fd.outer)
        return predict_proba(model, (fd.outer.x_img, fd.outer.x_clin)), info
    return fit_predict


def comparisons(results: dict) -> list[dict]:
    out = []
    for family, pairs in (("primary", PRIMARY), ("secondary", SECONDARY)):
        pairs = [(a, b) for a, b in pairs if a in results and b in results]
        for metric in METRICS:
            rows = [compare(results[a], results[b], metric) for a, b in pairs]
            adjusted = holm_adjust([r["p_value"] for r in rows]) if family == "primary" and rows else [None] * len(rows)
            for r, (a, b), p_adj in zip(rows, pairs, adjusted):
                pa, pb = results[a]["summary"]["per_class_mean"], results[b]["summary"]["per_class_mean"]
                r.update(family=family, p_holm=p_adj,
                         per_class_recall_difference={c: round(pa[c]["recall"] - pb[c]["recall"], 4) for c in CLASSES})
                out.append(r)
    return out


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
        mode, reliability_mask, mask_p = EXPERIMENTS[name]
        config = {"mode": mode, "reliability_mask": reliability_mask, "mask_p": mask_p, "d": D, "heads": HEADS,
                  "masking_state": "__MISSING__ (age: training median, flag 0)", **RECIPE,
                  "loss": "class-weighted cross-entropy", "selection": "early stopping on inner-fold macro-F1"}
        run_cv(name, fusion(mode, reliability_mask, mask_p), fold_data, args.seeds, args.out_dir, config)

    results = {m: json.loads((args.out_dir / m / "results.json").read_text()) for m in EXPERIMENTS
               if (args.out_dir / m / "results.json").exists()}
    if (args.p2_dir / "image_mlp" / "results.json").exists():
        results["image_mlp"] = json.loads((args.p2_dir / "image_mlp" / "results.json").read_text())

    print(f"\n{'model':20s} {'params':>8s} {'bal_acc':>15s} {'macro_f1':>15s} {'macro_auroc':>15s} {'ece':>7s}")
    for m, r in results.items():
        s = r["summary"]
        params = r["runs"][0]["selection"].get("parameters", "")
        print(f"{m:20s} {params!s:>8s} " + " ".join(f"{s[k]['mean']:.4f}±{s[k]['sd']:.4f}".rjust(15) for k in METRICS)
              + f" {s['ece']['mean']:7.4f}")
    comps = comparisons(results)
    (args.out_dir / "comparisons.json").write_text(json.dumps(comps, indent=2), encoding="utf-8")
    print()
    for c in comps:
        holm = f" holm={c['p_holm']:.4f}" if c["p_holm"] is not None else ""
        print(f"[{c['family']}] {c['a']} - {c['b']} [{c['metric']}]: {c['mean_difference']:+.4f} "
              f"t={c['t']:.2f} p={c['p_value']:.4f}{holm}")


if __name__ == "__main__":
    main()
