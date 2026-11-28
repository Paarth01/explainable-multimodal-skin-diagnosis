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

from src.data.dataset import load_dev, load_folds
from src.training.cv import prepare_fold, run_cv
from src.training.fusion_experiments import (D, DESCRIPTIVE_METRICS, HEADS, PRIMARY_METRICS, RECIPE,
                                             compare_families, fusion)

MASK_P = 0.25  # fixed a priori, not tuned; its effect is examined in P4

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


def comparisons(results: dict) -> dict:
    """P3 primary/secondary families with the pre-registered decision rule."""
    return compare_families(results, PRIMARY, SECONDARY, decision_rule=__doc__.split("Pre-registered analysis")[1].strip())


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
