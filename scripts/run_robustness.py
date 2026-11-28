"""P4: robustness of the DINOv2 fusion arms to missing / unknown / unseen metadata (test never used).

The 8 metadata-using P3 arms are retrained with identical code and seeds. Their
configuration is read from runs/p3_fusion/<arm>/results.json, so clean predictions
must reproduce P3 exactly (checked and reported). Each trained model is then
evaluated on degraded copies of its evaluation fold (src/evaluation/degradation.py):
joint MCAR degradation of age, sex and site at 25/50/75/100% in each state
(missing, unknown, unseen), plus single-feature 100% conditions. The image-only
reference is P3 fusion_image (metadata cannot affect it).

Pre-registered analysis (fixed before any P4 result existed):
  PRIMARY (H2: does reliability conditioning help beyond masking augmentation?):
    attention_relmask@joint100_<state> - attention_maskaug@joint100_<state>
    for state in missing, unknown, unseen. Same rule as P3: intersection-union on
    balanced accuracy and macro-F1, Holm across these 3 comparisons within each
    metric, SESOI 0.02 for "equivalent", AUROC descriptive.
  SECONDARY (exploratory, uncorrected):
    gated_relmask@joint100_s - gated_maskaug@joint100_s, for each state
    <model>@joint100_s - fusion_image@clean, for every arm and state (graceful
      degradation, H3). "Non-inferior" (descriptive) = 95% CI lower bound > -0.02.
  DESCRIPTIVE: degradation curves (all rates and states) and single-feature conditions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.baselines.image_baseline import CLASSES
from src.data.dataset import load_dev, load_folds
from src.evaluation.degradation import SCALARS, STATES, conditions, evaluate_degraded
from src.training.cv import prepare_fold, run_cv
from src.training.fusion_experiments import SESOI, compare_families, fusion
from src.training.trainer import predict_proba

ARMS = ("concat", "gated", "attention", "concat_maskaug", "gated_maskaug", "attention_maskaug",
        "attention_relmask", "gated_relmask")
PRE_REGISTERED_SEEDS = [0, 1, 2]
PRIMARY = [(f"attention_relmask@joint100_{s}", f"attention_maskaug@joint100_{s}") for s in STATES]
SECONDARY = [(f"gated_relmask@joint100_{s}", f"gated_maskaug@joint100_{s}") for s in STATES] + [
    (f"{arm}@joint100_{s}", "fusion_image@clean") for arm in ARMS for s in STATES] + [
    # amendment (before the full run): partial degradation, where conditioning has something to condition on
    (f"attention_relmask@joint50_{s}", f"attention_maskaug@joint50_{s}") for s in STATES]


def p3_config(p3_dir: Path, arm: str) -> tuple:
    c = json.loads((p3_dir / arm / "results.json").read_text())["config"]
    return c["mode"], c["reliability_mask"], c["mask_p"], c["clinical_off"]


def degradation_extra(model, fd) -> dict:
    rel = [fd.train.clin_names.index(n) for n in ("age_reliable", "sex_reliable", "localization_reliable")]
    return {"degradation": evaluate_degraded(lambda xi, xc: predict_proba(model, (xi, xc)), fd, rel)}


def condition_view(result: dict, condition: str | None, label: str) -> dict:
    """A results-like dict whose run metrics are those of one degradation condition (None = clean)."""
    if condition is None:
        return {**result, "experiment": label}
    runs = [{**r, "metrics": {k: r["selection"]["degradation"][condition][k] for k in SCALARS}}
            for r in result["runs"]]
    per_class = {c: {"recall": float(np.mean([r["selection"]["degradation"][condition]["per_class_recall"][c]
                                              for r in result["runs"]]))} for c in CLASSES}
    return {"experiment": label, "environment": result["environment"], "runs": runs,
            "summary": {"per_class_mean": per_class}}


def clean_reproduction(out_dir: Path, p3_dir: Path) -> dict:
    """Max |probability difference| between P4 clean predictions and P3 predictions, per arm."""
    report = {}
    for arm in ARMS:
        if not (out_dir / arm / "predictions.csv").exists():
            continue
        a, b = (pd.read_csv(d / arm / "predictions.csv") for d in (out_dir, p3_dir))
        b = b[b["seed"].isin(a["seed"].unique())].reset_index(drop=True)  # allow seed-subset runs
        cols = [c for c in a.columns if c.startswith("p_")]
        same_rows = a[["seed", "fold", "image_id"]].equals(b[["seed", "fold", "image_id"]])
        report[arm] = {"same_rows": bool(same_rows),
                       "max_abs_proba_diff": float(np.abs(a[cols].to_numpy() - b[cols].to_numpy()).max()) if same_rows else None}
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "p4_robustness")
    p.add_argument("--p3-dir", type=Path, default=ROOT / "runs" / "p3_fusion")
    args = p.parse_args()

    existing = [a for a in args.arms if (args.out_dir / a / "results.json").exists()]
    if existing:
        sys.exit(f"Results already exist for {existing}; refusing to overwrite. Use a new --out-dir.")

    dev = load_dev()
    folds = load_folds(dev)
    fold_data = [prepare_fold(dev, folds, k) for k in range(int(folds.max()) + 1)]
    for arm in args.arms:
        mode, reliability_mask, mask_p, clinical_off = p3_config(args.p3_dir, arm)
        config = {**json.loads((args.p3_dir / arm / "results.json").read_text())["config"],
                  "p4": {"conditions": {k: list(v) for k, v in conditions().items()},
                         "source_config": f"runs/p3_fusion/{arm}/results.json"}}
        run_cv(arm, fusion(mode, reliability_mask, mask_p, clinical_off, extra=degradation_extra),
               fold_data, args.seeds, args.out_dir, config)

    results = {"fusion_image@clean": condition_view(
        json.loads((args.p3_dir / "fusion_image" / "results.json").read_text()), None, "fusion_image@clean")}
    curves = {}
    for arm in ARMS:
        path = args.out_dir / arm / "results.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        results[f"{arm}@clean"] = condition_view(r, None, f"{arm}@clean")
        for cond in conditions():
            results[f"{arm}@{cond}"] = condition_view(r, cond, f"{arm}@{cond}")
        curves[arm] = {"clean": {k: r["summary"][k]["mean"] for k in SCALARS}}
        for cond in conditions():
            curves[arm][cond] = {k: float(np.mean([x["selection"]["degradation"][cond][k] for x in r["runs"]]))
                                 for k in SCALARS + ("unavailable_fraction",)}

    report = compare_families(results, PRIMARY, SECONDARY,
                              decision_rule=__doc__.split("Pre-registered analysis")[1].strip())
    for c in report["comparisons"]:
        if c["b"] == "fusion_image@clean" and c["metric"] in ("balanced_accuracy", "macro_f1"):
            c["noninferior_to_image_only"] = bool(c["ci95_low"] > -SESOI)  # descriptive, low power (df = 4)
    report["pre_registered_seed_set"] = sorted(args.seeds) == PRE_REGISTERED_SEEDS
    if not report["pre_registered_seed_set"]:
        report["decisions"] = {k: f"not issued: seeds {args.seeds} differ from {PRE_REGISTERED_SEEDS}"
                               for k in report["decisions"]}
    report["clean_reproduction_of_p3"] = clean_reproduction(args.out_dir, args.p3_dir)
    report["fusion_image_clean"] = {k: results["fusion_image@clean"]["summary"][k]["mean"] for k in SCALARS}
    report["curves"] = curves
    (args.out_dir / "comparisons.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Clean reproduction of P3:", json.dumps(report["clean_reproduction_of_p3"]))
    print(f"\nfusion_image (clean) bal_acc {report['fusion_image_clean']['balanced_accuracy']:.4f}")
    print(f"{'arm':20s} {'clean':>7s} " + " ".join(f"{s[:4]}{r:>4d}" for s in STATES for r in (25, 50, 75, 100)))
    for arm, cv in curves.items():
        print(f"{arm:20s} {cv['clean']['balanced_accuracy']:7.4f} "
              + " ".join(f"{cv[f'joint{r}_{s}']['balanced_accuracy']:8.4f}" for s in STATES for r in (25, 50, 75, 100)))
    print()
    for c in report["comparisons"]:
        if c["metric"] == "balanced_accuracy" or c["family"] == "primary":
            holm = f" holm={c['p_holm']:.4f}" if c["p_holm"] is not None else ""
            print(f"[{c['family']}] {c['a']} - {c['b']} [{c['metric']}]: {c['mean_difference']:+.4f} "
                  f"CI [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}] p={c['p_value']:.4f}{holm}")
    print("\nDecisions:", json.dumps(report["decisions"], indent=2))
    for s in report["skipped"]:
        print("SKIPPED:", s)


if __name__ == "__main__":
    main()
