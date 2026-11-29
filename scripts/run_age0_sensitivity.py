"""P7: sensitivity of the H1 results to treating age 0 as missing (development data only; test never used).

35 development images (28 nv, 5 bkl, 2 vasc; 19 lesions) have age 0; the next-smallest age is 5. The main
analysis kept age 0 as an observed age (age_reliable = 1). Here it is recoded as missing BEFORE each fold's
clinical encoder is fitted, so those rows get the training-fold median age with age_reliable = 0, and the
age mean/SD used for standardisation exclude them.

Arms retrained with the variant (P3 configurations, same code, seeds 0, 1, 2):
  fusion_clinical, concat, attention.  fusion_image ignores metadata, so the P3 run is reused unchanged.

1. Integrity gate: the original members (age as recorded) are rebuilt and must reproduce the P3
   out-of-fold predictions bit for bit; otherwise the run stops before any variant is trained.
2. Primary (pre-registered): the P3 H1 family and decision rule recomputed with the variant arms
   (and the P3 fusion_image arm). Do any of the three decisions change?
3. Descriptive: variant - original per arm (corrected resampled t-test on 5 fold-level differences,
   no decision rule); prediction changes on the 35 age-0 images and on the other 7,970.
Outputs: runs/p7_age0/ (refuses to overwrite).
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import torch

from run_fusion import EXPERIMENTS, comparisons
from src.baselines.image_baseline import CLASSES
from src.data.dataset import Split, load_dev, load_folds
from src.training.cv import compare, environment, prepare_fold, run_cv
from src.training.fusion_experiments import DESCRIPTIVE_METRICS, PRIMARY_METRICS, fit_member, fusion
from src.training.trainer import predict_proba

OUT = ROOT / "runs" / "p7_age0"
P3 = ROOT / "runs" / "p3_fusion"
ARMS = ("fusion_clinical", "concat", "attention")
SEEDS = (0, 1, 2)
N_AGE_ZERO = 35
P_COLS = [f"p_{c}" for c in CLASSES]


def age_zero_as_missing(split: Split) -> Split:
    """Copy of ``split`` whose raw metadata has age 0 replaced by NaN (nothing else changes)."""
    age = pd.to_numeric(split.meta["age"], errors="coerce")
    return replace(split, meta=split.meta.assign(age=age.mask(age == 0)))


def prediction_changes(variant: pd.DataFrame, original: pd.DataFrame, age_zero_ids: set) -> dict:
    """Per-image comparison of two prediction files (same seeds, folds and images)."""
    keys = ["seed", "fold", "image_id"]
    m = variant.merge(original, on=keys, suffixes=("_v", "_o"), validate="one_to_one")
    if len(m) != len(variant) or len(m) != len(original):
        raise ValueError("prediction files do not cover the same (seed, fold, image) rows")
    y = m["y_true_o"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    pv, po = m[[c + "_v" for c in P_COLS]].to_numpy(), m[[c + "_o" for c in P_COLS]].to_numpy()
    rows = np.arange(len(m))
    out = {}
    for name, mask in (("age_zero", m["image_id"].isin(age_zero_ids).to_numpy()),
                       ("other", ~m["image_id"].isin(age_zero_ids).to_numpy())):
        dv, do = pv[mask].argmax(1), po[mask].argmax(1)
        out[name] = {"n_predictions": int(mask.sum()),
                     "n_argmax_changed": int((dv != do).sum()),
                     "fraction_argmax_changed": float((dv != do).mean()),
                     "mean_abs_change_true_class_probability": float(np.abs(pv[rows[mask], y[mask]] - po[rows[mask], y[mask]]).mean()),
                     "max_abs_change_any_probability": float(np.abs(pv[mask] - po[mask]).max()),
                     "accuracy_original": float((do == y[mask]).mean()),
                     "accuracy_variant": float((dv == y[mask]).mean())}
    return out


def seed_reference(result: dict, predictions: pd.DataFrame, age_zero_ids: set) -> dict:
    """Retraining-noise yardstick from an existing run only (no training).

    Every row's age_scaled changes in the variant, so variant members follow different training paths;
    their differences from the original are read against how much a reseed alone moves the same arm.
    approx_null_sd_of_mean_difference = within-fold seed SD * sqrt(2/15): the SD of a 5-fold mean of
    (3-seed mean - 3-seed mean) if the variant behaved like an independent reseed.
    """
    runs = {(r["seed"], r["fold"]): r["metrics"] for r in result["runs"]}
    seeds, folds = sorted({s for s, _ in runs}), sorted({f for _, f in runs})
    metrics = {}
    for m in PRIMARY_METRICS + DESCRIPTIVE_METRICS:
        sd = float(np.mean([np.std([runs[(s, f)][m] for s in seeds], ddof=1) for f in folds]))
        metrics[m] = {"within_fold_seed_sd": sd,
                      "approx_null_sd_of_mean_difference": sd * float(np.sqrt(2 / (len(seeds) * len(folds)))),
                      "seed_pair_5fold_mean_difference": {f"seed{a}-seed{b}": float(np.mean([runs[(a, f)][m] - runs[(b, f)][m]
                                                                                             for f in folds]))
                                                          for a, b in combinations(seeds, 2)}}
    changes = {f"seed{a}_vs_seed{b}": prediction_changes(predictions[predictions.seed == a].assign(seed=0),
                                                         predictions[predictions.seed == b].assign(seed=0), age_zero_ids)
               for a, b in combinations(seeds, 2)}
    return {"metrics": metrics, "prediction_changes_between_seeds": changes}


def primary_rows(report: dict) -> dict:
    """{'a - b': {metric: {mean_difference, ci95_low, ci95_high, p_holm}}} for the primary family."""
    out = {}
    for r in report["comparisons"]:
        if r["family"] == "primary":
            out.setdefault(f"{r['a']} - {r['b']}", {})[r["metric"]] = {
                k: r[k] for k in ("mean_difference", "ci95_low", "ci95_high", "p_value", "p_holm")}
    return out


def main(out: Path = OUT) -> None:
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite.")
    p3 = {a: json.loads((P3 / a / "results.json").read_text()) for a in ARMS + ("fusion_image",)}
    p3_report = json.loads((P3 / "comparisons.json").read_text())
    if comparisons(p3)["decisions"] != p3_report["decisions"]:  # the current code must reproduce the P3 H1 decisions
        sys.exit("comparisons() on the P3 arms does not reproduce the P3 decisions")
    torch.set_num_threads(int(p3["attention"]["environment"]["torch_threads"]))  # bit-exact retraining needs P3's count
    dev = load_dev()
    folds = load_folds(dev)
    age = pd.to_numeric(dev.meta["age"], errors="coerce").to_numpy()
    zero = age == 0
    if int(zero.sum()) != N_AGE_ZERO:
        sys.exit(f"expected {N_AGE_ZERO} age-0 development images, found {int(zero.sum())}")
    age_zero_ids = set(dev.image_id[zero].astype(str))

    # ------------------------------------------------------------------ 1. integrity gate (original coding)
    original = [prepare_fold(dev, folds, k) for k in range(int(folds.max()) + 1)]
    gate = []
    for a in ARMS:
        cfg = p3[a]["config"]
        arm = (cfg["mode"], cfg["reliability_mask"], cfg["mask_p"], cfg["clinical_off"])
        if arm != EXPERIMENTS[a]:
            sys.exit(f"{a}: P3 config {arm} differs from run_fusion.EXPERIMENTS {EXPERIMENTS[a]}")
        saved = pd.read_csv(P3 / a / "predictions.csv")
        for seed in SEEDS:
            for fd in original:
                model, _ = fit_member(fd, seed, *arm)
                rows = saved[(saved.seed == seed) & (saved.fold == fd.k)]
                same = len(rows) > 0 and rows["image_id"].astype(str).tolist() == fd.outer.image_id.tolist()
                diff = float(np.abs(rows[P_COLS].to_numpy() - predict_proba(model, (fd.outer.x_img, fd.outer.x_clin))).max()) \
                    if same else float("inf")
                gate.append({"arm": a, "seed": seed, "fold": fd.k, "max_abs_diff": diff, "passed": bool(same and diff == 0.0)})
                print(f"gate {a} seed {seed} fold {fd.k}: {'PASS' if gate[-1]['passed'] else 'FAIL'} ({diff})", flush=True)
    out.mkdir(parents=True)
    (out / "integrity_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    if not all(g["passed"] for g in gate):
        sys.exit("Integrity gate failed; stopping (record in integrity_gate.json).")

    # ------------------------------------------------------------------ 2. variant: age 0 -> missing
    dev0 = age_zero_as_missing(dev)
    variant = [prepare_fold(dev0, folds, k) for k in range(int(folds.max()) + 1)]
    encoding = []
    for fo, fv in zip(original, variant):
        rel = fo.clinical.get_feature_names_out().index("age_reliable")
        changed = {part: int((getattr(fo, part).x_clin[:, rel] != getattr(fv, part).x_clin[:, rel]).sum())
                   for part in ("train", "inner", "outer")}
        encoding.append({"fold": fo.k, "age_fill_original": fo.age_fill, "age_fill_variant": fv.age_fill,
                         "age_reliable_flipped": changed})
    flipped_outer = sum(e["age_reliable_flipped"]["outer"] for e in encoding)
    if flipped_outer != N_AGE_ZERO:
        sys.exit(f"variant flips age_reliable for {flipped_outer} out-of-fold rows, expected {N_AGE_ZERO}")
    for a in ARMS:
        config = {**p3[a]["config"], "age_zero": "recoded as missing before fitting the clinical encoder (P7)"}
        run_cv(a, fusion(*EXPERIMENTS[a]), variant, list(SEEDS), out, config)

    # ------------------------------------------------------------------ 3. primary: H1 family with the variant
    res = {a: json.loads((out / a / "results.json").read_text()) for a in ARMS}
    res["fusion_image"] = p3["fusion_image"]
    report = comparisons(res)
    (out / "comparisons.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    p3_decisions = p3_report["decisions"]
    if report["skipped"] or not report["primary_family_complete"] or set(report["decisions"]) != set(p3_decisions):
        sys.exit("primary family incomplete; see comparisons.json")
    p3_rows, p7_rows = primary_rows(p3_report), primary_rows(report)
    decisions = {k: {"p3_age_as_recorded": p3_decisions[k], "p7_age_zero_missing": v, "changed": v != p3_decisions[k],
                     "p3_estimates": p3_rows[k], "p7_estimates": p7_rows[k]}
                 for k, v in report["decisions"].items()}

    # ------------------------------------------------------------------ 4. descriptive: variant - original
    deltas = {}
    for a in ARMS:
        deltas[a] = {}
        for m in PRIMARY_METRICS + DESCRIPTIVE_METRICS:
            r = compare(res[a], p3[a], m)
            r["a"], r["b"] = f"{a} (P7, age 0 missing)", f"{a} (P3, age as recorded)"
            deltas[a][m] = r
    p3_pred = {a: pd.read_csv(P3 / a / "predictions.csv") for a in ARMS}
    changes = {a: prediction_changes(pd.read_csv(out / a / "predictions.csv"), p3_pred[a], age_zero_ids) for a in ARMS}
    reference = {a: seed_reference(p3[a], p3_pred[a], age_zero_ids) for a in ARMS}
    within_noise = {a: {m: bool(abs(deltas[a][m]["mean_difference"])
                                < 2 * reference[a]["metrics"][m]["approx_null_sd_of_mean_difference"])
                        for m in PRIMARY_METRICS + DESCRIPTIVE_METRICS} for a in ARMS}
    sensitivity = {
        "environment": environment(),
        "age_zero_images": {"n": N_AGE_ZERO, "by_class": {CLASSES[i]: int(((dev.y == i) & zero).sum())
                                                          for i in range(len(CLASSES)) if ((dev.y == i) & zero).any()},
                            "n_lesions": len(set(np.asarray(dev.lesion_id)[zero]))},
        "encoding_per_fold": encoding,
        "h1_decisions": decisions,
        "robust_decision_labels": not any(d["changed"] for d in decisions.values()),
        "variant_minus_original": deltas,
        "within_retraining_noise": {"rule": "|mean variant - original| < 2 x approx_null_sd_of_mean_difference",
                                    "by_arm": within_noise},
        "prediction_changes": changes,
        "retraining_noise_reference": reference,
    }
    (out / "sensitivity.json").write_text(json.dumps(sensitivity, indent=2), encoding="utf-8")
    print("\nH1 decisions:", json.dumps(decisions, indent=2))
    print("P7 complete:", out)


if __name__ == "__main__":
    main()
