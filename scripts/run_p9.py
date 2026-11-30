"""P9 improvement study runner (plan: docs/results.md, P9). Development cross-validation only; never the test set.

Run in order, from the project root:
  python scripts/run_p9.py --stage a0         # rebuild the 4 P3 arms (F0, recipe R1) through the P9 code: exact gate
  python scripts/run_p9.py --stage factorial  # every feature set x recipe x arm (finished experiments are skipped)
  python scripts/run_p9.py --stage analyse    # A1 tau table, Stage C selection, comparisons, descriptive outputs

Each stage refuses uncommitted changes in src/, scripts/ or tests/ and never overwrites a finished output.
Outputs: runs/p9_improvement/. Full console output: runs/console_logs/p9_runs.log.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "runs" / "p9_improvement"
P3 = ROOT / "runs" / "p3_fusion"
LOG = ROOT / "runs" / "console_logs" / "p9_runs.log"
THREADS = 4
FEATURE_PATHS = ["data/processed/HAM10000/image_features/p9",  # must be committed and unmodified before any stage
                 "data/processed/HAM10000/image_features/dinov2_train_embeddings.npy",
                 "data/processed/HAM10000/image_features/dinov2_validation_embeddings.npy"]
TRAINING_PATHS = ["src/training/cv.py", "src/training/fusion_experiments.py", "src/training/trainer.py",
                  "src/training/p9.py", "src/models", "src/preprocessing", "src/data/dataset.py",
                  "src/data/p9_features.py", "src/baselines/image_baseline.py", "src/evaluation/metrics.py"]


def git(*args) -> str | None:
    import subprocess
    try:
        p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    except OSError:
        return None
    return p.stdout.strip() if p.returncode == 0 else None


def training_code_unchanged_since(commit: str) -> bool:
    import subprocess
    p = subprocess.run(["git", "diff", "--quiet", commit, "HEAD", "--", *TRAINING_PATHS], cwd=ROOT)
    return p.returncode == 0


class Tee:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, data):
        self.stream.write(data)
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def exclusive_json(path: Path, payload: dict) -> None:
    with open(path, "x", encoding="utf-8") as f:
        f.write(json.dumps(payload, indent=1))


def arm_config(arm, fs, recipe_name, prov):
    from src.training.fusion_experiments import D, HEADS
    from src.training.p9 import ARMS, RECIPES
    mode, reliability_mask, mask_p, clinical_off = ARMS[arm]
    return {"mode": mode, "reliability_mask": reliability_mask, "mask_p": mask_p, "clinical_off": clinical_off,
            "d": D, "heads": HEADS, "masking_state": "__MISSING__ (age: training-fold median, flag 0)",
            "feature_set": fs, "feature_provenance": prov, "recipe_name": recipe_name, **RECIPES[recipe_name],
            "loss": "class-weighted cross-entropy", "selection": "early stopping on inner-fold macro-F1",
            "inner_metrics": "balanced accuracy and macro-F1 of the selected model on the inner fold (tau = 0)",
            "predictions": "predictions.npz; proba stored as float32 (metrics computed in float64 before rounding)"}


def folds_for(dev, folds):
    from src.training.cv import prepare_fold
    return [prepare_fold(dev, folds, k) for k in range(int(folds.max()) + 1)]


def stage_a0() -> None:
    import numpy as np
    import pandas as pd
    from src.data.dataset import load_dev, load_folds
    from src.data.p9_features import with_feature_set
    from src.training.cv import run_cv
    from src.training.fusion_experiments import fusion
    from src.training.p9 import ARMS, RECIPES, SEEDS
    gate_path = OUT / "a0_gate.json"
    if gate_path.exists() or (OUT / "F0_R1").exists():
        sys.exit("A0 has already run (runs/p9_improvement/a0_gate.json or F0_R1 exists); refusing to overwrite.")
    dev, prov = with_feature_set(load_dev(), "F0")
    folds = load_folds(dev)
    fold_data = folds_for(dev, folds)
    OUT.mkdir(parents=True, exist_ok=True)
    gate = {}
    for arm, (mode, rel, mask_p, off) in ARMS.items():
        captured = {}
        base = fusion(mode, rel, mask_p, off, recipe=RECIPES["R1"], inner_metrics=True)

        def fit_predict(fd, seed, base=base, captured=captured):
            proba, info = base(fd, seed)
            captured[(seed, fd.k)] = (fd.outer.image_id.astype(str), proba.copy())
            return proba, info
        run_cv(arm, fit_predict, fold_data, SEEDS, OUT / "F0_R1", arm_config(arm, "F0", "R1", prov),
               predictions_format="npz")
        saved = pd.read_csv(P3 / arm / "predictions.csv").astype({"image_id": str})
        cols = [c for c in saved.columns if c.startswith("p_")]
        cells = []
        for (seed, k), (ids, proba) in sorted(captured.items()):
            ref = saved[(saved.seed == seed) & (saved.fold == k)]
            same = ref["image_id"].tolist() == list(ids)
            diff = float(np.abs(ref[cols].to_numpy() - proba).max()) if same else float("inf")
            cells.append({"seed": seed, "fold": k, "same_order": same, "max_abs_diff": diff, "passed": same and diff == 0.0})
        gate[arm] = {"passed": all(c["passed"] for c in cells), "cells": cells}
        log(f"A0 gate {arm}: {'PASS' if gate[arm]['passed'] else 'FAIL'} (max diff {max(c['max_abs_diff'] for c in cells)})")
    passed = all(g["passed"] for g in gate.values())
    exclusive_json(gate_path, {"passed": passed, "rule": "identical image_id order and max |diff| == 0.0 against "
                                                         "runs/p3_fusion/<arm>/predictions.csv for every (seed, fold)",
                               "git_commit": git("rev-parse", "HEAD"), "src_tree": git("rev-parse", "HEAD:src"),
                               "arms": gate})
    if not passed:
        sys.exit("A0 integrity gate FAILED; the study stops (plan, Stage A0).")
    log("A0 integrity gate passed for all 4 arms")


def stage_factorial() -> None:
    from src.data.dataset import load_dev, load_folds
    from src.data.p9_features import FEATURE_SETS, with_feature_set
    from src.training.cv import run_cv
    from src.training.fusion_experiments import fusion
    from src.training.p9 import ARMS, RECIPES, SEEDS, candidate_name
    gate = OUT / "a0_gate.json"
    if not gate.exists() or not json.loads(gate.read_text(encoding="utf-8"))["passed"]:
        sys.exit("Run --stage a0 first; the factorial needs a passed A0 gate.")
    gate_commit = json.loads(gate.read_text(encoding="utf-8"))["git_commit"]

    def check_code():
        if not training_code_unchanged_since(gate_commit):
            sys.exit(f"The training code changed since the A0 gate (commit {gate_commit}); refusing to mix code versions.")

    def finished(t):
        d = OUT / candidate_name(t[0], t[1]) / t[2]
        if not (d / "results.json").exists():
            return False
        try:
            ok = len(json.loads((d / "results.json").read_text(encoding="utf-8"))["runs"]) == 15
        except (ValueError, KeyError):
            ok = False
        if not ok or not (d / "predictions.npz").exists():
            sys.exit(f"{d} is incomplete (an interrupted write?); inspect it before rerunning.")
        return True
    check_code()
    dev = load_dev()
    folds = load_folds(dev)
    todo = [(f, r, a) for f in FEATURE_SETS for r in RECIPES for a in ARMS if (f, r) != ("F0", "R1")]
    done = [t for t in todo if finished(t)]
    log(f"factorial: {len(todo)} experiments, {len(done)} already finished")
    for fs in FEATURE_SETS:
        pending = [(r, a) for r in RECIPES for a in ARMS if (fs, r, a) in todo and (fs, r, a) not in done]
        if not pending:
            continue
        dev_fs, prov = with_feature_set(dev, fs)
        fold_data = folds_for(dev_fs, folds)
        for r, arm in pending:
            target = OUT / candidate_name(fs, r) / arm
            if target.exists():
                sys.exit(f"{target} exists without results.json (an interrupted write?); inspect it before rerunning.")
            mode, rel, mask_p, off = ARMS[arm]
            check_code()  # also covers a commit made during a long session
            log(f"--- {fs} {r} {arm}")
            run_cv(arm, fusion(mode, rel, mask_p, off, recipe=RECIPES[r], inner_metrics=True), fold_data, SEEDS,
                   OUT / candidate_name(fs, r), arm_config(arm, fs, r, prov), predictions_format="npz")
    log("factorial: all experiments finished")


def load_predictions(path: Path):
    import numpy as np
    import pandas as pd
    from src.baselines.image_baseline import CLASSES
    with np.load(path, allow_pickle=False) as z:
        df = pd.DataFrame({"seed": z["seed"], "fold": z["fold"], "image_id": z["image_id"], "lesion_id": z["lesion_id"],
                           "y_true": z["y_true"]})
        proba = z["proba"].astype(np.float64)
    return pd.concat([df, pd.DataFrame(proba, columns=[f"p_{c}" for c in CLASSES])], axis=1)


def stage_analyse() -> None:
    import numpy as np
    import pandas as pd
    from src.baselines.image_baseline import CLASSES
    from src.data.dataset import load_dev, load_folds
    from src.evaluation.metrics import evaluate
    from src.training.cv import environment, summarize
    from src.training.fusion_experiments import compare_families
    from src.training.p9 import (ARMS, CANDIDATES, RECIPES, SEEDS, candidate_name, mel_sensitivity_at_specificity,
                                 select_per_fold, tau_table)
    target = OUT / "analysis.json"
    if target.exists() or (OUT / "procedure").exists():
        sys.exit("The analysis has already run; refusing to overwrite.")
    missing = [(f, r, a) for f, r in CANDIDATES for a in ARMS
               if not (OUT / candidate_name(f, r) / a / "results.json").exists()]
    if missing:
        sys.exit(f"{len(missing)} experiments are not finished; run --stage factorial first.")
    dev = load_dev()
    folds = load_folds(dev)
    fold_ids = list(range(int(folds.max()) + 1))
    meta = dev.meta.assign(image_id=dev.image_id.astype(str)).set_index("image_id")
    proba_cols = [f"p_{c}" for c in CLASSES]
    cls_index = {c: i for i, c in enumerate(CLASSES)}
    priors = {k: np.bincount(dev.y[(folds != k) & (folds != (k + 1) % len(fold_ids))], minlength=len(CLASSES))
              / ((folds != k) & (folds != (k + 1) % len(fold_ids))).sum() for k in fold_ids}
    res = {a: {candidate_name(f, r): json.loads((OUT / candidate_name(f, r) / a / "results.json").read_text())
               for f, r in CANDIDATES} for a in ARMS}
    p3 = {a: json.loads((P3 / a / "results.json").read_text()) for a in ARMS}
    env = environment()
    for a in ARMS:
        for n, rec in res[a].items():
            e = rec["environment"]
            if e["git_dirty"] is not False or e["cv_folds_sha256"] != env["cv_folds_sha256"] \
                    or e["cv_folds_sha256"] != p3[a]["environment"]["cv_folds_sha256"] or len(rec["runs"]) != 15:
                sys.exit(f"{a} {n}: dirty code, a different fold file or missing runs; refusing to analyse.")
    analysis = {"note": "P9; development cross-validation only; plan in docs/results.md", "environment": env}

    # A1: operating points of the P3 members (current features), fixed tau, no selection
    a1 = {}
    for a in ARMS:
        pred = pd.read_csv(P3 / a / "predictions.csv")
        runs = [(g["y_true"].map(cls_index).to_numpy(), g[proba_cols].to_numpy(), priors[k])
                for (s, k), g in pred.groupby(["seed", "fold"])]
        a1[a] = tau_table(runs)
    analysis["A1_tau_table_P3"] = a1

    # Stage C: nested selection per (arm, outer fold) and the procedure's run_cv-format record
    procedures, choices = {}, {}
    out_proc = OUT / "procedure"
    for a in ARMS:
        chosen = select_per_fold(res[a], fold_ids)
        choices[a] = {str(k): {"chosen": c, "scores": sc} for k, (c, sc) in chosen.items()}
        runs, frames = [], []
        for s in SEEDS:
            for k in fold_ids:
                name = chosen[k][0]
                run = next(x for x in res[a][name]["runs"] if x["seed"] == s and x["fold"] == k)
                runs.append({**run, "p9_candidate": name})
                pred = load_predictions(OUT / name / a / "predictions.npz")
                frames.append(pred[(pred.seed == s) & (pred.fold == k)])
        preds = pd.concat(frames, ignore_index=True)
        rec = {"experiment": f"p9_{a}", "config": {"procedure": "P9 Stage C nested selection", "choices": choices[a]},
               "protocol": "development cross-validation (P9 Stage C nested selection over run_cv candidates); "
                           "no held-out result",
               "candidate_commits": sorted({res[a][chosen[k][0]]["environment"]["git_commit"] for k in fold_ids}),
               "seeds": SEEDS, "environment": env, "summary": summarize(runs, preds), "runs": runs}
        procedures[a] = (rec, preds)  # written only after every comparison and descriptive output has succeeded
    analysis["C_choices"] = choices

    # Comparisons (primary family + exploratory secondary)
    results = {f"p9_{a}": procedures[a][0] for a in ARMS}
    results.update({f"p3_{a}": p3[a] for a in ARMS})
    for a in ARMS:
        for f, r in CANDIDATES:
            results[f"{a}@{candidate_name(f, r)}"] = res[a][candidate_name(f, r)]
    primary = [("p9_attention", "p3_attention"), ("p9_concat", "p3_concat")]
    secondary = [("p9_attention", "p9_fusion_image"), ("p9_attention", "p9_concat"),
                 ("p9_attention_maskaug", "p3_attention_maskaug")]
    for a in ARMS:
        secondary += [(f"{a}@{x}_R1", f"{a}@{y}_R1") for x, y in (("F1", "F0"), ("F2", "F1"), ("F3", "F1"),
                                                                     ("F5", "F3"), ("F5", "F4"))]
        secondary += [(f"{a}@F0_{r}", f"{a}@F0_R1") for r in RECIPES if r != "R1"]
    results = {key: {**rec, "experiment": key} for key, rec in results.items()}  # compare() labels rows by this name
    analysis["comparisons"] = compare_families(results, primary, secondary)
    if analysis["comparisons"]["skipped"]:
        sys.exit(f"comparisons were skipped: {analysis['comparisons']['skipped']}; nothing written.")

    # Descriptive outputs: P3 vs P9 procedure, per arm
    desc = {}
    for a in ARMS:
        out = {}
        for label, rec, preds in (("P3", p3[a], pd.read_csv(P3 / a / "predictions.csv")),
                                  ("P9", procedures[a][0], procedures[a][1])):
            sm = rec["summary"]
            sens = [mel_sensitivity_at_specificity(g["y_true"].map(cls_index).to_numpy(), g[proba_cols].to_numpy())
                    for _, g in preds.groupby(["seed", "fold"])]
            src = meta.loc[preds["image_id"].astype(str), "dataset"].to_numpy()
            molemax = preds[(src == "vidir_molemax") & (preds["y_true"] == "mel").to_numpy()]
            molemax_recall = float((molemax[proba_cols].to_numpy().argmax(1) == cls_index["mel"]).mean())
            molemax_n = {"images": int(molemax["image_id"].nunique()), "predictions": int(len(molemax))}
            ens = []
            for k, g in preds.groupby("fold"):
                m = g.groupby("image_id").agg({**{c: "mean" for c in proba_cols}, "y_true": "first"})
                e = evaluate(m["y_true"].map(cls_index).to_numpy(), m[proba_cols].to_numpy())
                ens.append({"balanced_accuracy": e["balanced_accuracy"], "macro_f1": e["macro_f1"], "accuracy": e["accuracy"]})
            out[label] = {"accuracy": sm["accuracy"]["mean"], "balanced_accuracy": sm["balanced_accuracy"]["mean"],
                          "macro_f1": sm["macro_f1"]["mean"], "macro_auroc": sm["macro_auroc"]["mean"],
                          "ece": sm["ece"]["mean"], "mel_recall": sm["per_class_mean"]["mel"]["recall"],
                          "mel_sensitivity_at_0.80_specificity": float(np.mean(sens)),
                          "mel_sensitivity_at_0.80_specificity_sd": float(np.std(sens, ddof=1)),
                          "vidir_molemax_mel_recall_seed_pooled": molemax_recall, "vidir_molemax_mel_n": molemax_n,
                          "three_seed_ensemble_per_outer_fold": {m: float(np.mean([x[m] for x in ens])) for m in ens[0]}}
        desc[a] = out
    analysis["descriptive"] = desc
    analysis["candidates_outer_mean"] = {a: {n: {m: res[a][n]["summary"][m]["mean"] for m in
                                                 ("balanced_accuracy", "macro_f1", "accuracy")}
                                             for n in res[a]} for a in ARMS}
    analysis["candidates_outer_mean_note"] = (
        "descriptive only; each candidate's own outer-fold mean in the fixed CANDIDATES order; the best of these is "
        "optimistically biased (winner's curse) and is never quoted as performance; the P9 estimate is "
        "procedure/<arm>/results.json")
    for a in ARMS:  # written last, after every check and output above has succeeded
        (out_proc / a).mkdir(parents=True)
        exclusive_json(out_proc / a / "results.json", procedures[a][0])
    exclusive_json(target, analysis)
    log("analysis written: " + str(target))
    for a, b in primary:
        log(f"{a} - {b}: {analysis['comparisons']['decisions'].get(f'{a} - {b}')}")


def main() -> None:
    ap = argparse.ArgumentParser(description="P9 improvement study (development CV only).")
    ap.add_argument("--stage", required=True, choices=["a0", "factorial", "analyse"])
    a = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(LOG, "a", encoding="utf-8")
    saved = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = Tee(saved[0], log_file), Tee(saved[1], log_file)
    try:
        import torch
        from src.training.cv import environment
        env = environment()
        if env["git_dirty"] is not False:
            sys.exit("src/, scripts/ or tests/ has uncommitted changes (or git is unavailable); commit first.")
        status = git("status", "--porcelain", "--", *FEATURE_PATHS)
        if status is None or status:
            sys.exit("The P9 feature files (or the F0 files) are uncommitted or modified; commit them first.")
        torch.set_num_threads(THREADS)
        log(f"--- run_p9.py --stage {a.stage}  (commit {env['git_commit']}, torch threads {torch.get_num_threads()})")
        {"a0": stage_a0, "factorial": stage_factorial, "analyse": stage_analyse}[a.stage]()
    except SystemExit as e:
        print(f"EXIT: {e}")
        raise
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        sys.stdout, sys.stderr = saved
        log_file.close()


if __name__ == "__main__":
    main()
