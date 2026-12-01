"""P12: combined frozen backbones (plan: docs/results.md, "P12 — Combined frozen backbones (DINOv2 + EfficientNet-B0):
plan", approved by the owner on 2026-12-01 and committed before this code). Development cross-validation only.

  G0  rebuild F5_R4 image-only through this code path; it must reproduce the stored P9 predictions exactly
  G1  EfficientNet-B0 embeddings match their manifests and the P3b record
  G2  the stored P3b EfficientNet-B0 predictions come from the committed run and line up with the F5_R4 file
  E1  image-only head on [F5, EfficientNet-B0] (recipe R4) against F5_R4 image-only        (primary 1)
  E2  mean of F5_R4 (seed s) and EfficientNet-B0 (seed s) against mean of F5_R4 seeds s and s+1   (primary 2)
  plus the plan's fixed descriptive secondaries.

Run once from the project root with the project venv:  python scripts/run_p12.py
It refuses to overwrite runs/p12_combined_backbones, refuses on a dirty tree, a library-version mismatch or changed
training code, and stops if a gate fails. There is no dry-run mode; tests/test_p12.py uses synthetic data only.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.baselines.image_baseline import CLASSES  # noqa: E402

OUT_REL = "runs/p12_combined_backbones"
THREADS, P9_COMMIT, P3B_COMMIT = 4, "40f5979", "c33ee96"
F5_PRED = "runs/p9_improvement/F5_R4/fusion_image/predictions.npz"
EFF_PRED = "runs/p3b_backbones/efficientnet_b0/fusion_image/predictions.csv"
EFF_REC = "runs/p3b_backbones/efficientnet_b0/fusion_image/results.json"
H = "data/processed/HAM10000"
ALLOW = [f"{H}/{p}" for p in (
    "train.csv", "validation.csv", "cv_folds.csv", "cv_folds_manifest.json",
    "clinical_features/clinical_features_train.csv", "clinical_features/clinical_features_validation.csv",
    "clinical_features/clinical_preprocessing_manifest.json",
    *[f"image_features/{b}_{s}_{f}" for b in ("dinov2", "efficientnet_b0") for s in ("train", "validation")
      for f in ("embeddings.npy", "index.csv", "manifest.json")],
    *[f"image_features/p9/dinov2mv_s518c518_orig_{s}_{f}" for s in ("train", "validation")
      for f in ("features.npy", "index.csv", "manifest.json")],
)] + [F5_PRED, EFF_PRED, EFF_REC]
MEL = CLASSES.index("mel")
LABELS = {
    "F5_R4": ("F5/R4 was selected on these folds for attention_maskaug (P9 Stage D) and carried over to image-only; its "
              "selection optimism is a larger share of E2's control (100%) than of the mix (50%), and in E1 both sides "
              "contain F5 and R4, so differences may be slightly conservative for the combination (size unknown). Arm "
              "levels are optimistic and are not performance estimates."),
    "E1": ("E1's head has 369,287 parameters against 205,447 for F5_R4 (1.8x, all in the image encoder's first layer): "
           "it cannot separate added information from added capacity or dimension."),
    "E2": ("E2's EfficientNet-B0 member is not matched to F5_R4 on resolution (224 vs 518 px), coverage (57% vs 75%), "
           "recipe (R1 vs R4) or calibration, and is much weaker on its own (P3b): E2 tests adding the stored "
           "EfficientNet-B0 member against adding another F5 seed, not the backbone alone."),
    "all": "post-hoc; development cross-validation only; not a held-out result; the prototype is not changed",
    "under_30": "the under-30 band was chosen knowing the 2026-12-01 audit's preview (P11); not confirmatory",
}


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def install_guard(root: Path = ROOT) -> None:
    """The P11 open-file guard (fails closed, raw and resolved paths) with P12's allow-list and output folder."""
    p11 = load_script("run_p11")
    p11.ALLOW, p11.OUT_REL, p11.P5_RESULTS, p11.ROOT = ALLOW, OUT_REL, "\0", root  # no test path is allowed
    p11.install_guard()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locked_versions() -> dict:
    lock = {}
    for line in (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines():
        if "==" in line and not line.startswith("#"):
            name, version = line.strip().split("==")
            lock[name.lower()] = version
    return lock


def check_environment(p9) -> None:
    import sklearn
    import torch
    lock, got = locked_versions(), {"torch": torch.__version__, "numpy": np.__version__,
                                     "scikit-learn": sklearn.__version__, "pandas": pd.__version__}
    bad = {k: (v, lock.get(k)) for k, v in got.items() if lock.get(k) != v}
    if bad:
        sys.exit(f"Library versions differ from requirements.lock {bad}; use the project .venv.")
    if subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip():
        sys.exit("The working tree is not clean; commit first (the record must point to committed code).")
    if not p9.training_code_unchanged_since(P9_COMMIT):
        sys.exit(f"The training code changed since the P9 runs ({P9_COMMIT}); G0 could not be exact. Refusing.")
    torch.set_num_threads(THREADS)


# ------------------------------------------------------------------ pure helpers (unit-tested on synthetic data)
def late_fusion(f5: np.ndarray, eff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(3, N, 7) per-seed probabilities -> (mix, control): mix[s] = (f5[s] + eff[s]) / 2,
    control[s] = (f5[s] + f5[(s + 1) % 3]) / 2. Both are 2-member averages sharing f5[s]."""
    mix = (f5 + eff) / 2
    control = (f5 + np.roll(f5, -1, axis=0)) / 2
    return mix, control


def stored_arrays(frame: pd.DataFrame, dev_ids: np.ndarray, folds: np.ndarray, y: np.ndarray, name: str):
    """(3, N, 7) float64 probabilities in development order plus the image order per (seed, fold); checks coverage,
    folds and labels (G2 for the EfficientNet file; the F5 file is checked by G0)."""
    if set(frame["seed"].tolist()) != {0, 1, 2}:
        raise ValueError(f"{name}: seeds are not exactly 0-2")
    pos = pd.Series(np.arange(len(dev_ids)), index=dev_ids)
    out, order = np.full((3, len(dev_ids), 7), np.nan), {}
    for s in (0, 1, 2):
        m = frame[frame["seed"] == s]
        if len(m) != len(dev_ids) or m["image_id"].duplicated().any() or set(m["image_id"]) != set(dev_ids):
            raise ValueError(f"{name}: seed {s} does not cover the development pool exactly once")
        rows = pos[m["image_id"]].to_numpy()
        if not (folds[rows] == m["fold"].to_numpy()).all():
            raise ValueError(f"{name}: folds differ from the committed folds")
        if not (np.array(CLASSES)[y[rows]] == m["y_true"].astype(str).to_numpy()).all():
            raise ValueError(f"{name}: labels differ from the development labels")
        out[s, rows] = m[[f"p_{c}" for c in CLASSES]].to_numpy(np.float64)
        for k, g in m.groupby("fold", sort=True):
            order[(s, int(k))] = g["image_id"].tolist()
    return out, order


def g2_checks(p3b: dict, env: dict, eff_frame: pd.DataFrame, f5_frame: pd.DataFrame, ids: np.ndarray,
              folds: np.ndarray, y: np.ndarray):
    """G2: the P3b record's provenance and the alignment of its stored predictions with the F5_R4 file.
    Returns (record_ok, record_values, same_order, error, eff_p, f5_p)."""
    e = p3b.get("environment", {})
    record_ok = {"commit": str(e.get("git_commit") or "").startswith(P3B_COMMIT), "clean": e.get("git_dirty") is False,
                 "folds": e.get("cv_folds_sha256") == env["cv_folds_sha256"], "seeds": p3b.get("seeds") == [0, 1, 2],
                 "runs": len(p3b.get("runs", [])) == 15}
    record_values = {**{k: e.get(k) for k in ("git_commit", "git_dirty", "cv_folds_sha256")},
                     "seeds": p3b.get("seeds"), "n_runs": len(p3b.get("runs", []))}
    try:
        eff_p, eff_order = stored_arrays(eff_frame, ids, folds, y, EFF_PRED)
        f5_p, f5_order = stored_arrays(f5_frame, ids, folds, y, F5_PRED)
    except ValueError as err:
        return record_ok, record_values, False, str(err), None, None
    return record_ok, record_values, eff_order == f5_order, None, eff_p, f5_p


def pooled_secondaries(y: np.ndarray, a: np.ndarray, b: np.ndarray, masks: dict) -> dict:
    """Per seed over all images (pooled over folds), then the mean over seeds of the per-seed differences a - b."""
    from src.evaluation.metrics import expected_calibration_error, per_class_auroc
    rows = {}

    def per_seed(p):
        pred = p.argmax(-1)
        out = {"accuracy": [], "melanoma_recall": [], "top_label_ece": [], "macro_auroc": []}
        out.update({f"melanoma_recall_{k}": [] for k in masks})
        out.update({f"recall_{c}": [] for c in CLASSES})
        for s in range(p.shape[0]):
            out["accuracy"].append(float((pred[s] == y).mean()))
            out["melanoma_recall"].append(float((pred[s][y == MEL] == MEL).mean()))
            out["top_label_ece"].append(expected_calibration_error(y, p[s]))
            out["macro_auroc"].append(float(np.nanmean(list(per_class_auroc(y, p[s]).values()))))
            for k, m in masks.items():
                out[f"melanoma_recall_{k}"].append(float((pred[s][m & (y == MEL)] == MEL).mean()))
            for i, c in enumerate(CLASSES):
                out[f"recall_{c}"].append(float((pred[s][y == i] == i).mean()))
        return out

    pa, pb = per_seed(a), per_seed(b)
    for k in pa:
        rows[k] = round(float(np.mean(np.array(pa[k]) - np.array(pb[k]))), 3)
    rows["n_melanoma_images"] = {"all": int((y == MEL).sum()), **{k: int((m & (y == MEL)).sum()) for k, m in masks.items()}}
    return rows


def pseudo_record(name: str, y: np.ndarray, lesion: np.ndarray, proba: np.ndarray, folds: np.ndarray, template: dict,
                  env: dict, members: dict | None = None) -> dict:
    """A run_cv-format record for stored-prediction averages (E2); n_train / n_outer from the G0 rebuild record."""
    from src.evaluation.metrics import evaluate
    from src.training.cv import summarize
    sizes = {(r["seed"], r["fold"]): r for r in template["runs"]}
    runs, frames = [], []
    for s in range(proba.shape[0]):
        for k in sorted(set(folds.tolist())):
            m = folds == k
            t = sizes[(s, k)]
            runs.append({"seed": s, "fold": k, "inner_fold": t["inner_fold"], "n_train": t["n_train"],
                         "n_inner": t["n_inner"], "n_outer": t["n_outer"], "metrics": evaluate(y[m], proba[s, m])})
            frames.append(pd.concat([pd.DataFrame({"seed": s, "fold": k, "lesion_id": lesion[m], "y_true": np.array(CLASSES)[y[m]]}),
                                     pd.DataFrame(proba[s, m], columns=[f"p_{c}" for c in CLASSES])], axis=1))
    return {"experiment": name, "environment": env, "members": members or {},
            "summary": summarize(runs, pd.concat(frames, ignore_index=True)), "runs": runs}


# ------------------------------------------------------------------ main
def main() -> None:
    out = ROOT / OUT_REL
    if out.exists():
        sys.exit(f"{OUT_REL} exists; refusing to overwrite.")
    p9 = load_script("run_p9")
    p8 = load_script("run_p8_supplementary")  # PIL helpers and plain(); imports only
    check_environment(p9)
    install_guard()
    from src.data.dataset import load_dev, load_folds
    from src.data.p9_features import with_feature_set
    from src.training.cv import environment, run_cv
    from src.training.fusion_experiments import compare_families, fusion
    from src.training.p9 import RECIPES, SEEDS
    lines, t0 = [], time.time()

    def log(msg):
        lines.append(f"[{time.time() - t0:7.1f}s] {msg}")
        print(lines[-1], flush=True)

    env = environment()
    dev = load_dev()
    folds = load_folds(dev)
    ids, y = dev.image_id.astype(str), dev.y
    dev_f5, prov_f5 = with_feature_set(dev, "F5")
    dev_eff = load_dev(backbone="efficientnet_b0")
    if not (np.array_equal(dev_eff.image_id.astype(str), ids) and np.array_equal(dev_eff.y, y)):
        raise ValueError("EfficientNet-B0 rows are not in development order")
    log(f"loaded {len(y)} development images; F5 {dev_f5.x_img.shape[1]} + EfficientNet-B0 {dev_eff.x_img.shape[1]} values")
    gate = {"plan": "docs/results.md, P12 plan (approved 2026-12-01)", "environment": env}

    # G1: EfficientNet-B0 embeddings against their manifests and the P3b record
    p3b = json.loads((ROOT / EFF_REC).read_text(encoding="utf-8"))
    feat_dir = ROOT / H / "image_features"
    g1 = {}
    for part in ("train", "validation"):
        manifest = json.loads((feat_dir / f"efficientnet_b0_{part}_manifest.json").read_text(encoding="utf-8"))
        actual = sha256(feat_dir / f"efficientnet_b0_{part}_embeddings.npy")
        g1[part] = {"sha256": actual, "manifest": manifest["embeddings_sha256"],
                    "p3b_record": p3b["config"]["features"][part]["embeddings_sha256"]}
        g1[part]["passed"] = actual == g1[part]["manifest"] == g1[part]["p3b_record"]
    gate["G1"] = {"passed": all(v["passed"] for v in g1.values()), "partitions": g1}

    # G2: provenance and alignment of the stored EfficientNet-B0 predictions
    eff_frame = pd.read_csv(ROOT / EFF_PRED).astype({"image_id": str})
    with np.load(ROOT / F5_PRED, allow_pickle=False) as z:
        f5_proba = z["proba"].astype(np.float32)
        f5_frame = pd.DataFrame({**{k: z[k] for k in ("seed", "fold", "image_id", "y_true")},
                                 **{f"p_{c}": f5_proba[:, i] for i, c in enumerate(CLASSES)}}).astype({"image_id": str})
    rec_ok, rec_values, same_order, g2_error, eff_p, f5_p = g2_checks(p3b, env, eff_frame, f5_frame, ids, folds, y)
    gate["G2"] = {"passed": all(rec_ok.values()) and same_order and g2_error is None, "record": rec_ok,
                  "record_values": rec_values, "same_image_order_per_seed_fold": same_order, "error": g2_error,
                  "sha256": {EFF_PRED: sha256(ROOT / EFF_PRED), F5_PRED: sha256(ROOT / F5_PRED)}}

    def stop(msg):
        out.mkdir(parents=True, exist_ok=True)
        (out / "gate.json").write_text(json.dumps(gate, indent=1), encoding="utf-8")
        log(msg)
        (out / "log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        sys.exit(msg)

    if not (gate["G1"]["passed"] and gate["G2"]["passed"]):
        stop(f"G1/G2 failed ({gate['G1']['passed']}, {gate['G2']['passed']}); P12 stops.")
    log("G1 and G2 passed")

    # G0: F5_R4 image-only rebuilt through this code path must equal the stored P9 predictions
    def capture(base, store):
        def fit_predict(fd, seed):
            proba, info = base(fd, seed)
            store[(seed, fd.k)] = (fd.outer.image_id.astype(str).tolist(), proba.copy())
            return proba, info
        return fit_predict

    def arm(fs_label, prov):
        cfg = p9.arm_config("fusion_image", "F5", "R4", prov)
        cfg["feature_set"] = fs_label
        return cfg

    base = fusion("image", False, 0.0, False, recipe=RECIPES["R4"], inner_metrics=True)
    out.mkdir(parents=True)
    try:
        train_and_report(out, gate, lines, log, stop, capture, arm, base, p9, p8, dev, dev_f5, dev_eff, prov_f5, g1, folds,
                         ids, y, f5_frame, f5_p, eff_p, rec_values, env, run_cv, compare_families, SEEDS)
    except Exception as err:  # SystemExit from stop() is not caught here
        log(f"{type(err).__name__}: " + str(err).replace(str(ROOT), "."))
        raise
    finally:
        (out / "log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_and_report(out, gate, lines, log, stop, capture, arm, base, p9, p8, dev, dev_f5, dev_eff, prov_f5, g1, folds,
                     ids, y, f5_frame, f5_p, eff_p, rec_values, env, run_cv, compare_families, SEEDS) -> None:
    """G0, E1, E2, comparisons and outputs (split from main() so that log.txt is written whatever happens)."""
    captured = {}
    g0_rec = run_cv("fusion_image", capture(base, captured), p9.folds_for(dev_f5, folds), SEEDS, out / "G0_F5_R4",
                    arm("F5", prov_f5), predictions_format="npz")
    cells = []
    for (s, k), (order, proba) in sorted(captured.items()):
        ref = f5_frame[(f5_frame.seed == s) & (f5_frame.fold == k)]
        same = ref["image_id"].tolist() == order
        diff = float(np.abs(ref[[f"p_{c}" for c in CLASSES]].to_numpy(np.float32) - proba.astype(np.float32)).max()) if same else float("inf")
        cells.append({"seed": s, "fold": k, "same_order": same, "max_abs_diff_float32": diff, "passed": same and diff == 0.0})
    stored_cells = set(zip(f5_frame["seed"].astype(int).tolist(), f5_frame["fold"].astype(int).tolist()))
    gate["G0"] = {"passed": len(cells) == 15 and set(captured) == stored_cells and all(c["passed"] for c in cells),
                  "cells": cells,
                  "rule": "same image order and max |diff| == 0.0 after the float32 cast, every (seed, fold)"}
    if not gate["G0"]["passed"]:
        stop("G0 failed: the F5_R4 rebuild does not reproduce the stored P9 predictions; P12 stops.")
    (out / "gate.json").write_text(json.dumps(gate, indent=1), encoding="utf-8")
    log("G0 passed: F5_R4 image-only reproduced exactly")

    # E1: early fusion
    e1_store = {}
    dev_e1 = dataclasses.replace(dev, x_img=np.concatenate([dev_f5.x_img, dev_eff.x_img], axis=1))
    e1_rec = run_cv("fusion_image", capture(base, e1_store), p9.folds_for(dev_e1, folds), SEEDS,
                    out / "E1_F5_effnet_R4", arm("F5 + efficientnet_b0", {"F5": prov_f5, "efficientnet_b0": g1}),
                    predictions_format="npz")
    log(f"E1 trained: {e1_rec['runs'][0]['selection']['parameters']} parameters (F5_R4: "
        f"{g0_rec['runs'][0]['selection']['parameters']})")

    def oof(store):
        p = np.full((3, len(ids), 7), np.nan)
        pos = pd.Series(np.arange(len(ids)), index=ids)
        for (s, k), (order, proba) in store.items():
            p[s, pos[order].to_numpy()] = proba
        return p

    p_g0, p_e1 = oof(captured), oof(e1_store)

    # E2: late fusion of stored predictions (F5 member verified by G0)
    mix, control = late_fusion(f5_p, eff_p)
    lesion = dev.lesion_id.astype(str)
    eff_member = {EFF_PRED: {"sha256": gate["G2"]["sha256"][EFF_PRED], "producing_commit": rec_values["git_commit"]}}
    f5_member = {F5_PRED: {"sha256": gate["G2"]["sha256"][F5_PRED], "verified_by": "G0 at HEAD",
                           "note": f"training code unchanged since {P9_COMMIT}"}}
    e2_mix = pseudo_record("E2 mix: F5_R4 + EfficientNet-B0", y, lesion, mix, folds, g0_rec, env, {**f5_member, **eff_member})
    e2_ctl = pseudo_record("E2 control: F5_R4 seeds s and s+1", y, lesion, control, folds, g0_rec, env, f5_member)
    records = {"E1 [F5, EfficientNet-B0] image-only": {**e1_rec, "experiment": "E1 [F5, EfficientNet-B0] image-only"},
               "F5_R4 image-only (G0 rebuild)": {**g0_rec, "experiment": "F5_R4 image-only (G0 rebuild)"},
               "E2 mix": {**e2_mix, "experiment": "E2 mix"}, "E2 control": {**e2_ctl, "experiment": "E2 control"}}
    comparisons = compare_families(records, primary=[("E1 [F5, EfficientNet-B0] image-only", "F5_R4 image-only (G0 rebuild)"),
                                                     ("E2 mix", "E2 control")], secondary=[])
    comparisons["note"] = ("Primary decisions use balanced accuracy and macro-F1 (Holm m = 2). The macro_auroc rows "
                           "(family primary_descriptive) are a by-product of compare_families: per the plan, macro-AUROC is "
                           "descriptive only and is reported in results.json 'secondary'; their p values and intervals are "
                           "not reported. per_class_recall_difference here is fold-averaged (4 decimals) and is not the "
                           "plan's 7-class table, which is in results.json 'secondary'.")
    (out / "comparisons.json").write_text(json.dumps(comparisons, indent=1), encoding="utf-8")
    if comparisons["skipped"] or len(comparisons["decisions"]) != 2:
        stop(f"comparisons were skipped or decisions are missing ({comparisons['skipped']}); P12 stops.")
    log(f"decisions: {comparisons['decisions']}")

    masks = {"under_30": (dev.meta["age"] < 30).to_numpy(), "vidir_molemax": (dev.meta["dataset"] == "vidir_molemax").to_numpy()}
    R = {"phase": "P12", "plan": gate["plan"], "environment": env, "labels": LABELS,
         "decisions": comparisons["decisions"],
         "secondary": {"note": "descriptive, uncorrected, no p values, no intervals; per seed over all 8,005 out-of-fold "
                               "predictions (macro-AUROC included), mean over seeds of the per-seed differences; 3 decimals. "
                               "recall_<class> is the plan's fixed 7-class table (comparisons.json per_class_recall_difference "
                               "is a fold-averaged by-product and is not the reported table). " + LABELS["under_30"],
                       "E1 - F5_R4": pooled_secondaries(y, p_e1, p_g0, masks),
                       "E2 mix - control": pooled_secondaries(y, mix, control, masks)},
         "arm_levels_optimistic_not_estimates": {k: {m: v["summary"][m]["mean"] for m in ("balanced_accuracy", "macro_f1")}
                                                 for k, v in records.items()},
         "e2_records": {"mix": e2_mix, "control": e2_ctl}}
    (out / "results.json").write_text(json.dumps(p8.plain(R), indent=1), encoding="utf-8")
    log(f"P12 complete: {OUT_REL}")


if __name__ == "__main__":
    main()
