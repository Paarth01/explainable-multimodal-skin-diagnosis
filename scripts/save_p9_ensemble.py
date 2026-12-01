"""P9 Stage D: save the prototype ensemble (attention_maskaug, the pooled P9 choice), development data only.

Plan: docs/results.md, P9, Stage D. The configuration is chosen by the pre-registered pooled rule (highest mean of
inner-fold balanced accuracy and macro-F1 over all 15 cells; src/training/p9.select_pooled). Its 15 members are
rebuilt and each must reproduce its stored factorial out-of-fold probabilities exactly (cast to float32; amendment 1)
before anything is written. The manifest carries the feature pipeline, the caveats (no held-out estimate exists for
this ensemble) and the Stage C development-CV estimate. Writes artifacts/attention_maskaug_ensemble_p9/ via an
.unverified staging folder; refuses to overwrite. The test set is not read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from src.baselines.image_baseline import CLASSES
from src.data.dataset import load_dev, load_folds
from src.data.p9_features import FEATURE_SETS, with_feature_set
from src.feature_extraction.dinov2_multiview import processor_kwargs
from src.models.ensemble import Ensemble, save_ensemble
from src.explain.diagnose import p9_caveats
from src.training.cv import environment, prepare_fold
from src.training.fusion_experiments import D, HEADS, fit_member
from src.training.p9 import ARMS, CANDIDATES, RECIPES, SEEDS, candidate_name, select_pooled
from src.training.trainer import predict_proba

ARM = "attention_maskaug"  # pre-declared prototype arm (plan)
P9 = ROOT / "runs" / "p9_improvement"
OUT = ROOT / "artifacts" / "attention_maskaug_ensemble_p9"
N_BG, BG_SEED = 50, 101  # as the P5 ensemble (P6 background A), drawn from each fold's training rows
LOG = ROOT / "runs" / "console_logs" / "p9_stage_d.log"
INPUTS = ["data/processed/HAM10000/image_features/p9", "runs/p9_improvement",  # must be committed and unmodified
          "data/processed/HAM10000/image_features/dinov2_train_embeddings.npy",
          "data/processed/HAM10000/image_features/dinov2_validation_embeddings.npy"]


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


def main(out: Path = OUT) -> None:
    import subprocess
    staging = out.with_name(out.name + ".unverified")
    if out.exists() or staging.exists():
        sys.exit(f"{out} (or its .unverified staging folder) exists; refusing to overwrite.")
    torch.set_num_threads(4)
    env = environment()
    if env["git_dirty"] is not False:
        sys.exit("src/, scripts/ or tests/ has uncommitted changes; commit first.")
    status = subprocess.run(["git", "status", "--porcelain", "--", *INPUTS], cwd=ROOT, capture_output=True, text=True)
    if status.returncode != 0 or status.stdout.strip():
        sys.exit("The P9 features or runs/p9_improvement are uncommitted or modified; commit them first.")
    res = {candidate_name(f, r): json.loads((P9 / candidate_name(f, r) / ARM / "results.json").read_text(encoding="utf-8"))
           for f, r in CANDIDATES}
    choice, scores = select_pooled(res, list(range(5)))
    fs, recipe = choice.split("_")
    unit, view, cols = FEATURE_SETS[fs]
    if view != "orig":
        sys.exit(f"{choice}: multi-view pipelines are not supported by the prototype")
    analysis = json.loads((P9 / "analysis.json").read_text(encoding="utf-8"))
    est = analysis["descriptive"][ARM]["P9"]
    mode, rel, mask_p, off = ARMS[ARM]
    dev, prov = with_feature_set(load_dev(), fs)
    folds = load_folds(dev)
    with np.load(P9 / choice / ARM / "predictions.npz", allow_pickle=False) as z:
        stored = {"seed": z["seed"], "fold": z["fold"], "image_id": z["image_id"], "proba": z["proba"]}
    fold_info, members, backgrounds, gate = {}, {}, {}, []
    for k in range(int(folds.max()) + 1):
        fd = prepare_fold(dev, folds, k)
        train_idx = np.flatnonzero((folds != k) & (folds != fd.inner_k))
        scaler = StandardScaler().fit(dev.x_img[train_idx])
        if not np.array_equal(scaler.transform(dev.x_img[train_idx]).astype(np.float32), fd.train.x_img):
            sys.exit(f"fold {k}: refitted scaler does not reproduce prepare_fold's training inputs")
        fold_info[k] = {"scaler": scaler, "clinical": fd.clinical, "age_fill": fd.age_fill}
        bg = np.random.default_rng([BG_SEED, k]).choice(len(fd.train), N_BG, replace=False)
        backgrounds[k] = {"image_id": fd.train.image_id[bg], "x_img": fd.train.x_img[bg], "x_clin": fd.train.x_clin[bg]}
        for seed in SEEDS:
            model, _ = fit_member(fd, seed, mode, rel, mask_p, off, recipe=RECIPES[recipe])
            m = (stored["seed"] == seed) & (stored["fold"] == k)
            same = stored["image_id"][m].tolist() == fd.outer.image_id.astype(str).tolist()
            got = predict_proba(model, (fd.outer.x_img, fd.outer.x_clin)).astype(np.float32)
            diff = float(np.abs(got - stored["proba"][m]).max()) if same else float("inf")
            gate.append({"fold": k, "seed": seed, "max_abs_diff_float32": diff, "passed": bool(same and diff == 0.0)})
            print(f"member fold {k} seed {seed}: {'PASS' if gate[-1]['passed'] else 'FAIL'} ({diff})", flush=True)
            members[(k, seed)] = model.eval()
    if not all(g["passed"] for g in gate):
        sys.exit("Integrity gate failed; nothing saved.")
    overrides = processor_kwargs(unit)
    extraction = json.loads((ROOT / "data" / "processed" / "HAM10000" / "image_features" / "p9" /
                             f"dinov2mv_{unit}_orig_train_manifest.json").read_text(encoding="utf-8"))
    edge = overrides["crop_size"]["height"]
    pipeline = {"feature_set": fs, "unit": unit, "crop": edge, "views": ["orig"],
                "representation": "cls" if cols.stop == 768 else "cls+patch_mean",
                "processor_overrides": overrides, "tau": 0.0,
                "layout": extraction["layout"], "view_definition": extraction["view_definition"]}
    caveats = p9_caveats(est["balanced_accuracy"], est["macro_f1"])
    config = {"mode": mode, "reliability_mask": rel, "mask_p": mask_p, "clinical_off": off, "d": D, "heads": HEADS,
              "img_dim": int(dev.x_img.shape[1]), "clin_names": dev.clin_names, "classes": CLASSES}
    info = {"source": f"runs/p9_improvement/{choice}/{ARM} (P9 factorial); rebuilt bit-exactly (float32)",
            "selection": {"rule": "pooled: highest mean over all 15 cells of (inner balanced accuracy + inner macro-F1)/2; "
                                  "ties to the earlier candidate (lower F index, then R1, R2, R3, R4)",
                          "choice": choice, "scores": scores},
            "recipe": {recipe: RECIPES[recipe]}, "feature_provenance": prov, "pipeline": pipeline,
            "oof_predictions": {"file": f"runs/p9_improvement/{choice}/{ARM}/predictions.npz", "dtype": "float32"},
            "development_cv_estimate": {"source": "runs/p9_improvement/analysis.json, descriptive P9 " + ARM,
                                        "balanced_accuracy": est["balanced_accuracy"], "macro_f1": est["macro_f1"],
                                        "note": "nested Stage C procedure, single models; this fixed configuration's own "
                                                "CV score is optimistic and is not quoted"},
            "caveats": caveats, "integrity_gate": gate,
            "background": f"{N_BG} training-fold rows per fold, seed ({BG_SEED}, fold), {fs} features",
            "environment": env,
            "dinov2": {"repo": "facebook/dinov2-base", "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
                       "representation": f"{pipeline['representation']} of a {edge}x{edge} centre crop "
                                         f"(shortest edge {overrides['size']['shortest_edge']})"},
            "caveat": "Members were trained on development data: predictions for development images are not out-of-sample."}
    save_ensemble(staging, config, fold_info, members, backgrounds, info)
    ens = Ensemble(staging)  # round trip: the loaded ensemble reproduces every member exactly
    for k in fold_info:
        idx = np.flatnonzero(folds == k)
        for seed in SEEDS:
            got = predict_proba(ens.members[(k, seed)], ens.member_inputs(k, dev.x_img[idx], dev.meta.iloc[idx])).astype(np.float32)
            m = (stored["seed"] == seed) & (stored["fold"] == k)
            if float(np.abs(got - stored["proba"][m]).max()) != 0.0:
                sys.exit(f"round trip failed for fold {k} seed {seed}; the unverified copy is left at {staging}")
    staging.rename(out)
    print("Saved and verified:", out, "| configuration", choice)


if __name__ == "__main__":
    import traceback
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as log_file:
        saved = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(saved[0], log_file), Tee(saved[1], log_file)
        try:
            main()
        except SystemExit as e:
            print(f"EXIT: {e}")
            raise
        except BaseException:
            traceback.print_exc()
            raise
        finally:
            sys.stdout, sys.stderr = saved
