"""Save the proposed model (DINOv2 attention fusion, 15 CV members) for inference; development data only.

No FusionNet weights were saved during P3/P5: members were rebuilt by bit-exact retraining. This script
rebuilds the 15 attention members once more, checks every member against its saved P3 out-of-fold
predictions (maximum difference must be 0.0) and only then writes artifacts/attention_ensemble/:
weights, each fold's image scaler and clinical preprocessor, each fold's 50-row Shapley background
(the P6 background A: seed (101, fold), drawn from the fold's training rows) and a hashed manifest.
The saved ensemble (mean of the 15 members) is the P5 test ensemble's construction. The test set is not read.
Refuses to overwrite.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.baselines.image_baseline import CLASSES
from src.data.dataset import load_dev, load_folds
from src.models.ensemble import Ensemble, save_ensemble
from src.training.cv import environment, prepare_fold
from src.training.fusion_experiments import D, HEADS, fit_member
from src.training.trainer import predict_proba

OUT = ROOT / "artifacts" / "attention_ensemble"
P3 = ROOT / "runs" / "p3_fusion" / "attention"
SEEDS = (0, 1, 2)
N_BG, BG_SEED = 50, 101
P_COLS = [f"p_{c}" for c in CLASSES]


def main(out: Path = OUT) -> None:
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite.")
    p3 = json.loads((P3 / "results.json").read_text())
    torch.set_num_threads(int(p3["environment"]["torch_threads"]))
    cfg = p3["config"]
    arm = (cfg["mode"], cfg["reliability_mask"], cfg["mask_p"], cfg["clinical_off"])
    saved = pd.read_csv(P3 / "predictions.csv")
    dev = load_dev()
    folds = load_folds(dev)
    fold_info, members, backgrounds, gate = {}, {}, {}, []
    for k in range(int(folds.max()) + 1):
        fd = prepare_fold(dev, folds, k)
        train_idx = np.flatnonzero((folds != k) & (folds != fd.inner_k))
        scaler = StandardScaler().fit(dev.x_img[train_idx])  # the scaler prepare_fold fits (same rows)
        if not np.array_equal(scaler.transform(dev.x_img[train_idx]).astype(np.float32), fd.train.x_img):
            sys.exit(f"fold {k}: refitted scaler does not reproduce prepare_fold's training inputs")
        fold_info[k] = {"scaler": scaler, "clinical": fd.clinical, "age_fill": fd.age_fill}
        bg = np.random.default_rng([BG_SEED, k]).choice(len(fd.train), N_BG, replace=False)
        backgrounds[k] = {"image_id": fd.train.image_id[bg], "x_img": fd.train.x_img[bg], "x_clin": fd.train.x_clin[bg]}
        for seed in SEEDS:
            model, _ = fit_member(fd, seed, *arm)
            rows = saved[(saved.seed == seed) & (saved.fold == k)]
            same = len(rows) > 0 and rows["image_id"].astype(str).tolist() == fd.outer.image_id.tolist()
            diff = float(np.abs(rows[P_COLS].to_numpy() - predict_proba(model, (fd.outer.x_img, fd.outer.x_clin))).max()) \
                if same else float("inf")
            gate.append({"fold": k, "seed": seed, "max_abs_diff": diff, "passed": bool(same and diff == 0.0)})
            print(f"member fold {k} seed {seed}: {'PASS' if gate[-1]['passed'] else 'FAIL'} ({diff})", flush=True)
            members[(k, seed)] = model.eval()
    if not all(g["passed"] for g in gate):
        sys.exit("Integrity gate failed; nothing saved.")
    config = {"mode": cfg["mode"], "reliability_mask": cfg["reliability_mask"], "mask_p": cfg["mask_p"],
              "clinical_off": cfg["clinical_off"], "d": D, "heads": HEADS, "img_dim": int(dev.x_img.shape[1]),
              "clin_names": dev.clin_names, "classes": CLASSES}
    info = {"source": "runs/p3_fusion/attention (P3, commit 79d4aa3); rebuilt bit-exactly", "integrity_gate": gate,
            "background": f"{N_BG} training-fold rows per fold, seed ({BG_SEED}, fold): the P6 background A",
            "environment": environment(),
            "dinov2": {"repo": "facebook/dinov2-base", "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
                       "representation": "last_hidden_state[:, 0] of 224x224 centre crop (shortest edge 256)"},
            "caveat": "Members were trained on development data: predictions for development images are not out-of-sample."}
    staging = out.with_name(out.name + ".unverified")  # renamed to `out` only after the round trip passes
    if staging.exists():
        sys.exit(f"{staging} exists (an earlier unverified save); inspect or move it aside first.")
    save_ensemble(staging, config, fold_info, members, backgrounds, info)
    # Round trip: the loaded ensemble reproduces every member's out-of-fold probabilities exactly.
    ens = Ensemble(staging)
    for k in fold_info:
        fd = prepare_fold(dev, folds, k)
        idx = np.flatnonzero(folds == k)
        raw_meta = dev.meta.iloc[idx]
        for seed in SEEDS:
            got = predict_proba(ens.members[(k, seed)], ens.member_inputs(k, dev.x_img[idx], raw_meta))
            want = saved[(saved.seed == seed) & (saved.fold == k)][P_COLS].to_numpy()
            if float(np.abs(got - want).max()) != 0.0:
                sys.exit(f"round trip failed for fold {k} seed {seed}; the unverified copy is left at {staging}")
    staging.rename(out)
    print("Saved and verified:", out)


if __name__ == "__main__":
    main()
