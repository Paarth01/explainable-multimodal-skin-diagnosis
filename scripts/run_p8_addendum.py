"""P8 addendum (post-hoc, descriptive; development data only). Plan: docs/results.md, "P8 addendum: plan".

A1. The prototype's default recoding of "unknown" sex/site to missing, on the development images with sex or site
    recorded "unknown". Each image is scored only by the 3 saved-ensemble members of its own outer fold (out-of-fold).
    Gate: with the recorded metadata, every member reproduces its saved P3 out-of-fold probabilities exactly.
A2. The development melanoma lesions imaged in both vidir_modern and vidir_molemax: P3 out-of-fold mel probabilities.

The test set is not read. Refuses to overwrite runs/p8_addendum.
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

from src.baselines.image_baseline import CLASSES
from src.data.dataset import load_dev, load_folds
from src.models.ensemble import Ensemble
from src.training.cv import environment
from src.training.trainer import predict_proba

OUT = ROOT / "runs" / "p8_addendum"
P3 = ROOT / "runs" / "p3_fusion"
P_COLS = [f"p_{c}" for c in CLASSES]
UNKNOWN = "unknown"


def recode(meta: pd.DataFrame) -> pd.DataFrame:
    """The prototype's default (src/explain/diagnose.py prepare_metadata): sex/site "unknown" -> missing."""
    m = meta.copy()
    for col in ("sex", "localization"):
        m[col] = m[col].astype(object)
        m.loc[m[col].astype(str) == UNKNOWN, col] = None
    return m


def scores(y_true: np.ndarray, p: np.ndarray) -> dict:
    pred = np.array(CLASSES)[p.argmax(1)]
    out = {"accuracy": float((pred == y_true).mean())}
    for c in CLASSES:
        n = int((y_true == c).sum())
        if n:
            out[f"n_{c}"] = n
            out[f"correct_{c}"] = int(((pred == c) & (y_true == c)).sum())
    for c in ("nv", "bkl"):
        out[f"recall_{c}"] = out[f"correct_{c}"] / out[f"n_{c}"]
    return out


def mean_over_seeds(per_seed: dict) -> dict:
    keys = next(iter(per_seed.values())).keys()
    return {k: float(np.mean([s[k] for s in per_seed.values()])) for k in keys}


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite.")
    ens = Ensemble(ROOT / "artifacts" / "attention_ensemble")
    torch.set_num_threads(int(ens.manifest["environment"]["torch_threads"]))
    dev = load_dev()
    folds = load_folds(dev)
    meta = dev.meta.reset_index(drop=True)
    ids = dev.image_id.astype(str)
    saved = {a: pd.read_csv(P3 / a / "predictions.csv").astype({"image_id": str}) for a in ("attention", "fusion_image")}

    # ---------------------------------------------------------------- A1
    unknown = (meta["sex"].astype(str) == UNKNOWN) | (meta["localization"].astype(str) == UNKNOWN)
    gate, rows = [], []
    for (k, seed), member in sorted(ens.members.items()):
        idx = np.flatnonzero(folds == k)
        recorded = meta.iloc[idx].reset_index(drop=True)
        got = predict_proba(member, ens.member_inputs(k, dev.x_img[idx], recorded))
        s3 = saved["attention"][(saved["attention"].seed == seed) & (saved["attention"].fold == k)].set_index("image_id")
        same_ids = set(s3.index) == set(ids[idx]) and len(s3) == len(idx)
        diff = float(np.abs(got - s3.loc[ids[idx], P_COLS].to_numpy()).max()) if same_ids else float("inf")
        gate.append({"fold": int(k), "seed": int(seed), "n_images": int(len(idx)), "max_abs_diff": diff,
                     "passed": bool(same_ids and diff == 0.0)})
        rec = predict_proba(member, ens.member_inputs(k, dev.x_img[idx], recode(recorded)))
        img = saved["fusion_image"][(saved["fusion_image"].seed == seed) & (saved["fusion_image"].fold == k)].set_index("image_id")
        for j in np.flatnonzero(unknown.to_numpy()[idx]):
            i = idx[j]
            rows.append({"seed": int(seed), "fold": int(k), "image_id": ids[i], "lesion_id": str(meta["lesion_id"][i]),
                         "y_true": str(meta["dx"][i]), "sex": str(meta["sex"][i]), "localization": str(meta["localization"][i]),
                         **{f"recorded_{c}": float(got[j, n]) for n, c in enumerate(CLASSES)},
                         **{f"recoded_{c}": float(rec[j, n]) for n, c in enumerate(CLASSES)},
                         **{f"image_only_{c}": float(img.loc[ids[i], f"p_{c}"]) for c in CLASSES}})
    if not all(g["passed"] for g in gate):
        sys.exit("Integrity gate failed: " + json.dumps([g for g in gate if not g["passed"]]) + "; nothing written.")
    pred = pd.DataFrame(rows)
    first = pred[pred.seed == pred.seed.min()]
    field = first.apply(lambda r: "both" if r.sex == UNKNOWN and r.localization == UNKNOWN
                        else ("sex" if r.sex == UNKNOWN else "site"), axis=1)
    a1 = {"n_images": int(pred.image_id.nunique()),
          "n_by_class": {k: int(v) for k, v in first.y_true.value_counts().items()},
          "n_by_unknown_field": {k: int(v) for k, v in field.value_counts().items()},
          "per_seed": {}, "mean_over_seeds": {}}
    change = {}
    for seed, d in pred.groupby("seed"):
        y = d.y_true.to_numpy()
        P = {cond: d[[f"{cond}_{c}" for c in CLASSES]].to_numpy() for cond in ("recorded", "recoded", "image_only")}
        a1["per_seed"][int(seed)] = {cond: scores(y, p) for cond, p in P.items()}
        t = np.array([CLASSES.index(c) for c in y])
        change[int(seed)] = {
            "share_predicted_class_changed": float((P["recorded"].argmax(1) != P["recoded"].argmax(1)).mean()),
            "mean_change_p_nv": float((P["recoded"][:, CLASSES.index("nv")] - P["recorded"][:, CLASSES.index("nv")]).mean()),
            "mean_change_p_true_class": float((P["recoded"][np.arange(len(t)), t] - P["recorded"][np.arange(len(t)), t]).mean())}
    for cond in ("recorded", "recoded", "image_only"):
        a1["mean_over_seeds"][cond] = mean_over_seeds({s: v[cond] for s, v in a1["per_seed"].items()})
    a1["change_per_seed"] = change
    a1["change_mean_over_seeds"] = mean_over_seeds(change)

    # ---------------------------------------------------------------- A2
    g = meta.groupby("lesion_id")
    lesions = sorted(l for l, d in g if d["dataset"].nunique() > 1 and (d["dx"] == "mel").all())
    a2 = []
    for l in lesions:
        for i in np.flatnonzero(meta["lesion_id"].to_numpy() == l):
            entry = {"lesion_id": l, "image_id": ids[i], "dataset": str(meta["dataset"][i]), "fold": int(folds[i])}
            for a in ("fusion_image", "attention"):
                s = saved[a][saved[a].image_id == ids[i]].sort_values("seed")
                entry[a] = {"p_mel_by_seed": s["p_mel"].tolist(), "p_mel_mean": float(s["p_mel"].mean()),
                            "predicted_by_seed": [CLASSES[j] for j in s[P_COLS].to_numpy().argmax(1)],
                            "predicted_from_seed_mean": CLASSES[int(s[P_COLS].mean().to_numpy().argmax())]}
            a2.append(entry)

    OUT.mkdir(parents=True)
    pred.to_csv(OUT / "predictions.csv", index=False)
    result = {"note": "P8 addendum; post-hoc and descriptive; development data only; plan in docs/results.md.",
              "environment": environment(), "integrity_gate": gate,
              "A1_recoding_on_natural_records": a1, "A2_within_lesion_sources": {"n_lesions": len(lesions), "images": a2}}
    (OUT / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({"gate_passed": len(gate), "A1": a1["mean_over_seeds"], "change": a1["change_mean_over_seeds"],
                      "A2_lesions": len(lesions)}, indent=1))


if __name__ == "__main__":
    main()
