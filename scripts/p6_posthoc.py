"""P6 post-hoc descriptives requested by the write-up audit (NOT pre-registered).

Reads the committed P6 raw outputs (runs/p6_xai), the P3 saved out-of-fold predictions (for each
image's predicted class) and the development data via load_dev (no test data); trains nothing.
Writes runs/p6_posthoc/results.json (refuses to overwrite).
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.baselines.image_baseline import CLASSES
from src.data.dataset import load_dev

RUN, OUT = ROOT / "runs" / "p6_xai", ROOT / "runs" / "p6_posthoc"
SEEDS, N_PERM = (0, 1, 2), 5


def ranks(x):  # (P, N) -> ranks along players (ties have probability ~0 for continuous phi)
    return np.argsort(np.argsort(x, axis=0), axis=0).astype(float)


def spearman_cols(a, b):
    p = a.shape[0]
    return 1 - 6 * ((ranks(a) - ranks(b)) ** 2).sum(0) / (p * (p * p - 1))


def agreement(a, b):
    """a, b: (4, N) |phi| -> 4-player Spearman, metadata-only Spearman, top-player agreement (per-image means)."""
    return (float(spearman_cols(a, b).mean()), float(spearman_cols(a[1:], b[1:]).mean()),
            float((a.argmax(0) == b.argmax(0)).mean()))


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to overwrite.")
    dev = load_dev()
    pos = {iid: i for i, iid in enumerate(dev.image_id.astype(str))}
    z = np.load(RUN / "shapley_values.npz")
    order = np.concatenate([[pos[i] for i in z[f"f{k}_image_ids"]] for k in range(5)])
    y = dev.y[order]

    def true_phi(seed, b):  # (4, 8005) phi of the true-class probability
        return np.concatenate([z[f"f{k}_s{seed}_bg{b}"][:, np.arange(len(z[f"f{k}_image_ids"])),
                                                       dev.y[[pos[i] for i in z[f"f{k}_image_ids"]]]]
                               for k in range(5)], axis=1)

    phi = {(s, 0): true_phi(s, 0) for s in SEEDS}
    phi[(0, 1)] = true_phi(0, 1)
    out = {"note": "post-hoc, not pre-registered; requested by the write-up audit", "stability_shuffle_reference": {}}
    pairs = {f"seed{a}_vs_seed{b}": ((a, 0), (b, 0)) for a, b in combinations(SEEDS, 2)}
    pairs["background_A_vs_B_seed0"] = ((0, 0), (0, 1))
    for name, (ka, kb) in pairs.items():
        a, b = np.abs(phi[ka]), np.abs(phi[kb])
        null = np.mean([agreement(a, b[:, np.random.default_rng([7, r]).permutation(a.shape[1])]) for r in range(N_PERM)], 0)
        obs = np.array(agreement(a, b))
        keys3 = ("spearman_4", "spearman_metadata", "top_player")
        out["stability_shuffle_reference"][name] = {
            "observed": dict(zip(keys3, obs.tolist())),
            "image_shuffle_null": dict(zip(keys3, null.round(4).tolist())),
            "margin_observed_minus_null": dict(zip(keys3, (obs - null).round(4).tolist()))}
    meta_order = np.argsort(-np.abs(phi[(0, 0)][1:]), axis=0)  # metadata players sorted by |phi|, seed 0
    labels = pd.Series([">".join(("age", "sex", "site")[j] for j in col) for col in meta_order.T])
    out["metadata_order_share_seed0"] = labels.value_counts(normalize=True).round(4).to_dict()

    a, b = phi[(0, 0)], phi[(0, 1)]
    out["background_A_vs_B_seed0_magnitude"] = {
        "ratio_of_means": dict(zip(("image", "age", "sex", "site"), (np.abs(a - b).mean(1) / np.abs(a).mean(1)).round(4).tolist())),
        "median_per_image_relative_change": dict(zip(("image", "age", "sex", "site"),
                                                     np.median(np.abs(a - b) / np.abs(a), axis=1).round(4).tolist()))}

    # predicted-class total departure from the background average (seed 0, background A)
    pred = pd.read_csv(ROOT / "runs" / "p3_fusion" / "attention" / "predictions.csv")
    pred = pred[pred.seed == 0].set_index("image_id")
    p_cols = [f"p_{c}" for c in CLASSES]
    pc = pred.loc[dev.image_id[order].astype(str), p_cols].to_numpy().argmax(1)
    full = np.concatenate([z[f"f{k}_s0_bg0"] for k in range(5)], axis=1)  # (4, N, 7)
    phi_pred = full[:, np.arange(full.shape[1]), pc]
    out["predicted_class_seed0"] = {"mean_abs_total_departure": float(np.abs(phi_pred.sum(0)).mean()),
                                    "mean_abs_phi_image": float(np.abs(phi_pred[0]).mean())}

    meta = dev.meta.iloc[order].reset_index(drop=True)
    unknown = (meta["localization"].astype(str) == "unknown").to_numpy()
    lesions = np.asarray(dev.lesion_id)[order]
    out["unknown_site_records_by_class"] = {
        c: {"records": int((unknown & (y == i)).sum()), "lesions": int(len(set(lesions[unknown & (y == i)])))}
        for i, c in enumerate(CLASSES) if (unknown & (y == i)).any()}
    out["nv_share"] = {"unknown_site": float((y[unknown] == CLASSES.index("nv")).mean()),
                       "development_pool": float((dev.y == CLASSES.index("nv")).mean())}

    r = json.loads((RUN / "results.json").read_text(encoding="utf-8"))
    probe = r["shapley"]["nv_probability_shortcut_probe"]
    keys = ("0", "1", "2", "seed0_background_B")
    signs = {s: [np.sign(probe[k]["site_by_category"][s]["mean"]) for k in keys] for s in probe["0"]["site_by_category"]}
    out["site_direction_across_seeds_and_backgrounds"] = {
        "always_positive": sorted(s for s, v in signs.items() if all(x > 0 for x in v)),
        "always_negative": sorted(s for s, v in signs.items() if all(x < 0 for x in v)),
        "mixed": sorted(s for s, v in signs.items() if not (all(x > 0 for x in v) or all(x < 0 for x in v))),
        "means": {s: [round(probe[k]["site_by_category"][s]["mean"], 4) for k in keys] for s in signs}}

    df = pd.read_csv(RUN / "image_explanations.csv")
    maps = np.load(RUN / "image_maps.npz")
    occ_max = np.array([maps[f"{iid}/occlusion8"].max() for iid in df.image_id])
    occ_min = np.array([maps[f"{iid}/occlusion8"].min() for iid in df.image_id])
    grey = np.array([maps[f"{iid}/curve_deletion_occlusion"][-1] for iid in df.image_id])  # fully occluded image
    low = occ_max < 1e-3
    out["occlusion_maps"] = {
        "n_max_below_0.001": int(low.sum()), "n_no_positive_block": int((occ_max <= 0).sum()),
        "low_drop_maps": [{"image_id": i, "true": t, "predicted": p, "p_target": round(float(pt), 4),
                           "max": float(mx), "min": float(mn)}
                          for i, t, p, pt, mx, mn in zip(df.image_id, df.true, df.predicted, df.p_target, occ_max, occ_min)
                          if mx < 1e-3],
        "n_p_target_ge_0.98": int((df.p_target >= 0.98).sum()),
        "n_p_target_ge_0.98_and_low_drop": int(((df.p_target >= 0.98) & low).sum()),
        "figure_images_max": {f"{t}_{i}": float(m) for t, i, m in zip(df.true, df.image_id, occ_max)
                              if i in set(df.groupby("true").head(1).image_id)}}
    out["occlusion_beats_random_on_both_curves"] = int(((df.deletion_auc_occlusion < df.deletion_auc_random)
                                                        & (df.insertion_auc_occlusion > df.insertion_auc_random)).sum())
    out["grey_image_target_probability_max_per_image_by_predicted_class"] = (
        pd.Series(grey).groupby(df.predicted.values).max().round(4).to_dict())
    out["grey_image_target_probability_by_predicted_class"] = (
        pd.Series(grey).groupby(df.predicted.values).agg(["mean", "count"]).round(4).to_dict(orient="index"))
    out["spearman_eigencam_vs_occlusion_range"] = [float(df.spearman_eigencam_vs_occlusion.min()),
                                                   float(df.spearman_eigencam_vs_occlusion.max())]
    OUT.mkdir(parents=True)
    (OUT / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
