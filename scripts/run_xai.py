"""P6: explainability for the proposed model (DINOv2 + attention fusion), development data only.

The test set is spent (P5) and is never read here. Every explanation is out-of-fold:
an image is explained by the member that held out its fold.

1. Rebuild the 15 attention members (5 folds x 3 seeds), each checked bit-for-bit
   against its saved P3 out-of-fold predictions (at P3's torch thread count).
2. Metadata: exact grouped Shapley values (players image, age, sex, site) of every
   development image's class probabilities. The background is 50 rows of the member's
   training folds (a second, independent background is used for stability).
3. Images: a stratified sample of 49 development images (7 per class, seeded), explained
   by the fold's seed-0 member:
   - EigenCAM (class-agnostic, backbone-level), in both orientations;
   - occlusion (class-specific, 8 x 8 blocks);
   - deletion/insertion faithfulness for occlusion, EigenCAM and random orderings;
   - a randomisation sanity check (untrained head);
   - figures.
Outputs go to runs/p6_xai/ (refuses to overwrite). Pre-registered plan and amendment:
docs/results.md, section P6.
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
import torch
from PIL import Image, ImageDraw
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

from src.baselines.image_baseline import CLASSES
from src.data.dataset import load_dev, load_folds
from src.evaluation.final_test import member_inputs
from src.explain.xai import (GRID, auc, coalition_value, curve_images, dino_tokens, eigencam, exact_group_shapley,
                             load_dinov2, occlude, occlusion_map, overlay, to_blocks)
from src.models.fusion import FusionNet
from src.training.cv import environment, prepare_fold
from src.training.fusion_experiments import D, HEADS, fit_member
from src.training.trainer import predict_proba

OUT = ROOT / "runs" / "p6_xai"
ARM_DIR = ROOT / "runs" / "p3_fusion" / "attention"
SEEDS = (0, 1, 2)
N_BG, BG_SEEDS = 50, (101, 202)        # background size; two independent background draws
PER_CLASS, SAMPLE_SEED = 7, 2026       # image sample: 7 per class
STEPS, RANDOM_HEAD_SEED = 8, 12345
PLAYERS = ("image", "age", "sex", "site")
IMAGES = ROOT / "data" / "raw" / "HAM10000" / "images"
ORDERINGS = ("occlusion", "eigencam", "eigencam_reversed", "random")
BETTER = {"deletion_auc": "lower", "insertion_auc": "higher", "ins_minus_del": "higher"}


def groups(names: list[str]) -> list[list[int]]:
    """Clinical columns of each metadata player; each reliability flag belongs to its own group."""
    idx = {n: i for i, n in enumerate(names)}
    age = [idx["age_scaled"], idx["age_reliable"]]
    sex = [i for n, i in idx.items() if n.startswith("sex__")] + [idx["sex_reliable"]]
    site = [i for n, i in idx.items() if n.startswith("localization__")] + [idx["localization_reliable"]]
    return [age, sex, site]


def bootstrap_mean_ci(x, groups_, n_boot=5000, seed=7):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("non-finite value passed to bootstrap_mean_ci")
    _, gi = np.unique(np.asarray(groups_), return_inverse=True)
    g = gi.max() + 1
    rng = np.random.default_rng(seed)
    sums, counts = np.bincount(gi, weights=x, minlength=g), np.bincount(gi, minlength=g)
    boots = []
    for _ in range(n_boot):
        c = np.bincount(rng.integers(0, g, g), minlength=g)
        boots.append((c * sums).sum() / (c * counts).sum())
    return {"mean": float(x.mean()), "ci95": np.percentile(boots, [2.5, 97.5]).tolist(), "n": int(len(x))}


def label(ci95, better: str) -> str:
    """Pre-registered descriptive label for a (method - random) difference."""
    lo, hi = ci95
    if (better == "lower" and hi < 0) or (better == "higher" and lo > 0):
        return "better than random"
    if (better == "lower" and lo > 0) or (better == "higher" and hi < 0):
        return "worse than random"
    return "not distinguishable from random"


def overall(deletion: str, insertion: str) -> str:
    """Amendment: an ordering is called faithful only if it beats random on BOTH curves."""
    if deletion == insertion == "better than random":
        return "faithful ordering (better than random on both curves)"
    if {deletion, insertion} == {"better than random", "worse than random"}:
        return "mixed (better on one curve, worse on the other: consistent with spatial coherence, not attribution)"
    return "not shown to be faithful"


def main(out: Path = OUT, seeds: tuple = SEEDS, per_class: int = PER_CLASS) -> None:
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite.")
    p3 = json.loads((ARM_DIR / "results.json").read_text())
    config = p3["config"]
    torch.set_num_threads(int(p3["environment"]["torch_threads"]))  # bit-exact retraining needs P3's thread count
    arm = (config["mode"], config["reliability_mask"], config["mask_p"], config["clinical_off"])
    saved = pd.read_csv(ARM_DIR / "predictions.csv")
    p_cols = [f"p_{c}" for c in CLASSES]

    dev = load_dev()
    folds = load_folds(dev)
    grp = groups(dev.clin_names)
    # Preflight (before an hour of compute): the backbone loads and every sampled image exists.
    proc, dino = load_dinov2()
    rng = np.random.default_rng(SAMPLE_SEED)
    sample = np.concatenate([rng.choice(np.flatnonzero(dev.y == i), per_class, replace=False) for i in range(len(CLASSES))])
    missing = [iid for iid in dev.image_id[sample] if not (IMAGES / f"{iid}.jpg").exists()]
    if missing:
        sys.exit(f"missing sampled images: {missing}")
    out.mkdir(parents=True)

    members, gate, fold_data = {}, [], {}
    for k in range(5):
        fd = prepare_fold(dev, folds, k)
        train_idx = np.flatnonzero((folds != k) & (folds != fd.inner_k))
        scaler = StandardScaler().fit(dev.x_img[train_idx])
        fold_data[k] = (fd, scaler)
        for seed in seeds:
            model, _ = fit_member(fd, seed, *arm)
            rows = saved[(saved.seed == seed) & (saved.fold == k)]
            same_rows = rows["image_id"].astype(str).tolist() == fd.outer.image_id.tolist() and len(rows) > 0
            diff = float(np.abs(rows[p_cols].to_numpy() - predict_proba(model, (fd.outer.x_img, fd.outer.x_clin))).max()) \
                if same_rows else float("inf")
            ok = same_rows and diff == 0.0
            gate.append({"fold": k, "seed": seed, "max_abs_diff": diff, "passed": bool(ok)})
            members[(k, seed)] = model
            print(f"member fold {k} seed {seed}: {'PASS' if ok else 'FAIL'} ({diff})", flush=True)
    (out / "integrity_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    if not all(g["passed"] for g in gate):
        sys.exit("Integrity gate failed; stopping (record in integrity_gate.json).")

    # ---------------------------------------------------------------- 2. exact grouped Shapley (metadata + image)
    shap = {}  # (k, seed, bg) -> (4, N, 7)
    for k in range(5):
        fd, _ = fold_data[k]
        for seed in seeds:
            model = members[(k, seed)]
            head = lambda img, clin, m=model: predict_proba(m, (img.astype(np.float32), clin.astype(np.float32)))
            for b, bg_seed in enumerate(BG_SEEDS):
                if b == 1 and seed != 0:
                    continue  # second background only for the seed-0 members (stability across backgrounds)
                bg = np.random.default_rng([bg_seed, k]).choice(len(fd.train), N_BG, replace=False)
                chunks = []
                for a in range(0, len(fd.outer), 200):  # chunked: bounded memory
                    xi, xc = fd.outer.x_img[a:a + 200], fd.outer.x_clin[a:a + 200]
                    value = coalition_value(head, xi, xc, fd.train.x_img[bg], fd.train.x_clin[bg], grp)
                    phi = exact_group_shapley(value, 4)
                    full, empty = value(frozenset(range(4))), value(frozenset())
                    # atol 1e-6 for f(x): tolerates float32 batch-layout noise, catches any row mispairing
                    if not (np.allclose(full, head(xi, xc), atol=1e-6) and np.allclose(phi.sum(0), full - empty, atol=1e-9)):
                        raise RuntimeError(f"Shapley check failed: fold {k} seed {seed} background {b} chunk {a}")
                    chunks.append(phi)
                shap[(k, seed, b)] = np.concatenate(chunks, axis=1)
            print(f"shapley fold {k} seed {seed} done", flush=True)
    np.savez_compressed(out / "shapley_values.npz",
                        **{f"f{k}_s{s}_bg{b}": v for (k, s, b), v in shap.items()},
                        **{f"f{k}_image_ids": fold_data[k][0].outer.image_id.astype(str) for k in range(5)})

    predicted = {(k, s): predict_proba(members[(k, s)], (fold_data[k][0].outer.x_img, fold_data[k][0].outer.x_clin)).argmax(1)
                 for k in range(5) for s in seeds}

    def pooled(seed, b, explain="true"):
        """phi for each development image's TRUE-class probability (or its predicted class), (4, 8005)."""
        phis, meta = [], []
        for k in range(5):
            fd, _ = fold_data[k]
            cls = fd.outer.y if explain == "true" else predicted[(k, seed)]
            phis.append(shap[(k, seed, b)][:, np.arange(len(cls)), cls])
            meta.append(fd.outer.meta.assign(y=fd.outer.y, fold=k))
        return np.concatenate(phis, axis=1), pd.concat(meta, ignore_index=True)

    def summary(seed, b):
        phi, meta = pooled(seed, b, explain="predicted")
        absphi, y = np.abs(phi), meta.y.to_numpy()
        by_class = {c: absphi[:, y == i] for i, c in enumerate(CLASSES)}
        return {
            "mean_abs": dict(zip(PLAYERS, absphi.mean(1).round(5).tolist())),
            "share_of_total_abs": dict(zip(PLAYERS, (absphi.sum(1) / absphi.sum()).round(4).tolist())),
            "mean_abs_by_true_class": {c: dict(zip(PLAYERS, a.mean(1).round(5).tolist())) for c, a in by_class.items()},
            "share_by_true_class": {c: dict(zip(PLAYERS, (a.sum(1) / a.sum()).round(4).tolist())) for c, a in by_class.items()},
        }

    shapley_summary = {
        "players": PLAYERS, "background": f"{N_BG} training-fold rows (interventional)",
        "per_seed": {"explained_output": "probability of the class predicted by the member; background A",
                     **{seed: summary(seed, 0) for seed in seeds}},
        "background_B_seed0": {"explained_output": "probability of the predicted class; background B, seed-0 members",
                               **summary(0, 1)},
    }

    # Shortcut probe: contribution of each metadata group to the nv probability, by recorded category.
    nv = CLASSES.index("nv")

    def probe(seed, b):
        rows = []
        for k in range(5):
            fd, _ = fold_data[k]
            v = shap[(k, seed, b)]
            rows.append(pd.DataFrame({"phi_sex_nv": v[2, :, nv], "phi_site_nv": v[3, :, nv],
                                      "sex": fd.outer.meta["sex"].astype(str).values,
                                      "site": fd.outer.meta["localization"].astype(str).values,
                                      "y": fd.outer.y, "lesion": fd.outer.lesion_id}))
        df = pd.concat(rows, ignore_index=True)

        def ci(col, mask):
            return bootstrap_mean_ci(df[col][mask], df.lesion[mask])

        unknown_site = df.site == "unknown"
        return {
            "site_unknown": ci("phi_site_nv", unknown_site), "site_known": ci("phi_site_nv", ~unknown_site),
            "sex_unknown": ci("phi_sex_nv", df.sex == "unknown"), "sex_known": ci("phi_sex_nv", df.sex != "unknown"),
            "site_by_category": {s: ci("phi_site_nv", df.site == s) for s in sorted(df.site.unique())},
            "sex_by_category": {s: ci("phi_sex_nv", df.sex == s) for s in sorted(df.sex.unique())},
            "site_unknown_by_true_class": {c: ci("phi_site_nv", unknown_site & (df.y == i))
                                           for i, c in enumerate(CLASSES) if (unknown_site & (df.y == i)).any()},
        }

    shapley_summary["nv_probability_shortcut_probe"] = {
        "explained_output": "nv probability; background A unless stated",
        **{seed: probe(seed, 0) for seed in seeds}, "seed0_background_B": probe(0, 1)}

    # Stability (true-class probability): per-image rank agreement across seeds and backgrounds.
    true_phi = {seed: pooled(seed, 0)[0] for seed in seeds}

    def rank_stability(a, b):
        a_abs, b_abs = np.abs(a), np.abs(b)
        rho = np.array([spearmanr(a_abs[:, i], b_abs[:, i])[0] for i in range(a.shape[1])])
        rho_meta = np.array([spearmanr(a_abs[1:, i], b_abs[1:, i])[0] for i in range(a.shape[1])])
        return {"mean_spearman": float(np.nanmean(rho)), "n_nan": int(np.isnan(rho).sum()),
                "mean_spearman_metadata_players": float(np.nanmean(rho_meta)), "n_nan_metadata": int(np.isnan(rho_meta).sum()),
                "top_player_agreement": float(np.mean(a_abs.argmax(0) == b_abs.argmax(0))),
                "image_top_in_both": float(np.mean((a_abs.argmax(0) == 0) & (b_abs.argmax(0) == 0))),
                "per_player_spearman_across_images": {p: float(spearmanr(a[j], b[j])[0]) for j, p in enumerate(PLAYERS)}}

    bg2 = pooled(0, 1)[0]
    shapley_summary["stability"] = {
        "explained_output": "true-class probability",
        "reference": ("4-player Spearman: if the image player is first in both and the 3 metadata players are in random "
                      "order, its expected value is 0.6; the metadata-only Spearman has expected value 0 under random order"),
        **{f"seed{a}_vs_seed{b}": rank_stability(true_phi[a], true_phi[b]) for a, b in combinations(seeds, 2)},
        "background_A_vs_B_seed0": rank_stability(true_phi[0], bg2),
        "background_A_vs_B_seed0_magnitude": {
            "mean_abs_A": dict(zip(PLAYERS, np.abs(true_phi[0]).mean(1).round(5).tolist())),
            "mean_abs_A_minus_B": dict(zip(PLAYERS, np.abs(true_phi[0] - bg2).mean(1).round(5).tolist()))},
    }
    shapley_summary["p3_mean_attention_weights"] = dict(zip(PLAYERS, np.mean(
        [r["selection"]["attention_on_outer"]["weights_overall"] for r in p3["runs"]], axis=0).round(4).tolist()))

    # ---------------------------------------------------------------- 3. image explanations
    cached = dev.x_img
    figs = out / "figures"
    figs.mkdir()
    records, maps = [], {}
    random_head = None
    for n, i in enumerate(sample):
        k = int(folds[i])
        fd, scaler = fold_data[k]
        model = members[(k, 0)]
        row = dev.meta.iloc[[i]].reset_index(drop=True)
        img = Image.open(IMAGES / f"{dev.image_id[i]}.jpg").convert("RGB")
        px = proc(images=[img], return_tensors="pt")["pixel_values"][0]

        def inputs(cls):
            return member_inputs(cls, pd.concat([row] * len(cls), ignore_index=True), scaler, fd.clinical)

        batch1 = torch.stack([px] + [occlude(px, [b]) for b in range(GRID * GRID)])
        tokens = dino_tokens(dino, batch1)
        cls1 = tokens[:, 0]
        p1 = predict_proba(model, inputs(cls1))
        target = int(p1[0].argmax())
        saved_p = saved[(saved.seed == 0) & (saved.image_id == dev.image_id[i])][p_cols].to_numpy()[0]
        cls_diff, proba_diff = float(np.abs(cls1[0] - cached[i]).max()), float(np.abs(p1[0] - saved_p).max())
        if cls_diff > 1e-3 or proba_diff > 1e-4:
            raise RuntimeError(f"{dev.image_id[i]}: image path does not reproduce the cache ({cls_diff}, {proba_diff})")
        occ = occlusion_map(p1[0, target], p1[1:, target])
        eig16, eig_r = eigencam(tokens[0, 1:], return_r=True)
        eig = to_blocks(eig16)
        orders = {"occlusion": np.argsort(-occ.ravel(), kind="stable"), "eigencam": np.argsort(-eig.ravel(), kind="stable"),
                  "random": np.random.default_rng([SAMPLE_SEED, int(i)]).permutation(GRID * GRID)}
        curves = {}
        for name, order in orders.items():
            for mode in ("deletion", "insertion"):
                cls = dino_tokens(dino, curve_images(px, order, STEPS, mode))[:, 0]
                curves[(name, mode)] = predict_proba(model, inputs(cls))[:, target]
        if random_head is None:
            torch.manual_seed(RANDOM_HEAD_SEED)
            random_head = FusionNet(dev.clin_names, config["mode"], reliability_mask=config["reliability_mask"],
                                    mask_p=config["mask_p"], age_fill=fd.age_fill, d=D, heads=HEADS).eval()
        pr = predict_proba(random_head, inputs(cls1))
        occ_random = occlusion_map(pr[0, target], pr[1:, target])
        rec = {"image_id": str(dev.image_id[i]), "lesion_id": str(dev.lesion_id[i]), "true": CLASSES[dev.y[i]],
               "predicted": CLASSES[target], "fold": k, "p_target": float(p1[0, target]),
               "cls_max_abs_diff_vs_cache": cls_diff, "proba_max_abs_diff_vs_saved": proba_diff,
               "eigencam_sign_r": eig_r,
               "spearman_eigencam_vs_occlusion": float(spearmanr(eig.ravel(), occ.ravel())[0]),
               "spearman_occlusion_trained_vs_random_head": float(spearmanr(occ.ravel(), occ_random.ravel())[0]),
               "spearman_abs_occlusion_trained_vs_random_head": float(spearmanr(np.abs(occ).ravel(), np.abs(occ_random).ravel())[0])}
        for (name, mode), c in curves.items():
            rec[f"{mode}_auc_{name}"] = auc(c)
        # Reversed EigenCAM orientation (flipped PC sign): insertion AUC(O) = deletion AUC(reversed O), unit-tested.
        rec["deletion_auc_eigencam_reversed"] = rec["insertion_auc_eigencam"]
        rec["insertion_auc_eigencam_reversed"] = rec["deletion_auc_eigencam"]
        for name in ORDERINGS:
            rec[f"ins_minus_del_{name}"] = rec[f"insertion_auc_{name}"] - rec[f"deletion_auc_{name}"]
        records.append(rec)
        maps[rec["image_id"]] = {"eigencam16": eig16, "occlusion8": occ, "occlusion8_random_head": occ_random,
                                 **{f"curve_{mode}_{name}": c for (name, mode), c in curves.items()}}
        if n % per_class == 0:  # first sampled image of each class: a figure
            crop = (px.permute(1, 2, 0).numpy() * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
            crop = (np.clip(crop, 0, 1) * 255).astype(np.uint8)
            pos = np.clip(occ, 0, None)
            panels = [crop, overlay(crop, eig16), overlay(crop, pos / (pos.max() + 1e-12))]
            canvas = Image.new("RGB", (3 * 224 + 20, 250), "white")
            for j, pnl in enumerate(panels):
                canvas.paste(Image.fromarray(pnl), (j * 234, 26))
            ImageDraw.Draw(canvas).text((4, 4), f"{rec['image_id']}  true={rec['true']}  pred={rec['predicted']}  |  "
                                                "image  |  EigenCAM (class-agnostic)  |  occlusion (class-specific)", fill="black")
            canvas.save(figs / f"{rec['true']}_{rec['image_id']}.png")
        print(f"image {n + 1}/{len(sample)} {rec['image_id']} true={rec['true']} pred={rec['predicted']}", flush=True)

    df = pd.DataFrame(records)
    df.to_csv(out / "image_explanations.csv", index=False)
    np.savez_compressed(out / "image_maps.npz", **{f"{iid}/{k}": v for iid, d in maps.items() for k, v in d.items()})

    def ci(x):
        return bootstrap_mean_ci(x, df.lesion_id)

    faith = {}
    for metric, better in BETTER.items():
        for name in ORDERINGS:
            faith[f"{metric}_{name}"] = ci(df[f"{metric}_{name}"])
        for name in ORDERINGS[:-1]:
            d = ci(df[f"{metric}_{name}"] - df[f"{metric}_random"])
            faith[f"{metric}_{name}_minus_random"] = {**d, "label": label(d["ci95"], better)}
    faith["overall"] = {name: overall(faith[f"deletion_auc_{name}_minus_random"]["label"],
                                      faith[f"insertion_auc_{name}_minus_random"]["label"]) for name in ORDERINGS[:-1]}
    randomisation = ci(df.spearman_occlusion_trained_vs_random_head)
    randomisation["label"] = ("passes (the map depends on the trained head)" if randomisation["ci95"][1] < 0.5
                              else "fails (upper CI bound >= 0.5)")
    results = {
        "environment": environment(), "integrity_gate": gate, "shapley": shapley_summary,
        "images": {"n": int(len(df)), "per_class": per_class, "member_seed": 0, "faithfulness": faith,
                   "eigencam_sign_r_abs": {"median": float(df.eigencam_sign_r.abs().median()),
                                           "n_below_0.1": int((df.eigencam_sign_r.abs() < 0.1).sum()),
                                           "n_below_0.3": int((df.eigencam_sign_r.abs() < 0.3).sum())},
                   "spearman_eigencam_vs_occlusion": ci(df.spearman_eigencam_vs_occlusion),
                   "spearman_occlusion_trained_vs_random_head": randomisation,
                   "spearman_abs_occlusion_trained_vs_random_head": ci(df.spearman_abs_occlusion_trained_vs_random_head),
                   "max_cls_diff_vs_cache": float(df.cls_max_abs_diff_vs_cache.max()),
                   "max_proba_diff_vs_saved": float(df.proba_max_abs_diff_vs_saved.max()),
                   "accuracy_on_sample": float((df.true == df.predicted).mean())},
    }
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("P6 complete:", out)


if __name__ == "__main__":
    main()
