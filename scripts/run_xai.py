"""P6: explainability for the proposed model (DINOv2 + attention fusion), development data only.

The test set is spent (P5) and is never read here. Every explanation is out-of-fold:
an image is explained by the member that held out its fold.

1. Rebuild the 15 attention members (5 folds x 3 seeds), each checked bit-for-bit
   against its saved P3 out-of-fold predictions.
2. Metadata: exact grouped Shapley values (players image, age, sex, site) of every
   development image's class probabilities. The background is 50 rows of the member's
   training folds (a second, independent background is used for stability).
3. Images: a stratified sample of 49 development images (7 per class, seeded), explained
   by the fold's seed-0 member:
   - EigenCAM (class-agnostic, backbone-level);
   - occlusion (class-specific, 8 x 8 blocks);
   - deletion/insertion faithfulness for occlusion, EigenCAM and random orderings;
   - a randomisation sanity check (untrained head);
   - figures.
Outputs go to runs/p6_xai/ (refuses to overwrite).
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


def groups(names: list[str]) -> list[list[int]]:
    """Clinical columns of each metadata player; each reliability flag belongs to its own group."""
    idx = {n: i for i, n in enumerate(names)}
    age = [idx["age_scaled"], idx["age_reliable"]]
    sex = [i for n, i in idx.items() if n.startswith("sex__")] + [idx["sex_reliable"]]
    site = [i for n, i in idx.items() if n.startswith("localization__")] + [idx["localization_reliable"]]
    return [age, sex, site]


def bootstrap_mean_ci(x, groups_, n_boot=5000, seed=7):
    x = np.asarray(x, dtype=np.float64)
    _, gi = np.unique(np.asarray(groups_), return_inverse=True)
    g = gi.max() + 1
    rng = np.random.default_rng(seed)
    sums, counts = np.bincount(gi, weights=x, minlength=g), np.bincount(gi, minlength=g)
    boots = []
    for _ in range(n_boot):
        c = np.bincount(rng.integers(0, g, g), minlength=g)
        boots.append((c * sums).sum() / (c * counts).sum())
    return {"mean": float(x.mean()), "ci95": np.percentile(boots, [2.5, 97.5]).tolist(), "n": int(len(x))}


def main(out: Path = OUT, seeds: tuple = SEEDS, per_class: int = PER_CLASS) -> None:
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite.")
    config = json.loads((ARM_DIR / "results.json").read_text())["config"]
    arm = (config["mode"], config["reliability_mask"], config["mask_p"], config["clinical_off"])
    saved = pd.read_csv(ARM_DIR / "predictions.csv")
    p_cols = [f"p_{c}" for c in CLASSES]

    dev = load_dev()
    folds = load_folds(dev)
    grp = groups(dev.clin_names)
    members, gate, fold_data = {}, [], {}
    for k in range(5):
        fd = prepare_fold(dev, folds, k)
        train_idx = np.flatnonzero((folds != k) & (folds != fd.inner_k))
        scaler = StandardScaler().fit(dev.x_img[train_idx])
        fold_data[k] = (fd, scaler)
        for seed in seeds:
            model, _ = fit_member(fd, seed, *arm)
            rows = saved[(saved.seed == seed) & (saved.fold == k)]
            diff = float(np.abs(rows[p_cols].to_numpy() - predict_proba(model, (fd.outer.x_img, fd.outer.x_clin))).max())
            ok = rows["image_id"].astype(str).tolist() == fd.outer.image_id.tolist() and diff == 0.0
            gate.append({"fold": k, "seed": seed, "max_abs_diff": diff, "passed": bool(ok)})
            members[(k, seed)] = model
            print(f"member fold {k} seed {seed}: {'PASS' if ok else 'FAIL'} ({diff})", flush=True)
    if not all(g["passed"] for g in gate):
        sys.exit("Integrity gate failed; stopping.")

    # ---------------------------------------------------------------- 2. exact grouped Shapley (metadata + image)
    out.mkdir(parents=True)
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
                    value = coalition_value(head, fd.outer.x_img[a:a + 200], fd.outer.x_clin[a:a + 200],
                                            fd.train.x_img[bg], fd.train.x_clin[bg], grp)
                    chunks.append(exact_group_shapley(value, 4))
                shap[(k, seed, b)] = np.concatenate(chunks, axis=1)
            print(f"shapley fold {k} seed {seed} done", flush=True)
    np.savez_compressed(out / "shapley_values.npz",
                        **{f"f{k}_s{s}_bg{b}": v for (k, s, b), v in shap.items()},
                        **{f"f{k}_image_ids": fold_data[k][0].outer.image_id.astype(str) for k in range(5)})

    def pooled(seed, b, explain="true"):
        """phi for each development image's TRUE-class probability (or its predicted class), (4, 8005)."""
        out, meta = [], []
        for k in range(5):
            fd, _ = fold_data[k]
            v = shap[(k, seed, b)]
            if explain == "true":
                cls = fd.outer.y
            else:
                cls = predict_proba(members[(k, seed)], (fd.outer.x_img, fd.outer.x_clin)).argmax(1)
            out.append(v[:, np.arange(len(cls)), cls])
            meta.append(fd.outer.meta.assign(y=fd.outer.y, fold=k))
        return np.concatenate(out, axis=1), pd.concat(meta, ignore_index=True)

    shapley_summary = {"players": PLAYERS, "explained_output": "probability of the class predicted by the member",
                       "background": f"{N_BG} training-fold rows (interventional)", "per_seed": {}}
    for seed in seeds:
        phi, meta = pooled(seed, 0, explain="predicted")
        absphi = np.abs(phi)
        shapley_summary["per_seed"][seed] = {
            "mean_abs": dict(zip(PLAYERS, absphi.mean(1).round(5).tolist())),
            "share_of_total_abs": dict(zip(PLAYERS, (absphi.sum(1) / absphi.sum()).round(4).tolist())),
            "mean_abs_by_true_class": {c: dict(zip(PLAYERS, absphi[:, meta.y.to_numpy() == i].mean(1).round(5).tolist()))
                                       for i, c in enumerate(CLASSES)},
        }
    # Shortcut probe: contribution of each metadata group to the nv probability, recorded "unknown" vs known.
    nv = CLASSES.index("nv")
    probe = {}
    for seed in seeds:
        rows = []
        for k in range(5):
            fd, _ = fold_data[k]
            rows.append(pd.DataFrame({"phi_sex_nv": shap[(k, seed, 0)][2, :, nv], "phi_site_nv": shap[(k, seed, 0)][3, :, nv],
                                      "sex": fd.outer.meta["sex"].values, "site": fd.outer.meta["localization"].values,
                                      "lesion": fd.outer.lesion_id}))
        df = pd.concat(rows, ignore_index=True)
        probe[seed] = {
            "site_unknown": bootstrap_mean_ci(df.phi_site_nv[df.site == "unknown"], df.lesion[df.site == "unknown"]),
            "site_known": bootstrap_mean_ci(df.phi_site_nv[df.site != "unknown"], df.lesion[df.site != "unknown"]),
            "sex_unknown": bootstrap_mean_ci(df.phi_sex_nv[df.sex == "unknown"], df.lesion[df.sex == "unknown"]),
            "sex_known": bootstrap_mean_ci(df.phi_sex_nv[df.sex != "unknown"], df.lesion[df.sex != "unknown"]),
        }
    shapley_summary["nv_probability_shortcut_probe"] = probe
    # Stability: Spearman of the 4 |phi| values per image (true-class probability), across seeds and backgrounds.
    true_phi = {seed: pooled(seed, 0)[0] for seed in seeds}
    def rank_stability(a, b):
        rho = [spearmanr(np.abs(a[:, i]), np.abs(b[:, i]))[0] for i in range(a.shape[1])]
        top = np.mean(np.abs(a).argmax(0) == np.abs(b).argmax(0))
        return {"mean_spearman": float(np.nanmean(rho)), "top_player_agreement": float(top)}
    bg2 = pooled(0, 1)[0]
    shapley_summary["stability"] = {f"seed{a}_vs_seed{b}": rank_stability(true_phi[a], true_phi[b])
                                    for a, b in combinations(seeds, 2)}
    shapley_summary["stability"]["background_A_vs_B_seed0"] = rank_stability(true_phi[0], bg2)
    attn = json.loads((ARM_DIR / "results.json").read_text())["runs"]
    shapley_summary["p3_mean_attention_weights"] = dict(zip(PLAYERS, np.mean(
        [r["selection"]["attention_on_outer"]["weights_overall"] for r in attn], axis=0).round(4).tolist()))

    # ---------------------------------------------------------------- 3. image explanations
    proc, dino = load_dinov2()
    torch.set_num_threads(4)
    rng = np.random.default_rng(SAMPLE_SEED)
    sample = np.concatenate([rng.choice(np.flatnonzero(dev.y == i), per_class, replace=False) for i in range(len(CLASSES))])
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
        x_clin = fd.clinical.transform(row).to_numpy(np.float32)
        img = Image.open(IMAGES / f"{dev.image_id[i]}.jpg").convert("RGB")
        px = proc(images=[img], return_tensors="pt")["pixel_values"][0]

        def probs(pixels, m=model):
            cls = dino_tokens(dino, pixels)[:, 0]
            xi, xc = member_inputs(cls, pd.concat([row] * len(cls), ignore_index=True), scaler, fd.clinical)
            return predict_proba(m, (xi, xc)), cls

        batch1 = torch.stack([px] + [occlude(px, [b]) for b in range(GRID * GRID)])
        tokens = dino_tokens(dino, batch1)
        p1, cls1 = predict_proba(model, member_inputs(tokens[:, 0], pd.concat([row] * len(tokens), ignore_index=True),
                                                      scaler, fd.clinical)), tokens[:, 0]
        target = int(p1[0].argmax())
        saved_p = saved[(saved.seed == 0) & (saved.image_id == dev.image_id[i])][p_cols].to_numpy()[0]
        occ = occlusion_map(p1[0, target], p1[1:, target])
        eig16 = eigencam(tokens[0, 1:])
        eig = to_blocks(eig16)
        orders = {"occlusion": np.argsort(-occ.ravel(), kind="stable"), "eigencam": np.argsort(-eig.ravel(), kind="stable"),
                  "random": np.random.default_rng([SAMPLE_SEED, int(i)]).permutation(GRID * GRID)}
        curves = {}
        for name, order in orders.items():
            for mode in ("deletion", "insertion"):
                imgs = curve_images(px, order, STEPS, mode)
                curves[(name, mode)] = probs(imgs)[0][:, target]
        if random_head is None:
            torch.manual_seed(RANDOM_HEAD_SEED)
            random_head = FusionNet(dev.clin_names, config["mode"], reliability_mask=config["reliability_mask"],
                                    mask_p=config["mask_p"], age_fill=fd.age_fill, d=D, heads=HEADS).eval()
        pr = predict_proba(random_head, member_inputs(cls1, pd.concat([row] * len(cls1), ignore_index=True), scaler, fd.clinical))
        occ_random = occlusion_map(pr[0, target], pr[1:, target])
        rec = {"image_id": str(dev.image_id[i]), "lesion_id": str(dev.lesion_id[i]), "true": CLASSES[dev.y[i]],
               "predicted": CLASSES[target], "fold": k, "p_target": float(p1[0, target]),
               "cls_max_abs_diff_vs_cache": float(np.abs(cls1[0] - cached[i]).max()),
               "proba_max_abs_diff_vs_saved": float(np.abs(p1[0] - saved_p).max()),
               "spearman_eigencam_vs_occlusion": float(spearmanr(eig.ravel(), occ.ravel())[0]),
               "spearman_occlusion_trained_vs_random_head": float(spearmanr(occ.ravel(), occ_random.ravel())[0])}
        for (name, mode), c in curves.items():
            rec[f"{mode}_auc_{name}"] = auc(c)
        records.append(rec)
        maps[rec["image_id"]] = {"eigencam16": eig16, "occlusion8": occ, "occlusion8_random_head": occ_random}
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
    faith = {}
    for mode in ("deletion", "insertion"):
        for name in ("occlusion", "eigencam", "random"):
            faith[f"{mode}_{name}"] = bootstrap_mean_ci(df[f"{mode}_auc_{name}"], df.lesion_id)
        for name in ("occlusion", "eigencam"):
            faith[f"{mode}_{name}_minus_random"] = bootstrap_mean_ci(df[f"{mode}_auc_{name}"] - df[f"{mode}_auc_random"], df.lesion_id)
    results = {
        "environment": environment(), "integrity_gate": gate, "shapley": shapley_summary,
        "images": {"n": int(len(df)), "per_class": per_class, "seeds": list(seeds), "faithfulness": faith,
                   "spearman_eigencam_vs_occlusion": bootstrap_mean_ci(df.spearman_eigencam_vs_occlusion, df.lesion_id),
                   "spearman_occlusion_trained_vs_random_head": bootstrap_mean_ci(df.spearman_occlusion_trained_vs_random_head, df.lesion_id),
                   "max_cls_diff_vs_cache": float(df.cls_max_abs_diff_vs_cache.max()),
                   "max_proba_diff_vs_saved": float(df.proba_max_abs_diff_vs_saved.max()),
                   "accuracy_on_sample": float((df.true == df.predicted).mean())},
    }
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("P6 complete:", out)


if __name__ == "__main__":
    main()
