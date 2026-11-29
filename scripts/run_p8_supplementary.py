"""P8: supplementary descriptive analyses requested by the completeness check (POST-HOC, not pre-registered).

Reads only committed run records and development data. Trains nothing. The test set is not read: section C
uses the P5 results already stored in runs/p5_test/attempt_1/results.json (no test labels, no lock files).

A  CV metrics not yet reported: accuracy, macro precision/recall/F1, Brier, per-class precision/recall/F1,
   pooled confusion matrices; t-statistics of the pre-registered comparisons (P3, P3b).
B  Fused vs metadata-only (post-hoc, uncorrected): attention, concat, fusion_image - fusion_clinical.
C  Stored P5 test metrics: ensemble accuracy, Brier, log loss, per-class precision/recall/F1 derived from the
   stored confusion matrices, stored per-class recall CIs, stored member-level mean +- SD, joint50 draw SD.
D  Per-source performance (audit E10), development out-of-fold predictions.
E  Melanoma sensitivity at fixed specificity 0.80 / 0.90 (audit secondary metric), per (seed, fold), with
   exploratory corrected resampled t-tests.
F  Naturally-missing subgroup (audit E8): images with age missing or sex/site recorded "unknown".
G  Case studies: the 7 P6 figure images with their grouped Shapley values in one figure; Shapley values of
   the unknown-site melanomas.
H  Report figures: confusion matrices (CV and stored test), learning curves, Shapley shares by class,
   P4 degradation curves.
I  Data-card statistics: source and dx_type by class, unknown/missing by source, age coding, dead and
   redundant clinical columns, near-duplicate proxy across CV folds.
Outputs: runs/p8_supplementary/ (results.json, case_studies.csv, figures/). Refuses to overwrite.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_curve

from src.baselines.image_baseline import CLASSES
from src.data.dataset import load_dev, load_folds
from src.training.cv import compare, environment

OUT = ROOT / "runs" / "p8_supplementary"
RUNS = ROOT / "runs"
ARMS = {  # label: run folder
    "dinov2/fusion_image": RUNS / "p3_fusion" / "fusion_image",
    "dinov2/fusion_clinical": RUNS / "p3_fusion" / "fusion_clinical",
    "dinov2/concat": RUNS / "p3_fusion" / "concat",
    "dinov2/attention": RUNS / "p3_fusion" / "attention",
    "dinov2/attention_relmask": RUNS / "p3_fusion" / "attention_relmask",
    "resnet50/fusion_image": RUNS / "p3b_backbones" / "resnet50" / "fusion_image",
    "efficientnet_b0/fusion_image": RUNS / "p3b_backbones" / "efficientnet_b0" / "fusion_image",
}
SCALARS = ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
           "macro_auroc", "ece", "brier", "log_loss")
MIN_CLASS_N = 10  # per-source / subgroup recall is reported only for classes with at least this many images
FONT = ImageFont.load_default(size=13)
SMALL = ImageFont.load_default(size=11)


def plain(o):
    """Convert numpy scalars/arrays and tuples to JSON-native types (numbers stay numbers)."""
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return plain(o.tolist())
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def load(arm):
    return json.loads((ARMS[arm] / "results.json").read_text())


def per_class_from_cm(cm):
    cm = np.asarray(cm, dtype=float)
    tp, pred, true = np.diag(cm), cm.sum(0), cm.sum(1)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, true, out=np.zeros_like(tp), where=true > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "n": int(true[i])}
            for i, c in enumerate(CLASSES)}


def pseudo_results(name, base, metric_values):
    """A results-like dict for compare(): base runs with metrics replaced by {metric: value} per (seed, fold)."""
    return {"experiment": name, "environment": base["environment"],
            "runs": [{**{k: r[k] for k in ("seed", "fold", "n_train", "n_outer")},
                      "metrics": metric_values[(r["seed"], r["fold"])]} for r in base["runs"]]}


# ------------------------------------------------------------------ drawing helpers (Pillow only)
def heatmap(cm, title):
    cm = np.asarray(cm, dtype=float)
    norm = cm / cm.sum(1, keepdims=True)
    cell, left, top = 46, 70, 46
    width = max(left + 7 * cell + 10, int(FONT.getlength(title)) + 16)
    im = Image.new("RGB", (width, top + 7 * cell + 40), "white")
    d = ImageDraw.Draw(im)
    d.text((6, 6), title, fill="black", font=FONT)
    d.text((left, top + 7 * cell + 22), "predicted class (rows: true class; values: row share)", fill="black", font=SMALL)
    for i, c in enumerate(CLASSES):
        d.text((left + i * cell + 8, top - 16), c, fill="black", font=SMALL)
        d.text((8, top + i * cell + 16), c, fill="black", font=SMALL)
        for j in range(7):
            v = norm[i, j]
            shade = int(255 - 200 * v)
            d.rectangle([left + j * cell, top + i * cell, left + (j + 1) * cell - 1, top + (i + 1) * cell - 1],
                        fill=(shade, shade, 255), outline="white")
            d.text((left + j * cell + 7, top + i * cell + 16), f"{v:.2f}", fill="black" if v < 0.6 else "white", font=SMALL)
    return im


def line_chart(series, title, ylabel, x_label, xs=None, ylim=None, hline=None):
    w, h, l, t, b = 640, 380, 60, 40, 50
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.text((6, 6), title, fill="black", font=FONT)
    allv = [v for s in series.values() for v in s if v is not None] + ([hline[1]] if hline else [])
    lo, hi = ylim if ylim else (min(allv), max(allv))
    n = max(len(s) for s in series.values())
    xs = xs or list(range(1, n + 1))
    px = lambda i: l + (w - l - 170) * (i / max(1, n - 1))
    py = lambda v: t + (h - t - b) * (1 - (v - lo) / (hi - lo + 1e-12))
    d.line([l, t, l, h - b, w - 170, h - b], fill="black")
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        d.text((4, py(v) - 6), f"{v:.2f}", fill="black", font=SMALL)
    for i in range(n):
        if n <= 12 or i % max(1, n // 10) == 0:
            d.text((px(i) - 6, h - b + 6), str(xs[i]), fill="black", font=SMALL)
    d.text((l, h - 18), x_label, fill="black", font=SMALL)
    d.text((l + 4, t - 14), ylabel, fill="black", font=SMALL)
    palette = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189), (255, 127, 14), (140, 86, 75), (23, 190, 207)]
    if hline:
        d.line([l, py(hline[1]), w - 170, py(hline[1])], fill=(120, 120, 120), width=1)
        ly = t + 16 * len(series) + 20
        d.line([w - 165, ly + 7, w - 150, ly + 7], fill=(120, 120, 120), width=2)
        d.text((w - 146, ly), hline[0], fill=(90, 90, 90), font=SMALL)
    for c, (name, s) in enumerate(series.items()):
        pts = [(px(i), py(v)) for i, v in enumerate(s) if v is not None]
        col = palette[c % len(palette)]
        if len(pts) > 1:
            d.line(pts, fill=col, width=2)
        for p in pts:
            d.ellipse([p[0] - 2, p[1] - 2, p[0] + 2, p[1] + 2], fill=col)
        d.text((w - 165, t + 16 * c + 20), name, fill=col, font=SMALL)
    return im


def bar_chart(groups, players, title, w=700, h=360):
    """groups: {group: {player: value}} as grouped vertical bars (values >= 0)."""
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.text((6, 6), title, fill="black", font=FONT)
    l, t, b = 50, 40, 50
    vmax = max(v for g in groups.values() for v in g.values())
    gw = (w - l - 20) / len(groups)
    bw = gw / (len(players) + 1)
    palette = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189)]
    d.line([l, t, l, h - b, w - 10, h - b], fill="black")
    for q in range(5):
        v = vmax * q / 4
        yq = h - b - (h - t - b) * q / 4
        d.line([l - 4, yq, l, yq], fill="black")
        d.text((4, yq - 6), f"{v:.2f}", fill="black", font=SMALL)
    for gi, (g, vals) in enumerate(groups.items()):
        for pi, p in enumerate(players):
            x0 = l + gi * gw + pi * bw + 4
            y0 = h - b - (h - t - b) * vals[p] / vmax
            d.rectangle([x0, y0, x0 + bw - 2, h - b], fill=palette[pi])
        d.text((l + gi * gw + 6, h - b + 6), g, fill="black", font=SMALL)
    for pi, p in enumerate(players):
        d.rectangle([l + 10 + pi * 110, h - 22, l + 20 + pi * 110, h - 12], fill=palette[pi])
        d.text((l + 24 + pi * 110, h - 24), p, fill="black", font=SMALL)
    return im


def signed_bars(values, title, w=300, h=250):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.text((6, 4), title, fill="black", font=SMALL)
    vmax = max(abs(v) for v in values.values()) or 1.0
    mid, top, row = w // 2 + 20, 40, 42
    d.line([mid, top - 6, mid, top + row * len(values)], fill="black")
    for i, (k, v) in enumerate(values.items()):
        y = top + i * row
        x1 = mid + (w // 2 - 40) * v / vmax
        d.rectangle([min(mid, x1), y, max(mid, x1), y + 24], fill=(214, 39, 40) if v > 0 else (31, 119, 180))
        d.text((6, y + 5), k, fill="black", font=SMALL)
        d.text((mid + 4 if v < 0 else max(mid - 60, 60), y + 26), f"{v:+.3f}", fill="black", font=SMALL)
    return im


def main(out: Path = OUT) -> None:
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite.")
    res = {a: load(a) for a in ARMS}
    preds = {a: pd.read_csv(ARMS[a] / "predictions.csv") for a in ARMS}
    dev = load_dev()
    folds = load_folds(dev)
    meta = dev.meta.assign(image_id=dev.image_id.astype(str)).set_index("image_id")
    out.mkdir(parents=True)
    figs = out / "figures"
    figs.mkdir()
    R = {"note": "post-hoc, descriptive; development data, except section C which reuses stored P5 results",
         "environment": environment()}

    # ------------------------------------------------------------------ A. CV metrics
    A = {}
    for a, r in res.items():
        cms = np.sum([run["metrics"]["confusion_matrix"] for run in r["runs"]], axis=0)
        A[a] = {"scalars": {m: {"mean": r["summary"][m]["mean"], "sd": r["summary"][m]["sd"]} for m in SCALARS},
                "per_class_mean_over_runs": {c: {k: float(np.mean([run["metrics"]["classification_report"][c][k]
                                                                    for run in r["runs"]]))
                                                 for k in ("precision", "recall", "f1-score")} for c in CLASSES},
                "pooled_confusion_matrix_15_runs": cms.tolist()}
    tstats = {}
    for name, path in (("p3", RUNS / "p3_fusion" / "comparisons.json"), ("p3b", RUNS / "p3b_backbones" / "comparisons.json")):
        rows = json.loads(path.read_text())["comparisons"]
        tstats[name] = [{k: r[k] for k in ("a", "b", "metric", "mean_difference", "t", "df", "p_value", "p_holm")}
                        for r in rows if r["family"] == "primary"]
    R["A_cv_metrics"] = {"arms": A, "primary_comparison_t_statistics": tstats}

    # ------------------------------------------------------------------ B. fused vs metadata-only (post-hoc)
    R["B_vs_metadata_only"] = {f"{a} - dinov2/fusion_clinical": {m: compare(res[a], res["dinov2/fusion_clinical"], m)
                                                                for m in ("balanced_accuracy", "macro_f1")}
                               for a in ("dinov2/attention", "dinov2/concat", "dinov2/fusion_image")}

    # ------------------------------------------------------------------ C. stored P5 test metrics (no recomputation)
    p5 = json.loads((RUNS / "p5_test" / "attempt_1" / "results.json").read_text())["per_arm"]
    C = {}
    for a in ARMS:
        clean = p5[a]["clean"]
        full = clean["ensemble_full_metrics"]
        C[a] = {"ensemble": {k: full[k] for k in ("accuracy", "macro_auroc", "ece", "brier", "log_loss")},
                "per_class_from_stored_confusion_matrix": per_class_from_cm(full["confusion_matrix"]),
                "confusion_matrix": full["confusion_matrix"],
                "per_class_recall_ci95": clean["per_class_recall"],
                "member_level": clean["member_level"],
                "joint50_draw_sd": {s: p5[a][f"joint50_{s}"]["draw_sd"] for s in ("missing", "unknown", "unseen")
                                    if f"joint50_{s}" in p5[a]}}
    R["C_stored_test_metrics"] = C

    # ------------------------------------------------------------------ D. per-source performance (dev OOF)
    def subgroup_scores(df):
        y = df["y_true"].to_numpy()
        pred = np.array(CLASSES)[df[[f"p_{c}" for c in CLASSES]].to_numpy().argmax(1)]
        recall = {c: float((pred[y == c] == c).mean()) for c in CLASSES if (y == c).sum() >= MIN_CLASS_N}
        return {"n_by_class": {c: int((y == c).sum()) for c in CLASSES if (y == c).any()},
                "recall": recall, "balanced_accuracy_over_listed_classes": float(np.mean(list(recall.values()))) if recall else None,
                "accuracy": float((pred == y).mean())}

    def by_seed_mean(df, mask_fn):
        per_seed = [subgroup_scores(d[mask_fn(d)]) for _, d in df.groupby("seed")]
        out_ = {"n_by_class": per_seed[0]["n_by_class"], "accuracy": float(np.mean([s["accuracy"] for s in per_seed]))}
        out_["recall"] = {c: float(np.mean([s["recall"][c] for s in per_seed])) for c in per_seed[0]["recall"]}
        ba = [s["balanced_accuracy_over_listed_classes"] for s in per_seed]
        out_["balanced_accuracy_over_listed_classes"] = float(np.mean(ba)) if ba[0] is not None else None
        return out_

    sources = sorted(meta["dataset"].unique())
    D = {}
    for a in ("dinov2/fusion_image", "dinov2/concat", "dinov2/attention", "dinov2/attention_relmask"):
        df = preds[a].assign(source=lambda x: meta.loc[x["image_id"].astype(str), "dataset"].to_numpy())
        D[a] = {s: by_seed_mean(df, lambda d, s=s: d["source"] == s) for s in sources}
    R["D_per_source"] = {"min_class_n": MIN_CLASS_N, "by_arm": D}

    # ------------------------------------------------------------------ E. melanoma sensitivity at fixed specificity
    mel = CLASSES.index("mel")
    E, pseudo = {}, {}
    for a in ("dinov2/fusion_image", "dinov2/concat", "dinov2/attention", "resnet50/fusion_image", "efficientnet_b0/fusion_image"):
        vals = {}
        for (seed, fold), d in preds[a].groupby(["seed", "fold"]):
            y = (d["y_true"] == "mel").to_numpy().astype(int)
            fpr, tpr, _ = roc_curve(y, d["p_mel"].to_numpy(), drop_intermediate=False)
            vals[(seed, fold)] = {f"mel_sensitivity_at_specificity_{int(sp * 100)}": float(tpr[(1 - fpr) >= sp].max())
                                  for sp in (0.80, 0.90)}
        pseudo[a] = pseudo_results(a, res[a], vals)
        E[a] = {m: {"mean": float(np.mean([v[m] for v in vals.values()])), "sd": float(np.std([v[m] for v in vals.values()], ddof=1))}
                for m in next(iter(vals.values()))}
    pairs = [("dinov2/attention", "dinov2/fusion_image"), ("dinov2/attention", "dinov2/concat"),
             ("dinov2/concat", "dinov2/fusion_image"), ("dinov2/attention", "resnet50/fusion_image"),
             ("dinov2/attention", "efficientnet_b0/fusion_image")]
    R["E_melanoma_sensitivity_at_specificity"] = {
        "arms": E, "comparisons": {f"{a} - {b}": {m: compare(pseudo[a], pseudo[b], m)
                                                    for m in ("mel_sensitivity_at_specificity_80", "mel_sensitivity_at_specificity_90")}
                                   for a, b in pairs}}

    # ------------------------------------------------------------------ F. naturally-missing subgroup (E8)
    age = pd.to_numeric(meta["age"], errors="coerce")
    natural = (age.isna() | (meta["sex"].astype(str) == "unknown") | (meta["localization"].astype(str) == "unknown"))
    nat_ids = set(natural[natural].index)
    F = {"n_images": int(len(nat_ids)), "by_arm": {}}
    for a in ("dinov2/fusion_image", "dinov2/concat", "dinov2/attention", "dinov2/attention_relmask"):
        df = preds[a]
        F["by_arm"][a] = {"naturally_missing": by_seed_mean(df, lambda d: d["image_id"].astype(str).isin(nat_ids)),
                          "complete": by_seed_mean(df, lambda d: ~d["image_id"].astype(str).isin(nat_ids))}
    R["F_natural_missingness"] = F

    # ------------------------------------------------------------------ G. case studies
    z = np.load(RUNS / "p6_xai" / "shapley_values.npz")
    phi_by_id = {}
    for k in range(5):
        ids = z[f"f{k}_image_ids"].astype(str)
        arr = z[f"f{k}_s0_bg0"]  # (4 players, n, 7 classes)
        for j, iid in enumerate(ids):
            phi_by_id[iid] = arr[:, j, :]
    p0 = preds["dinov2/attention"][preds["dinov2/attention"]["seed"] == 0].set_index("image_id")
    rows = []
    for fig in sorted((RUNS / "p6_xai" / "figures").glob("*.png")):
        iid = fig.stem.split("_", 1)[1]
        p = p0.loc[iid, [f"p_{c}" for c in CLASSES]].to_numpy(dtype=float)
        k_pred = int(p.argmax())
        phi = phi_by_id[iid][:, k_pred]
        m = meta.loc[iid]
        top3 = [(CLASSES[i], float(p[i])) for i in np.argsort(-p)[:3]]
        rows.append({"image_id": iid, "true": m["dx"], "predicted": CLASSES[k_pred], "p_predicted": float(p[k_pred]),
                     "top3": "; ".join(f"{c} {v:.3f}" for c, v in top3), "age": m["age"], "sex": m["sex"],
                     "site": m["localization"], **{f"phi_{n}": float(v) for n, v in zip(("image", "age", "sex", "site"), phi)},
                     "sum_phi": float(phi.sum())})
        base = Image.open(fig).convert("RGB")
        bars = signed_bars(dict(zip(("image", "age", "sex", "site"), phi.tolist())),
                           f"Shapley values for p({CLASSES[k_pred]}) [seed-0 member]")
        canvas = Image.new("RGB", (base.width + bars.width + 10, max(base.height, bars.height) + 70), "white")
        canvas.paste(base, (0, 0))
        canvas.paste(bars, (base.width + 10, 0))
        d = ImageDraw.Draw(canvas)
        d.text((6, max(base.height, bars.height) + 6),
               f"age {'missing' if pd.isna(m['age']) else int(m['age'])}, sex {m['sex']}, site {m['localization']} | top-3: " + ", ".join(f"{c} {v:.2f}" for c, v in top3),
               fill="black", font=SMALL)
        d.text((6, max(base.height, bars.height) + 26),
               "Occlusion and Shapley values explain the seed-0 out-of-fold member; EigenCAM is class-agnostic. "
               "Per-image values are approximate.", fill=(90, 90, 90), font=SMALL)
        canvas.save(figs / f"case_{fig.stem}.png")
    pd.DataFrame(rows).to_csv(out / "case_studies.csv", index=False)
    unknown_mel = [iid for iid in meta.index if meta.loc[iid, "dx"] == "mel" and str(meta.loc[iid, "localization"]) == "unknown"]
    nv = CLASSES.index("nv")
    R["G_case_studies"] = {"cases": rows, "unknown_site_melanomas": [
        {"image_id": iid, "predicted_seed0": CLASSES[int(p0.loc[iid, [f"p_{c}" for c in CLASSES]].to_numpy(dtype=float).argmax())],
         "p_mel_seed0": float(p0.loc[iid, "p_mel"]),
         "phi_toward_nv": dict(zip(("image", "age", "sex", "site"), phi_by_id[iid][:, nv].round(4).tolist())),
         "phi_toward_mel": dict(zip(("image", "age", "sex", "site"), phi_by_id[iid][:, mel].round(4).tolist()))}
        for iid in sorted(unknown_mel)]}

    # ------------------------------------------------------------------ H. report figures
    for a in ("dinov2/attention", "dinov2/fusion_image", "resnet50/fusion_image", "efficientnet_b0/fusion_image"):
        tag = a.replace("/", "_")
        heatmap(A[a]["pooled_confusion_matrix_15_runs"], f"{a}: development CV, pooled over 15 runs").save(figs / f"cm_cv_{tag}.png")
        heatmap(C[a]["confusion_matrix"], f"{a}: held-out test, 15-member ensemble (stored P5)").save(figs / f"cm_test_{tag}.png")
    curves = {}
    for a in ("dinov2/fusion_image", "dinov2/concat", "dinov2/attention"):
        hist = [run["selection"]["history"] for run in res[a]["runs"]]
        n = max(len(h) for h in hist)
        curves[a] = [float(np.mean([h[e]["select_macro_f1"] for h in hist if len(h) > e])) if sum(len(h) > e for h in hist) >= 5 else None
                     for e in range(n)]
    line_chart(curves, "Inner-fold macro-F1 by epoch (mean over runs still training; shown while >= 5 runs remain)",
               "macro-F1", "epoch").save(figs / "learning_curves_select_macro_f1.png")
    p6 = json.loads((RUNS / "p6_xai" / "results.json").read_text())["shapley"]["per_seed"]["0"]["share_by_true_class"]
    bar_chart(p6, ["image", "age", "sex", "site"],
              "Share of total |Shapley| for the predicted-class probability, by true class (P6 seed-0 members, background A)",
              w=760).save(
        figs / "shapley_share_by_class.png")
    p4arms = ("concat", "attention", "attention_maskaug", "attention_relmask", "gated_relmask")
    img_clean = res["dinov2/fusion_image"]["summary"]["balanced_accuracy"]["mean"]
    for state in ("missing", "unknown", "unseen"):
        series = {}
        for arm in p4arms:
            r4 = json.loads((RUNS / "p4_robustness" / arm / "results.json").read_text())
            clean = r4["summary"]["balanced_accuracy"]["mean"]
            series[arm] = [clean] + [float(np.mean([run["selection"]["degradation"][f"joint{rate}_{state}"]["balanced_accuracy"]
                                                    for run in r4["runs"]])) for rate in (25, 50, 75, 100)]
        line_chart(series, f"P4: balanced accuracy vs joint degradation rate, state '{state}' (development CV)",
                   "balanced accuracy", "% of age/sex/site degraded", xs=[0, 25, 50, 75, 100],
                   hline=("image-only (clean)", img_clean)).save(figs / f"p4_degradation_{state}.png")
    R["H_figures"] = sorted(p.name for p in figs.iterdir())

    # ------------------------------------------------------------------ I. data-card statistics (development pool)
    y = meta["dx"]
    I = {"n_images": int(len(meta)), "n_lesions": int(meta["lesion_id"].nunique()),
         "class_counts": y.value_counts().to_dict(),
         "source_by_class": pd.crosstab(meta["dataset"], y).to_dict(orient="index"),
         "dx_type_by_class": pd.crosstab(meta["dx_type"], y).to_dict(orient="index"),
         "unknown_or_missing_by_source": {s: {"age_missing": int(age[meta["dataset"] == s].isna().sum()),
                                              "age_zero": int((age[meta["dataset"] == s] == 0).sum()),
                                              "sex_unknown": int((meta.loc[meta["dataset"] == s, "sex"].astype(str) == "unknown").sum()),
                                              "site_unknown": int((meta.loc[meta["dataset"] == s, "localization"].astype(str) == "unknown").sum()),
                                              "n": int((meta["dataset"] == s).sum())} for s in sources},
         "ages_all_multiples_of_5": bool(((age.dropna() % 5) == 0).all()),
         "age_values": sorted(int(v) for v in age.dropna().unique())}
    x = pd.DataFrame(dev.x_clin, columns=dev.clin_names)
    I["clinical_columns_never_active_in_development_pool"] = [c for c in dev.clin_names if c not in ("age_scaled",) and (x[c] == 0).all()]
    special = lambda prefix: x[[c for c in dev.clin_names if c.startswith(prefix) and c.endswith(("_UNKNOWN_", "_MISSING_", "_UNSEEN_"))]].sum(1)
    I["flag_redundancy"] = {"sex_reliable_equals_1_minus_special_states": bool(((1 - special("sex__")) == x["sex_reliable"]).all()),
                            "localization_reliable_equals_1_minus_special_states": bool(((1 - special("localization__")) == x["localization_reliable"]).all()),
                            "age_reliable_equals_age_observed": bool(((~age.reindex(dev.image_id.astype(str)).isna()).astype(float).to_numpy() == x["age_reliable"].to_numpy()).all())}
    e = dev.x_img / np.linalg.norm(dev.x_img, axis=1, keepdims=True)
    counts, top = {0.99: 0, 0.97: 0, 0.95: 0}, []
    for fa in range(5):
        ia = np.flatnonzero(folds == fa)
        for fb in range(fa + 1, 5):
            ib = np.flatnonzero(folds == fb)
            s = e[ia] @ e[ib].T
            for thr in counts:
                counts[thr] += int((s >= thr).sum())
            for i, j in zip(*np.nonzero(s >= 0.97)):
                top.append((float(s[i, j]), str(dev.image_id[ia[i]]), str(dev.image_id[ib[j]]),
                            CLASSES[int(dev.y[ia[i]])], CLASSES[int(dev.y[ib[j]])]))
    I["near_duplicate_proxy_across_folds"] = {"method": "cosine similarity of DINOv2 CLS embeddings between images in different CV folds",
                                              "pairs_at_or_above": {str(k): v for k, v in counts.items()},
                                              "pairs_at_or_above_0.97": sorted(top, reverse=True)[:10]}
    R["I_data_card"] = I

    (out / "results.json").write_text(json.dumps(plain(R), indent=2), encoding="utf-8")
    print("P8 complete:", out)


if __name__ == "__main__":
    main()
