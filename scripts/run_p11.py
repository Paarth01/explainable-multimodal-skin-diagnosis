"""P11: descriptive analyses on development data (plan: docs/results.md, "P11 — Descriptive analyses on development data:
plan", approved by the owner on 2026-12-01 and committed before this code).

Post-hoc and descriptive. Development data only, plus stored P5 test aggregates read by key (B0 items 2-3); the test
split itself is never read. An open-file audit hook enforces the plan's allow-list.
  B0  derived statistics: minimum detectable effects, development-to-test shift context, member-level arm rank
  B1  subgroups (age band, sex, site, source) and errors (confusion, diagnosis type), with a within-group lesion bootstrap
  B2  source probe: the 4 acquisition sources predicted from the F0 / F5 image features
  B3  single-member calibration (B3-lite in the plan)

Run once from the project root:  python scripts/run_p11.py
It refuses to overwrite runs/p11_dev_analyses and refuses to run on a dirty tree. There is no dry-run mode: the plan
provides none; tests/test_p11.py exercises the analysis functions on synthetic data only.
"""
from __future__ import annotations

import fnmatch
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize, stats  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.baselines.image_baseline import CLASSES  # noqa: E402

OUT_REL = "runs/p11_dev_analyses"
SEED, N_BOOT, N_BINS, MIN_CLASS_N, RELIABILITY_MIN_BIN_N = 20261201, 2000, 15, 10, 20
MEL, NV = CLASSES.index("mel"), CLASSES.index("nv")
P5_RESULTS = "runs/p5_test/attempt_1/results.json"
H = "data/processed/HAM10000"
ALLOW = [f"{H}/{p}" for p in (
    "train.csv", "validation.csv", "cv_folds.csv", "cv_folds_manifest.json",
    "clinical_features/clinical_features_train.csv", "clinical_features/clinical_features_validation.csv",
    "clinical_features/clinical_preprocessing_manifest.json",
    *[f"image_features/dinov2_{s}_{f}" for s in ("train", "validation") for f in ("embeddings.npy", "index.csv", "manifest.json")],
    *[f"image_features/p9/dinov2mv_s518c518_orig_{s}_{f}" for s in ("train", "validation")
      for f in ("features.npy", "index.csv", "manifest.json")],
)] + [
    "runs/p3_fusion/fusion_image/predictions.csv", "runs/p3_fusion/attention/predictions.csv",
    "runs/p9_improvement/F5_R4/fusion_image/predictions.npz", "runs/p9_improvement/F5_R4/attention_maskaug/predictions.npz",
    "runs/p3_fusion/comparisons.json", "runs/p3b_backbones/comparisons.json", "runs/p4_robustness/comparisons.json",
    "runs/p7_age0/comparisons.json", "runs/p9_improvement/analysis.json",
    "runs/p3_fusion/*/results.json", "runs/p3b_backbones/*/*/results.json", P5_RESULTS,
]
ARMS = {  # label: (predictions file, family)
    "P3 fusion_image": ("runs/p3_fusion/fusion_image/predictions.csv", "224"),
    "P3 attention": ("runs/p3_fusion/attention/predictions.csv", "224"),
    "P9 F5_R4 fusion_image": ("runs/p9_improvement/F5_R4/fusion_image/predictions.npz", "518"),
    "P9 F5_R4 attention_maskaug": ("runs/p9_improvement/F5_R4/attention_maskaug/predictions.npz", "518"),
}
PAIRS = [("P3 attention", "P3 fusion_image"), ("P9 F5_R4 attention_maskaug", "P9 F5_R4 fusion_image")]
AGE_BANDS = ["<30", "30-39", "40-49", "50-59", "60-69", ">=70", "missing"]
MDE_RECORDS = {  # record: (path, expected number of primary comparisons per metric = Holm m)
    "P3": ("runs/p3_fusion/comparisons.json", 3), "P3b": ("runs/p3b_backbones/comparisons.json", 2),
    "P4": ("runs/p4_robustness/comparisons.json", 3), "P7": ("runs/p7_age0/comparisons.json", 3),
    "P9": ("runs/p9_improvement/analysis.json", 2),
}
LABELS = {
    "F5_R4": ("fixed configuration selected on these folds (P9 Stage D): optimistic and not a performance estimate (as in "
              "the P9 appendix); single members, not the 15-member ensemble; the arm's only development estimate remains the "
              "Stage C nested 0.660"),
    "P5_aggregates": "stored P5 test aggregates, first use of the test split; nothing re-evaluated",
    "P10": ("post-hoc second use of the test split; not a clean held-out estimate; inconclusive against P5; +0.018 already "
            "seen in P5"),
    "all": "post-hoc, descriptive, exploratory; development out-of-fold data, single members; no hypothesis tests",
}
BA_LISTED_NOTE = ("non-standard: balanced accuracy over the classes with >= 10 images in the group; the class list is fixed "
                  "from the full group.")


def arm_label(arm: str) -> str:
    return LABELS["F5_R4"] if ARMS[arm][1] == "518" else LABELS["all"]


# ------------------------------------------------------------------ test-split guard (plan: "File access")
def allowed(rel: str) -> bool:
    """May P11 open this repository-relative path under data/ or runs/? Case-insensitive (Windows); one path segment per
    '*'. Outputs under runs/p11_dev_analyses are handled by the hook."""
    rel = rel.lower()
    if "test" in rel and rel != P5_RESULTS.lower():
        return False
    return any(rel.count("/") == pat.count("/") and fnmatch.fnmatchcase(rel, pat.lower()) for pat in ALLOW)


def guard_check(path, root: Path) -> None:
    """Raise PermissionError if opening `path` would break the plan's allow-list. Fails closed on unresolvable paths.
    Two checks: the raw path text (catches the Windows extended-length prefix, which resolve() keeps) and the resolved path."""
    raw = os.fsdecode(path).replace("\\", "/").lower()
    for prefix in ("//?/unc/", "//?/", "//./"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
    root_text = root.as_posix().lower()
    rels = [raw[len(root_text) + 1:]] if raw.startswith(root_text + "/") else []
    try:
        rels.append(Path(os.fsdecode(path)).resolve().relative_to(root).as_posix())
    except ValueError:
        pass  # outside the repository
    except (TypeError, OSError) as e:
        raise PermissionError(f"P11 guard: cannot resolve {path!r}") from e
    for rel in rels:
        low = rel.lower()
        if low.startswith(("data/", "runs/")) and not low.startswith(OUT_REL + "/") and not allowed(rel):
            raise PermissionError(f"P11 guard: {rel} is not on the plan's allow-list")


def install_guard() -> None:
    root = ROOT.resolve()

    def hook(event, args):
        if event == "open" and args and not isinstance(args[0], int):
            guard_check(args[0], root)

    sys.addaudithook(hook)


# ------------------------------------------------------------------ metric helpers (all from 7x7 confusion counts)
def confusion_counts(y, pred, weights=None) -> np.ndarray:
    """(B, 7, 7) or (7, 7) counts, rows = true class; `weights` (B, n) are bootstrap multiplicities."""
    code = np.asarray(y) * 7 + np.asarray(pred)
    onehot = np.zeros((len(code), 49), dtype=np.float32)
    onehot[np.arange(len(code)), code] = 1.0
    if weights is None:
        return onehot.sum(0).reshape(7, 7).astype(np.float64)
    return (weights @ onehot).reshape(-1, 7, 7).astype(np.float64)


def metrics_from_cm(cm: np.ndarray, listed: list[int]) -> dict:
    """Recall per class, melanoma recall/specificity, false-melanoma rate, BA over `listed` classes (NaN when undefined)."""
    cm = np.asarray(cm, dtype=np.float64)
    true_n = cm.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.diagonal(cm, axis1=-2, axis2=-1) / true_n
        others = [k for k in range(7) if k != MEL]
        non_mel = true_n[..., others].sum(-1)
        false_mel = cm[..., others, MEL].sum(-1) / non_mel
    listed_recall = recall[..., listed]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices stay NaN
        ba = np.nanmean(listed_recall, axis=-1) if listed else np.full(recall.shape[:-1], np.nan)
    return {"recall": recall, "melanoma_recall": recall[..., MEL], "melanoma_specificity": 1 - false_mel,
            "false_melanoma_rate": false_mel, "ba_listed": ba,
            "listed_class_absent": np.isnan(listed_recall).any(-1) if listed else np.zeros(recall.shape[:-1], bool)}


def lesion_weights(lesion_ids: np.ndarray, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    """(n_boot, n) multiplicities: the group's lesions resampled with replacement; an image inherits its lesion's count."""
    _, inv = np.unique(lesion_ids, return_inverse=True)
    n_les = inv.max() + 1
    counts = rng.multinomial(n_les, np.full(n_les, 1.0 / n_les), size=n_boot)
    return counts[:, inv].astype(np.float32)


def interval(samples: np.ndarray) -> tuple:
    """95% percentile interval over the replicates in which the metric is defined, and how many those were."""
    s = samples[np.isfinite(samples)]
    if not len(s):
        return None, None, 0
    return float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975)), int(len(s))


def delta80(alpha: float, df: int = 4, power: float = 0.8) -> float:
    """Noncentrality giving `power` for a two-sided t-test with `df` degrees of freedom at level `alpha`."""
    tc = stats.t.ppf(1 - alpha / 2, df)
    # the lower tail is < 1e-20 once d >= 8, and scipy returns NaN for it from d ~ 10: treat NaN as 0
    f = lambda d: stats.nct.sf(tc, df, d) + np.nan_to_num(stats.nct.cdf(-tc, df, d)) - power
    return float(optimize.brentq(f, 0.0, 20.0))


def classwise_ece(y, proba, k: int, n_bins: int = N_BINS) -> tuple[float, list]:
    """One-vs-rest ECE of p(class k), equal-width bins over all images; also the reliability rows of the bins."""
    p, hit = proba[:, k], (np.asarray(y) == k).astype(float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece, rows = 0.0, []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(hit[m].mean() - p[m].mean())
            rows.append({"bin": b, "n": int(m.sum()), "mean_p": float(p[m].mean()), "observed": float(hit[m].mean())})
    return float(ece), rows


def top_label_bins(y, proba, n_bins: int = N_BINS) -> list:
    conf, correct = proba.max(1), proba.argmax(1) == np.asarray(y)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    return [{"bin": b, "n": int((bins == b).sum()), "mean_confidence": float(conf[bins == b].mean()),
             "accuracy": float(correct[bins == b].mean())} for b in range(n_bins) if (bins == b).any()]


def ba_over_true(y_true, y_pred) -> float:
    """Balanced accuracy over the true classes present; a prediction of any other class counts as an error."""
    return float(np.mean([np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)]))


# ------------------------------------------------------------------ data
def load_arm(rel: str, dev_ids: np.ndarray, folds: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(3, N, 7) float64 out-of-fold probabilities in development order, one row per seed; checked against the folds."""
    if rel.endswith(".npz"):
        with np.load(ROOT / rel, allow_pickle=False) as z:
            df = pd.DataFrame({k: z[k] for k in ("seed", "fold", "image_id", "y_true")})
            proba = z["proba"].astype(np.float64)
    else:
        df = pd.read_csv(ROOT / rel)
        proba = df[[f"p_{c}" for c in CLASSES]].to_numpy(np.float64)
    df["image_id"] = df["image_id"].astype(str)
    pos = pd.Series(np.arange(len(dev_ids)), index=dev_ids)
    out = np.full((3, len(dev_ids), 7), np.nan)
    for s in (0, 1, 2):
        m = (df["seed"] == s).to_numpy()
        ids = df.loc[m, "image_id"]
        if ids.duplicated().any() or set(ids) != set(dev_ids):
            raise ValueError(f"{rel}: seed {s} does not cover the development pool exactly once")
        rows = pos[ids].to_numpy()
        if not (folds[rows] == df.loc[m, "fold"].to_numpy()).all():
            raise ValueError(f"{rel}: folds differ from the committed folds")
        if not (np.array(CLASSES)[y[rows]] == df.loc[m, "y_true"].astype(str).to_numpy()).all():
            raise ValueError(f"{rel}: labels differ from the development labels")
        p = proba[m]
        out[s, rows] = p / p.sum(1, keepdims=True)
    return out


def age_band(age) -> str:
    if pd.isna(age):
        return "missing"
    for upper, name in ((30, "<30"), (40, "30-39"), (50, "40-49"), (60, "50-59"), (70, "60-69")):
        if age < upper:
            return name
    return ">=70"


def p8_helpers():
    spec = importlib.util.spec_from_file_location("run_p8_supplementary", ROOT / "scripts" / "run_p8_supplementary.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ analyses
def b0(log) -> dict:
    out = {"label_items_2_3": LABELS["P5_aggregates"], "n_test_over_n_train": 1 / 3}
    se_factor = np.sqrt(1 / 5 + 1 / 3)
    t975 = stats.t.ppf(0.975, 4)
    mde, max_ci_dev, ratio_check = [], 0.0, {}
    for rec, (rel, m_expected) in MDE_RECORDS.items():
        data = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        comps = (data["comparisons"]["comparisons"] if rec == "P9" else data["comparisons"])
        prim = [c for c in comps if c["family"] == "primary"]
        for metric in ("balanced_accuracy", "macro_f1"):
            rows = [c for c in prim if c["metric"] == metric]
            if len(rows) != m_expected:
                raise ValueError(f"{rec}: {len(rows)} primary {metric} comparisons, expected {m_expected}")
            for c in rows:
                sd = float(np.std(c["fold_differences"], ddof=1))
                half = float(t975 * se_factor * sd)
                stored_half = (c["ci95_high"] - c["ci95_low"]) / 2
                max_ci_dev = max(max_ci_dev, abs(half - stored_half))
                if sd > 0:
                    ratio_check.setdefault(rec, []).append((stored_half / (t975 * sd)) ** 2 - 1 / 5)
                mde.append({"record": rec, "comparison": f"{c['a']} - {c['b']}", "metric": metric, "holm_m": m_expected,
                            "sd_fold_differences": sd, "mean_difference": c["mean_difference"],
                            "mde80_alpha_0.05": delta80(0.05) * se_factor * sd,
                            "mde80_holm_first_step": delta80(0.05 / m_expected) * se_factor * sd,
                            "ci95_half_width": half, "ci_half_width_below_sesoi": half < 0.02})
    both = {}
    for r in mde:  # 'equivalent' needs both CIs within +/-0.02 (intersection-union over the two primary metrics)
        key = (r["record"], r["comparison"])
        both[key] = both.get(key, True) and r["ci_half_width_below_sesoi"]
    for r in mde:
        r["equivalence_reachable_both_metrics"] = both[(r["record"], r["comparison"])]
    out["mde"] = mde
    out["mde_formula"] = ("MDE80 = delta80(df=4, alpha) * sqrt(1/5 + 1/3) * SD(fold differences, ddof=1); delta80 = noncentrality "
                          "giving 80% power for a two-sided t-test; 'equivalence reachable' = 95% CI half-width < 0.02 on both "
                          "balanced accuracy and macro-F1 (intersection-union), at a mean difference of 0")
    out["check_ci_half_width_vs_stored_max_abs_dev"] = max_ci_dev  # stored CIs used the same ratio if ~0
    out["n_test_over_n_train_implied_by_stored_cis"] = {k: float(np.mean(v)) for k, v in ratio_check.items()}
    log(f"B0.1 MDE: {len(mde)} primary comparisons; stored-CI check max deviation {max_ci_dev:.2e}")
    log("B0.1 n_test/n_train used 1/3; implied by the stored CIs: "
        + ", ".join(f"{k} {v:.4f}" for k, v in out["n_test_over_n_train_implied_by_stored_cis"].items()))

    # item 2: fold spread of every P3 / P3b CV arm; item 3: member-level rank among the 12 P5 arms
    arms = {f"dinov2/{p.parent.name}": p for p in sorted((ROOT / "runs/p3_fusion").glob("*/results.json"))}
    arms.update({f"{p.parent.parent.name}/{p.parent.name}": p for p in sorted((ROOT / "runs/p3b_backbones").glob("*/*/results.json"))})
    folds_ba, cv_mean, ratios = {}, {}, {}
    for name, path in arms.items():
        r = json.loads(path.read_text(encoding="utf-8"))
        fm = [np.mean([x["metrics"]["balanced_accuracy"] for x in r["runs"] if x["fold"] == f]) for f in range(5)]
        folds_ba[name], cv_mean[name] = np.array(fm), r["summary"]["balanced_accuracy"]["mean"]
        ratios[name] = float(np.mean([x["n_outer"] for x in r["runs"]]) / np.mean([x["n_train"] for x in r["runs"]]))
    names = list(folds_ba)
    corr = np.corrcoef(np.stack([folds_ba[n] for n in names]))
    off = corr[~np.eye(len(names), dtype=bool)]
    p5 = json.loads((ROOT / P5_RESULTS).read_text(encoding="utf-8"))["per_arm"]
    member = {a: p5[a]["clean"]["member_level"]["balanced_accuracy"]["mean"] for a in p5}
    out["shift_context"] = {
        "arms": {n: {"cv_mean": cv_mean[n], "fold_means": folds_ba[n], "fold_sd_ddof1": float(np.std(folds_ba[n], ddof=1)),
                     "max_fold_minus_mean": float(folds_ba[n].max() - folds_ba[n].mean()),
                     "p5_member_level_test_mean": member.get(n),
                     "test_minus_cv": None if n not in member else float(member[n] - cv_mean[n]),
                     "n_test_over_n_train_in_record": ratios[n]} for n in names},
        "fold_score_correlation": {"arms": names, "matrix": corr,
                                   "median_off_diagonal": float(np.median(off)), "min_off_diagonal": float(off.min())},
    }
    order = sorted(member, key=member.get, reverse=True)
    out["member_level_rank"] = {"order": [[a, member[a]] for a in order],
                                "attention_maskaug_rank": order.index("dinov2/attention_maskaug") + 1, "n_arms": len(order),
                                "note": "uses about the P9 ensemble or P10 must also carry: " + LABELS["P10"]}
    log(f"B0.2-3 ({LABELS['P5_aggregates']}): {len(names)} CV arms; attention_maskaug member-level rank "
        f"{out['member_level_rank']['attention_maskaug_rank']} of {len(order)}")
    return out


def b1(meta: pd.DataFrame, y, lesion, P, log) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    pred = {a: P[a].argmax(-1) for a in P}  # (3, N) per arm
    variables = {"age_band": meta["age"].map(age_band).to_numpy(), "sex": meta["sex"].astype(str).to_numpy(),
                 "site": meta["localization"].astype(str).to_numpy(), "source": meta["dataset"].astype(str).to_numpy()}
    levels = {"age_band": AGE_BANDS, "sex": ["female", "male", "unknown"],
              "site": sorted(set(variables["site"])), "source": sorted(set(variables["source"]))}
    age0 = (meta["age"] == 0).to_numpy()
    rows, pair_rows, groups_out, g_no = [], [], [], 0
    for var, lv in levels.items():
        for level in lv:
            idx = np.flatnonzero(variables[var] == level)
            g_no += 1
            if not len(idx):
                continue
            yi = y[idx]
            listed = [k for k in range(7) if (yi == k).sum() >= MIN_CLASS_N]
            W = lesion_weights(lesion[idx], np.random.default_rng([SEED, g_no]), N_BOOT)
            point, boot = {}, {}
            for a in P:
                cms = [confusion_counts(yi, pred[a][s, idx]) for s in range(3)]
                bcms = [confusion_counts(yi, pred[a][s, idx], W) for s in range(3)]
                point[a] = {k: np.mean([metrics_from_cm(c, listed)[k] for c in cms], 0) for k in
                            ("recall", "melanoma_recall", "melanoma_specificity", "false_melanoma_rate", "ba_listed")}
                ms = [metrics_from_cm(c, listed) for c in bcms]
                boot[a] = {k: np.mean([m[k] for m in ms], 0) for k in point[a]}
                boot[a]["absent"] = ms[0]["listed_class_absent"]
            info = {"variable": var, "group": level, "n_images": len(idx), "n_lesions": len(np.unique(lesion[idx])),
                    "n_age0": int(age0[idx].sum()), "class_counts": dict(zip(CLASSES, np.bincount(yi, minlength=7).tolist())),
                    "ba_listed_classes": [CLASSES[k] for k in listed], "group_seed": [SEED, g_no],
                    "replicates_with_a_listed_class_absent": int(boot[next(iter(P))]["absent"].sum())}
            base = {x: info[x] for x in ("variable", "group", "n_images", "n_lesions")}
            ba_note = BA_LISTED_NOTE + " Classes: " + "/".join(info["ba_listed_classes"])
            for a in P:
                for k in ("melanoma_recall", "melanoma_specificity", "false_melanoma_rate", "ba_listed"):
                    lo, hi, n_fin = interval(boot[a][k])
                    rows.append({**base, "arm": a, "metric": k, "estimate": float(point[a][k]), "ci_low": lo, "ci_high": hi,
                                 "n_boot_finite": n_fin, "note": ba_note if k == "ba_listed" else "", "label": arm_label(a)})
                for c in range(7):
                    if (yi == c).any():
                        lo, hi, n_fin = interval(boot[a]["recall"][:, c])
                        rows.append({**base, "arm": a, "metric": f"recall_{CLASSES[c]}", "n_class": int((yi == c).sum()),
                                     "estimate": float(point[a]["recall"][c]), "ci_low": lo, "ci_high": hi,
                                     "n_boot_finite": n_fin, "note": "", "label": arm_label(a)})
            for a, b in PAIRS:
                for k in ("melanoma_recall", "false_melanoma_rate", "ba_listed"):
                    lo, hi, n_fin = interval(boot[a][k] - boot[b][k])
                    pair_rows.append({"variable": var, "group": level, "pair": f"{a} - {b}", "metric": k,
                                      "estimate": float(point[a][k] - point[b][k]), "ci_low": lo, "ci_high": hi,
                                      "n_boot_finite": n_fin, "note": ba_note if k == "ba_listed" else "",
                                      "label": arm_label(a)})
            groups_out.append(info)
    log(f"B1: {len(groups_out)} groups x {len(P)} arms, B = {N_BOOT}; age-0 images per age band: "
        + ", ".join(f"{g['group']} {g['n_age0']}" for g in groups_out if g["variable"] == "age_band"))
    sub, pairs = pd.DataFrame(rows), pd.DataFrame(pair_rows)
    # confusion matrices (summed over seeds) and diagnosis type (confounded with class: per (dx_type, class) recall only)
    conf = {a: sum(confusion_counts(y, pred[a][s]) for s in range(3)) for a in P}
    dx = meta["dx_type"].astype(str).to_numpy()
    dx_rows = []
    for t in sorted(set(dx)):
        for c in range(7):
            m = (dx == t) & (y == c)
            if m.any():
                dx_rows.append({"dx_type": t, "class": CLASSES[c], "n_images": int(m.sum()),
                                **{f"recall {a}": float(np.mean([(pred[a][s, m] == c).mean() for s in range(3)])) for a in P},
                                "F5_R4 label": LABELS["F5_R4"]})
    dx_conf = {t: {a: sum(confusion_counts(y[dx == t], pred[a][s, dx == t]) for s in range(3)) for a in P} for t in sorted(set(dx))}
    return ({"groups": groups_out, "confusion_matrices_summed_over_seeds": conf, "dx_type_confusion_summed_over_seeds": dx_conf,
             "dx_type_note": ("dx_type is confounded with class (follow_up all nv, confocal all bkl, every melanoma histo); "
                              "per (dx_type, class) recall only; not a label-quality estimate"),
             "dx_type_recall": dx_rows, "subgroup_rows": rows, "paired_difference_rows": pair_rows,
             "ba_listed_note": BA_LISTED_NOTE,
             "interval_note": "95% percentile intervals over the replicates in which the metric is defined (n_boot_finite of "
                              f"{N_BOOT})",
             "f5_r4_note": (LABELS["F5_R4"] + "; no all-images F5_R4 balanced accuracy or macro-F1 is reported, or to be derived "
                            "from these matrices or the per-group recalls (plan: No overall F5_R4 score)")}, sub, pairs)


def b2(dev, folds, src, P, log) -> tuple[dict, pd.DataFrame]:
    from src.data.p9_features import load_feature_matrix
    feats = {"F0 (224-px CLS)": dev.x_img, "F5 (518-px CLS + patch mean)": load_feature_matrix("F5", dev.image_id)[0]}
    sources = sorted(set(src))
    ys = np.array([sources.index(s) for s in src])
    nv = dev.y == NV
    mm = nv & np.isin(src, ["vidir_molemax", "vidir_modern"])
    out, proba_by = {"sources": sources, "probe": "StandardScaler + LogisticRegression(C=0.1, class_weight='balanced', "
                     "max_iter=3000), fitted on the 4 folds other than k, predicting fold k"}, {}
    for name, X in feats.items():
        prob, iters, warned = np.zeros((len(ys), len(sources))), [], 0
        for k in range(5):
            tr, te = folds != k, folds == k
            sc = StandardScaler().fit(X[tr])
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", ConvergenceWarning)
                lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000).fit(sc.transform(X[tr]), ys[tr])
            warned += sum(issubclass(x.category, ConvergenceWarning) for x in w)
            prob[te] = lr.predict_proba(sc.transform(X[te]))
            iters.append(int(np.max(lr.n_iter_)))
        yp = prob.argmax(1)
        proba_by[name] = prob
        out[name] = {"balanced_accuracy_all": ba_over_true(ys, yp), "balanced_accuracy_within_nv": ba_over_true(ys[nv], yp[nv]),
                     "balanced_accuracy_molemax_vs_modern_among_nv": ba_over_true(ys[mm], yp[mm]),
                     "n_iter_per_fold": iters, "convergence_warnings": warned}
        log(f"B2 {name}: BA all {out[name]['balanced_accuracy_all']:.3f}, within nv {out[name]['balanced_accuracy_within_nv']:.3f}")
    sel = np.flatnonzero((src == "vidir_molemax") & (dev.y == MEL))
    mol = sources.index("vidir_molemax")
    rows = []
    for i in sel:
        r = {"image_id": dev.image_id[i], "lesion_id": dev.lesion_id[i], "fold": int(folds[i]),
             **{f"p_molemax {n}": float(proba_by[n][i, mol]) for n in feats}}
        for a in P:
            p = P[a][:, i, NV]
            r.update({f"p_nv {a} seed{s}": float(p[s]) for s in range(3)})
            r[f"p_nv {a} mean"] = float(p.mean())
            r[f"pred {a}"] = "/".join(CLASSES[int(P[a][s, i].argmax())] for s in range(3))
        r["F5_R4 label"] = LABELS["F5_R4"]
        rows.append(r)
    out["molemax_melanomas"] = {"n_images": len(sel), "wording": "decodable does not mean used by the models"}
    log(f"B2: {len(sel)} vidir_molemax melanoma images listed")
    return out, pd.DataFrame(rows)


def b3(y, P, log) -> tuple[dict, pd.DataFrame]:
    from src.evaluation.metrics import expected_calibration_error
    out, rows = {}, []
    for a in P:
        variants = {f"seed{s}": P[a][s] for s in range(3)}
        variants["3-member average (same fold, 3 seeds; not the 15-member ensemble)"] = P[a].mean(0)
        out[a] = {}
        for v, proba in variants.items():
            cw = {CLASSES[k]: classwise_ece(y, proba, k) for k in range(7)}
            out[a][v] = {"top_label_ece": expected_calibration_error(y, proba),
                         "classwise_ece": {c: e for c, (e, _) in cw.items()},
                         "brier": float(np.mean(np.sum((proba - np.eye(7)[y]) ** 2, 1))),
                         "top_label_bins": top_label_bins(y, proba), "melanoma_bins": cw["mel"][1]}
            rows.append({"arm": a, "variant": v, "top_label_ece": out[a][v]["top_label_ece"], "brier": out[a][v]["brier"],
                         **{f"ece_{c}": e for c, e in out[a][v]["classwise_ece"].items()}, "label": arm_label(a)})
    log("B3: calibration of single members and 3-member averages")
    return out, pd.DataFrame(rows)


def with_footer(img, text: str, font):
    """The chart with `text` wrapped underneath (the plan's F5_R4 label does not fit in a title)."""
    from PIL import Image, ImageDraw
    lines = textwrap.wrap(text, 105)
    canvas = Image.new("RGB", (img.width, img.height + 14 * len(lines) + 8), "white")
    canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas)
    for i, line in enumerate(lines):
        d.text((6, img.height + 4 + 14 * i), line, fill="black", font=font)
    return canvas


def figures(out: Path, sub: pd.DataFrame, cal: dict, probe: dict, log) -> dict:
    p8 = p8_helpers()
    footer = "F5_R4 arms: " + LABELS["F5_R4"] + ". All: " + LABELS["all"] + "."
    mel = sub[(sub.variable == "age_band") & (sub.metric == "melanoma_recall")]
    series = {a: [None if mel[(mel.arm == a) & (mel.group == g)].empty else float(mel[(mel.arm == a) & (mel.group == g)].estimate.iloc[0])
                  for g in AGE_BANDS[:-1]] for a in ARMS}
    with_footer(p8.line_chart(series, "P11 (development OOF, single members): melanoma recall by age band", "melanoma recall",
                              "age band", xs=AGE_BANDS[:-1], ylim=(0, 1)), footer, p8.SMALL).save(
        out / "figures" / "melanoma_recall_by_age.png")
    centres = [(b + 0.5) / N_BINS for b in range(N_BINS)]
    for variant, name, what in (("seed0", "reliability_top_label_seed0.png", "single members, seed 0"),
                                ("3-member average (same fold, 3 seeds; not the 15-member ensemble)",
                                 "reliability_top_label.png", "3-member averages, not the 15-member ensemble")):
        rel = {"perfect calibration": centres}
        for a in ARMS:
            bins = {r["bin"]: r for r in cal[a][variant]["top_label_bins"]}
            rel[a] = [bins[b]["accuracy"] if b in bins and bins[b]["n"] >= RELIABILITY_MIN_BIN_N else None for b in range(N_BINS)]
        with_footer(p8.line_chart(rel, f"P11 (development OOF, {what}): top-label reliability (bins with >= "
                                       f"{RELIABILITY_MIN_BIN_N} images)", "accuracy", "confidence bin centre",
                                  xs=[f"{c:.2f}" for c in centres], ylim=(0, 1)), footer, p8.SMALL).save(out / "figures" / name)
    keys = {"all": "balanced_accuracy_all", "nv only": "balanced_accuracy_within_nv",
            "molemax vs modern (nv)": "balanced_accuracy_molemax_vs_modern_among_nv"}
    feats = [k for k in probe if k.startswith("F")]
    groups = {g: {f.split(" ")[0]: probe[f][key] for f in feats} for g, key in keys.items()}
    p8.bar_chart(groups, [f.split(" ")[0] for f in feats],
                 "P11 (development, lesion-grouped CV): source decodable from image features (balanced accuracy)").save(
        out / "figures" / "source_probe.png")
    log("figures: 4 written")
    return {"melanoma_recall_by_age.png": footer, "reliability_top_label_seed0.png": footer,
            "reliability_top_label.png": footer, "source_probe.png": LABELS["all"] + " (probe on F0/F5 features, not the arms)"}


def main() -> None:
    out = ROOT / OUT_REL
    if out.exists():
        sys.exit(f"{OUT_REL} exists; refusing to overwrite.")
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    if status.strip():
        sys.exit("The working tree is not clean; commit first (the record must point to committed code).")
    install_guard()
    from src.data.dataset import load_dev, load_folds
    from src.training.cv import environment
    lines, t0 = [], time.time()

    def log(msg):
        lines.append(f"[{time.time() - t0:7.1f}s] {msg}")
        print(lines[-1], flush=True)

    env = environment()
    dev = load_dev()
    folds = load_folds(dev)
    meta = dev.meta.reset_index(drop=True)
    y, lesion = dev.y, dev.lesion_id.astype(str)
    P = {a: load_arm(rel, dev.image_id.astype(str), folds, y) for a, (rel, _) in ARMS.items()}
    log(f"loaded {len(y)} development images, {len(np.unique(lesion))} lesions, 4 arms x 3 seeds (all checks passed)")

    R = {"phase": "P11", "plan": "docs/results.md, P11 plan (approved 2026-12-01)", "environment": env, "labels": LABELS,
         "arms": {a: {"predictions": rel, "label": LABELS["F5_R4"] if fam == "518" else LABELS["all"]} for a, (rel, fam) in ARMS.items()},
         "settings": {"seed": SEED, "n_boot": N_BOOT, "n_bins": N_BINS, "min_class_n_for_ba_listed": MIN_CLASS_N,
                      "age_bands": AGE_BANDS, "age0": "kept as recorded (in <30), as in P3",
                      "bootstrap_rng": ("numpy.random.default_rng([20261201, g]); g = 1-based group number over age_band "
                                        "(age_bands order), sex (female, male, unknown), site (sorted), source (sorted), empty "
                                        "levels counted; one weight matrix per group, shared by all arms and seeds, so paired "
                                        "differences use the same resamples"),
                      "reliability_figure_min_bin_n": RELIABILITY_MIN_BIN_N}}
    R["B0"] = b0(log)
    R["B1"], sub, pairs = b1(meta, y, lesion, P, log)
    R["B2"], molemax = b2(dev, folds, meta["dataset"].astype(str).to_numpy(), P, log)
    R["B3"], cal = b3(y, P, log)

    (out / "figures").mkdir(parents=True)
    R["figures"] = figures(out, sub, R["B3"], R["B2"], log)
    sub.to_csv(out / "subgroups.csv", index=False)
    pairs.to_csv(out / "paired_differences.csv", index=False)
    pd.DataFrame(R["B1"]["dx_type_recall"]).to_csv(out / "dx_type_recall.csv", index=False)
    molemax.to_csv(out / "molemax_melanomas.csv", index=False)
    cal.to_csv(out / "calibration.csv", index=False)
    pd.DataFrame(R["B0"]["mde"]).to_csv(out / "mde.csv", index=False)
    plain = p8_helpers().plain
    (out / "results.json").write_text(json.dumps(plain(R), indent=2), encoding="utf-8")
    log(f"P11 complete: {OUT_REL}")
    (out / "log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
