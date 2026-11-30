"""Shared FusionNet experiment pieces for P3 (DINOv2) and P3b (CNN backbones).

Moved unchanged from scripts/run_fusion.py, so every backbone is trained and
compared with identical code. The only addition is that ``img_dim`` follows
the backbone's embedding size (768 for DINOv2, as before).
"""
from __future__ import annotations

import numpy as np
import torch

from src.baselines.image_baseline import CLASSES
from src.evaluation.metrics import holm_adjust
from src.models.fusion import FusionNet, attention_contributions, count_parameters
from src.training.cv import compare
from src.training.trainer import predict_proba, train_classifier

D, HEADS = 128, 4
RECIPE = {"epochs": 100, "batch_size": 128, "lr": 1e-3, "weight_decay": 1e-4, "patience": 12}  # = P2 image_mlp
TOKENS = ("image", "age", "sex", "site")
SESOI = 0.02
PRIMARY_METRICS = ("balanced_accuracy", "macro_f1")
DESCRIPTIVE_METRICS = ("macro_auroc",)
DECISION_RULE = (
    "Intersection-union on balanced accuracy and macro-F1, Holm across the primary comparisons within each metric: "
    "'improvement' = Holm p < 0.05 and mean difference > 0 on BOTH metrics; 'worse' = the same with < 0; "
    f"'equivalent' = 95% CI within (-{SESOI}, +{SESOI}) on both; otherwise 'inconclusive'. AUROC descriptive only."
)


def attention_summary(model: FusionNet, split) -> dict:
    """Attention weights of the image query and the size of each token's contribution, on the evaluation fold.

    Weights are not importance: the image also enters through the residual, and
    value-vector norms differ between tokens. Contribution norms show both.
    """
    x_img, x_clin = torch.tensor(split.x_img), torch.tensor(split.x_clin)
    with torch.inference_mode():
        _, w = model.fuse(x_img, x_clin)
    w = w.numpy().astype(np.float64)
    c = attention_contributions(model, x_img, x_clin)
    contrib = c["tokens"].numpy().astype(np.float64)
    return {
        "tokens": list(TOKENS),
        "weights_overall": w.mean(0).round(4).tolist(),
        "weights_by_true_class": {k: w[split.y == i].mean(0).round(4).tolist() for i, k in enumerate(CLASSES)},
        "residual_image_norm_mean": round(float(c["residual"].mean()), 4),
        "token_contribution_norm_mean": contrib.mean(0).round(4).tolist(),
        "out_proj_bias_norm": round(c["bias"], 4),
    }


def fit_member(fd, seed: int, mode: str, reliability_mask: bool, mask_p: float, clinical_off: bool,
               recipe: dict | None = None):
    """Train one FusionNet on fold.train with early stopping on fold.inner; return (model, info).

    This is the single training path for P3, P3b, P4, the P5 test members and P9. ``recipe`` (P9) overrides
    RECIPE; the default (None) is exactly the P3 recipe.
    """
    def make():
        return FusionNet(fd.train.clin_names, mode, reliability_mask=reliability_mask, mask_p=mask_p,
                         age_fill=fd.age_fill, clinical_off=clinical_off, d=D, heads=HEADS,
                         img_dim=fd.train.x_img.shape[1])
    return train_classifier(make, (fd.train.x_img, fd.train.x_clin), fd.train.y,
                            (fd.inner.x_img, fd.inner.x_clin), fd.inner.y, seed=seed, **(RECIPE if recipe is None else recipe))


def fusion(mode: str, reliability_mask: bool, mask_p: float, clinical_off: bool, extra=None,
           recipe: dict | None = None, inner_metrics: bool = False):
    """fit_predict for run_cv: train a FusionNet on fold.train, early-stop on fold.inner, predict fold.outer.

    ``extra(model, fd) -> dict`` (optional) adds evaluation-only results to the run info (P4).
    ``recipe`` (P9) overrides RECIPE. ``inner_metrics`` (P9) records the inner-fold balanced accuracy and macro-F1
    of the selected model (argmax, tau = 0) for candidate selection; inner scores are optimistic and are never
    reported as performance.
    """
    def fit_predict(fd, seed):
        model, info = fit_member(fd, seed, mode, reliability_mask, mask_p, clinical_off, recipe=recipe)
        if inner_metrics:
            from sklearn.metrics import balanced_accuracy_score, f1_score
            pred = predict_proba(model, (fd.inner.x_img, fd.inner.x_clin)).argmax(1)
            info["inner_metrics"] = {"balanced_accuracy": float(balanced_accuracy_score(fd.inner.y, pred)),
                                     "macro_f1": float(f1_score(fd.inner.y, pred, average="macro",
                                                                labels=list(range(len(CLASSES))), zero_division=0))}
        info["parameters"] = count_parameters(model)
        info["age_fill"] = fd.age_fill
        if mode == "attention":
            info["attention_on_outer"] = attention_summary(model, fd.outer)
        if extra is not None:
            info.update(extra(model, fd))
        return predict_proba(model, (fd.outer.x_img, fd.outer.x_clin)), info
    return fit_predict


def decide(rows: dict) -> str:
    """Pre-registered intersection-union decision from the two primary-metric rows of one comparison."""
    b, f = rows["balanced_accuracy"], rows["macro_f1"]
    if all(r["p_holm"] < 0.05 and r["mean_difference"] > 0 for r in (b, f)):
        return "improvement"
    if all(r["p_holm"] < 0.05 and r["mean_difference"] < 0 for r in (b, f)):
        return "worse"
    if all(-SESOI < r["ci95_low"] and r["ci95_high"] < SESOI for r in (b, f)):
        return "equivalent"
    return "inconclusive"


def compare_families(results: dict, primary: list, secondary: list, decision_rule: str = DECISION_RULE) -> dict:
    """Primary family (Holm per primary metric + decision rule) and uncorrected secondary comparisons."""
    rows, skipped = [], []

    def add(a, b, metric, family):
        try:
            r = compare(results[a], results[b], metric)
        except ValueError as e:
            skipped.append({"a": a, "b": b, "metric": metric, "reason": str(e)})
            return None
        pa, pb = results[a]["summary"]["per_class_mean"], results[b]["summary"]["per_class_mean"]
        r.update(family=family, p_holm=None,
                 per_class_recall_difference={c: round(pa[c]["recall"] - pb[c]["recall"], 4) for c in CLASSES})
        rows.append(r)
        return r

    decisions = {}
    primary_complete = all(a in results and b in results for a, b in primary)
    for metric in PRIMARY_METRICS + DESCRIPTIVE_METRICS:
        family = "primary" if metric in PRIMARY_METRICS else "primary_descriptive"
        family_rows = [add(a, b, metric, family) for a, b in primary if a in results and b in results]
        if metric in PRIMARY_METRICS and primary_complete and all(family_rows):
            for r, p in zip(family_rows, holm_adjust([r["p_value"] for r in family_rows])):
                r["p_holm"] = p
    if primary_complete:
        for a, b in primary:
            by_metric = {r["metric"]: r for r in rows if (r["a"], r["b"]) == (a, b) and r["p_holm"] is not None}
            if set(PRIMARY_METRICS) <= by_metric.keys():
                decisions[f"{a} - {b}"] = decide(by_metric)
    for a, b in secondary:
        if a in results and b in results:
            for metric in PRIMARY_METRICS + DESCRIPTIVE_METRICS:
                add(a, b, metric, "secondary")
    return {"decision_rule": decision_rule, "sesoi": SESOI, "primary_family_complete": primary_complete,
            "decisions": decisions, "comparisons": rows, "skipped": skipped}
