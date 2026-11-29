"""Single-case diagnosis with explanations for the saved attention ensemble (research prototype).

``explain_case`` works on DINOv2 outputs that are already computed, so it can be tested without the
backbone: the CLS token of the image, the CLS tokens of its 64 occluded copies and the 256 patch tokens.
Everything is computed for the ENSEMBLE (mean of the 15 members):
  * probabilities for the 7 classes and the spread across members;
  * exact grouped Shapley values (players image, age, sex, site) for the predicted class: the mean of the
    members' exact values, each against its own stored 50-row training background (Shapley values are
    linear in the model, so this is the ensemble's Shapley value for that per-member background design);
  * occlusion: drop in the ensemble's predicted-class probability when each 28 x 28 block is greyed out;
  * EigenCAM of the DINOv2 patch tokens (class-agnostic, backbone-level).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.explain.xai import coalition_value, eigencam, exact_group_shapley, occlusion_map
from src.training.trainer import predict_proba

PLAYERS = ("image", "age", "sex", "site")
UNKNOWN = "unknown"


def prepare_metadata(age, sex, site, keep_unknown: bool = False) -> tuple[pd.DataFrame, list[str]]:
    """One-row raw metadata frame. By default "unknown" sex/site is recoded as missing (P4/P5 finding)."""
    notes = []
    sex = None if sex in (None, "") else str(sex).strip().lower()
    if sex not in (None, "male", "female", UNKNOWN):
        raise ValueError(f'sex must be male, female, unknown or empty (missing), not "{sex}"')
    site = None if site in (None, "") else str(site).strip().lower()
    if not keep_unknown:
        if sex == UNKNOWN:
            sex = None
            notes.append('sex "unknown" was recoded as missing (recorded "unknown" values push the model towards nv; see results.md P4-P6)')
        if site == UNKNOWN:
            site = None
            notes.append('site "unknown" was recoded as missing (recorded "unknown" values push the model towards nv; see results.md P4-P6)')
    age = np.nan if age in (None, "") else float(age)
    if np.isinf(age) or age < 0 or age > 130:  # also keeps age_scaled finite after the float32 cast
        raise ValueError(f"age must be a number of years from 0 to 130, or empty (missing), not {age}")
    if np.isnan(age):
        notes.append("age is missing: the training-fold median is used")
    elif age > 85:
        shown = str(age).removesuffix(".0")
        notes.append(f"age {shown} is above 85, the oldest age in HAM10000 (ages 0-85): the model is extrapolating")
    return pd.DataFrame({"age": [age], "sex": [sex], "localization": [site]}), notes


def groups_for(names: list[str]) -> list[list[int]]:
    idx = {n: i for i, n in enumerate(names)}
    return [[idx["age_scaled"], idx["age_reliable"]],
            [i for n, i in idx.items() if n.startswith("sex__")] + [idx["sex_reliable"]],
            [i for n, i in idx.items() if n.startswith("localization__")] + [idx["localization_reliable"]]]


def explain_case(ens, cls_full: np.ndarray, cls_occluded: np.ndarray, patch_tokens: np.ndarray, meta: pd.DataFrame) -> dict:
    """cls_full (D,), cls_occluded (64, D) raw CLS embeddings, patch_tokens (256, D), meta: one raw row."""
    member_p = ens.member_proba(cls_full[None, :], meta)
    stack = np.stack([p[0] for p in member_p.values()])  # (15, 7)
    proba = stack.mean(0)
    target = int(proba.argmax())
    occ_meta = pd.concat([meta] * len(cls_occluded), ignore_index=True)
    p_occ = ens.predict_proba(cls_occluded, occ_meta)[:, target]
    grp = groups_for(ens.clin_names)
    phis, baselines = [], []
    for (k, s), model in ens.members.items():
        xi, xc = ens.member_inputs(k, cls_full[None, :], meta)
        bg = ens.backgrounds[k]
        head = lambda img, clin, m=model: predict_proba(m, (img.astype(np.float32), clin.astype(np.float32)))
        value = coalition_value(head, xi, xc, bg["x_img"], bg["x_clin"], grp)
        phi = exact_group_shapley(value, len(PLAYERS))[:, 0, :]  # (4, 7)
        empty = value(frozenset())[0]
        phis.append(phi)
        baselines.append(empty)
    phi = np.mean(phis, axis=0)
    baseline = np.mean(baselines, axis=0)
    return {
        "probabilities": proba,
        "member_sd": stack.std(0, ddof=1),
        "member_probabilities": {f"fold{k}_seed{s}": p[0] for (k, s), p in member_p.items()},
        "predicted_index": target,
        "shapley_predicted_class": dict(zip(PLAYERS, phi[:, target])),
        "shapley_all_classes": phi,
        "shapley_baseline": baseline,
        "efficiency_gap": float(np.abs(phi.sum(0) - (proba - baseline)).max()),
        "occlusion_map": occlusion_map(proba[target], p_occ),
        **dict(zip(("eigencam", "eigencam_sign_r"), eigencam(patch_tokens, return_r=True))),
    }
