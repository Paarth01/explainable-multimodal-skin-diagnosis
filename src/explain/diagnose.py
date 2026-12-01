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


V1_PIPELINE = {"crop": 224, "processor_overrides": {}, "representation": "cls", "views": ["orig"]}  # attention_ensemble


def pipeline_for(manifest: dict) -> dict:
    """The image pipeline an ensemble was trained with. Ensembles saved before P9 have no "pipeline" entry: they use
    the committed 224-px CLS features (V1_PIPELINE)."""
    p = manifest.get("pipeline", V1_PIPELINE)
    if p["representation"] not in ("cls", "cls+patch_mean") or p["views"] != ["orig"]:
        raise ValueError(f"unsupported pipeline {p}")
    return p


STORED_NO_TEST_CAVEAT = "No held-out test estimate exists for this ensemble"  # stored in the P9 manifest before P10
P10_TEST_CAVEAT = (
    "Test result (P10; docs/results.md): balanced accuracy 0.711 [0.665, 0.760], macro-F1 0.694 [0.645, 0.734], with "
    "metadata as recorded; with \"unknown\" recoded to missing (the default) 0.711 and 0.693. It comes from the P10 "
    "comparison that kept this ensemble as the default, on a post-hoc second use of the HAM10000 test split, so it is not "
    "a clean held-out estimate. The test could not show whether this ensemble is better than the P5 ensemble "
    "(inconclusive; +0.018 of the +0.026 balanced-accuracy difference was the arm difference already seen on this test "
    "split in P5). This arm was declared after the P5 results were known, when it already had the highest clean test "
    "balanced accuracy of P5's 12 arms; in development cross-validation at 224 px (P3, the models behind the P5 "
    "ensembles) the two arms differed by -0.001 balanced accuracy, and their single members by +0.006 on test, so most "
    "of that +0.018 is probably specific to this test split; the intervals do not account for this selection. The "
    "project's pre-registered held-out result (P5) belongs to the earlier 224-px ensemble.")
CALIBRATION_CAVEAT = ("Probabilities come from class-weighted training and were not recalibrated: they are model scores, "
                      "not clinical risks.")  # added 2026-12-01 (audit d2-05); appended for every ensemble
AGE_CAVEAT = (  # P11 (docs/results.md, P11 B1; post-hoc, development data, single models); appended for every ensemble
    "Young patients (P11; post-hoc, development out-of-fold data, single models, not the 15-member ensembles): "
    "attention-based metadata fusion detected fewer melanomas than the image-only model in patients under 40. Under 30 "
    "(21 melanoma images, 10 lesions; wide intervals), melanoma recall was 0.21 for single members of the P9 ensemble's "
    "configuration against 0.44 for 518-px image-only (F5_R4: a configuration selected on these folds, optimistic and not "
    "a performance estimate), and 0.22 against 0.60 for single members of the P5 ensemble's 224-px attention arm. In "
    "return these fusion models raised fewer false melanoma alarms there. Read a low melanoma probability for a young "
    "patient with extra caution.")


def caveats_for(manifest: dict, v1_caveats: list[str]) -> list[str]:
    """Report caveats: the ensemble's own (P9 manifests carry them) or, for the P5 ensemble, the v1 list, which is
    the only one that quotes the P5 held-out result. The P9 manifest's stored "no held-out test estimate" caveat
    predates P10 and is replaced by the P10 result, keeping the development-CV estimate it carried (from the
    manifest); the artifact itself is never edited. CALIBRATION_CAVEAT and AGE_CAVEAT are appended in both cases."""
    if "caveats" not in manifest:
        return list(v1_caveats) + [CALIBRATION_CAVEAT, AGE_CAVEAT]
    replacement = P10_TEST_CAVEAT
    dev = manifest.get("development_cv_estimate")
    if dev:
        replacement += (" Development cross-validation estimate of the P9 procedure for this arm (single models, metadata "
                        f"as recorded): balanced accuracy {dev['balanced_accuracy']:.3f}, macro-F1 {dev['macro_f1']:.3f} "
                        "(docs/results.md, P9).")
    return ([replacement if c.startswith(STORED_NO_TEST_CAVEAT) else c for c in manifest["caveats"]]
            + [CALIBRATION_CAVEAT, AGE_CAVEAT])


def p9_caveats(balanced_accuracy: float, macro_f1: float) -> list[str]:
    """Caveats stored in the P9 ensemble's manifest on 2026-12-01, before P10 (caveats_for replaces the test caveat).
    They never quote the P5 held-out result, which belongs to the earlier 224-px ensemble; the numbers given are the
    Stage C development-CV estimate (single models)."""
    return [
        "Research prototype; not a medical device and not for clinical decisions.",
        "Trained on HAM10000 dermoscopic images (7 classes) only; other image types or diseases are out of scope.",
        "No held-out test estimate exists for this ensemble: it was built in P9, after the test set had been used once "
        "(P5), and was never evaluated on it. Development cross-validation estimate of the P9 procedure for this arm "
        f"(single models): balanced accuracy {balanced_accuracy:.3f}, macro-F1 {macro_f1:.3f} (docs/results.md, P9), "
        "with metadata as recorded (\"unknown\" kept). The default recoding of \"unknown\" to missing was not evaluated "
        "for this ensemble (the P8 addendum evaluated it for the P5 ensemble only). "
        "The P5 held-out result belongs to the earlier 224-px ensemble.",
        "Attention fusion was not shown to improve on the image-only model (H1 not supported in P3, P5 or P9).",
        "Trained with masking augmentation, so missing sex or site (including \"unknown\" recoded as missing) are inputs "
        "it has seen in training.",
        "Attention weights are not importance and are not shown. Shapley values are interventional and approximate per case.",
        "EigenCAM is class-agnostic (backbone-level): it does not show why the model chose a class.",
        "Occlusion uses grey blocks the model never saw in training; maps are nearly flat for very confident predictions. "
        "The P6 faithfulness checks were run on the 224-px P3 model; the 518-px explanations were not re-tested.",
    ]


def image_features(tokens: np.ndarray, representation: str) -> np.ndarray:
    """(B, T, 768) last_hidden_state -> (B, D) model input: CLS, or [CLS, mean of the patch tokens] (P9)."""
    if representation == "cls":
        return tokens[:, 0]
    import torch  # the extractor's exact operation (dinov2_multiview: h[:, 1:, :].mean(1) in torch float32)
    return np.concatenate([tokens[:, 0], torch.from_numpy(tokens[:, 1:]).mean(1).numpy()], axis=1)


def missing_label(player: str, mask_p: float) -> str:
    """Report label for a sex or site that was not provided. Masking-augmented members (mask_p > 0) were trained
    with the missing encoding; the others never saw it."""
    if mask_p > 0:
        return f"{player} (not provided: encoded as missing, seen in training through masking augmentation)"
    return f"{player} (not provided: encoded by a 'missing' input this model never saw in training)"


def groups_for(names: list[str]) -> list[list[int]]:
    idx = {n: i for i, n in enumerate(names)}
    return [[idx["age_scaled"], idx["age_reliable"]],
            [i for n, i in idx.items() if n.startswith("sex__")] + [idx["sex_reliable"]],
            [i for n, i in idx.items() if n.startswith("localization__")] + [idx["localization_reliable"]]]


def explain_case(ens, cls_full: np.ndarray, cls_occluded: np.ndarray, patch_tokens: np.ndarray, meta: pd.DataFrame) -> dict:
    """cls_full (D,), cls_occluded (64, D) raw image features (CLS, or CLS + patch mean for P9), patch_tokens (N, 768)
    of the unoccluded image, meta: one raw row."""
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
