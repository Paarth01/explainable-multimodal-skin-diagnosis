"""Research prototype: diagnose ONE dermoscopic image with age, sex and site, and write an explained report.

Usage (PowerShell, from the project root):
  python scripts/diagnose.py --image path\\to\\ISIC_xxxxxxx.jpg --age 45 --sex male --site back --out $env:TEMP\\my_case

Pipeline: pixels -> frozen DINOv2 (pinned revision, local cache) -> a saved 15-member ensemble (mean probability)
-> explanations (exact grouped Shapley values, occlusion, EigenCAM). The default ensemble is the P9 one
(artifacts/attention_maskaug_ensemble_p9: 518 px, CLS + patch mean, attention fusion with masking augmentation;
tested in P10, a disclosed second use of the test split). The P5 ensemble (224 px CLS; P5, the pre-registered held-out
test) is --ensemble artifacts/attention_ensemble.
The image pipeline comes from the ensemble's manifest (built-in 224-px CLS for the P5 ensemble); the caveats are the
manifest's, with its pre-P10 test caveat replaced by the P10 result, or CAVEATS_V1 for the P5 ensemble
(src/explain/diagnose.caveats_for).
Writes report.md, report.json and figure.png to a NEW folder (refuses to overwrite).

NOT A MEDICAL DEVICE. This is a research prototype trained on HAM10000 (dermoscopic images, 7 classes).
Do not use it for clinical decisions. Do not run it on held-out test images: the test set was used in P5 and a second
and final time in P10.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

from src.baselines.image_baseline import CLASSES
from src.explain.diagnose import (PLAYERS, caveats_for, explain_case, image_features, missing_label, pipeline_for,
                                  prepare_metadata)
from src.explain.xai import GRID, dino_tokens, load_dinov2, occlude, overlay
from src.models.ensemble import Ensemble
from src.training.trainer import predict_proba

ENSEMBLE = ROOT / "artifacts" / "attention_maskaug_ensemble_p9"  # P9 default (user's decision, 2026-12-01)
DEFAULT_224 = ({}, {"size": {"shortest_edge": 256}, "crop_size": {"height": 224, "width": 224}})
NAMES = {"akiec": "actinic keratosis / intraepithelial carcinoma", "bcc": "basal cell carcinoma",
         "bkl": "benign keratosis-like lesion", "df": "dermatofibroma", "mel": "melanoma",
         "nv": "melanocytic nevus", "vasc": "vascular lesion"}
CAVEATS_V1 = [  # artifacts/attention_ensemble only: the one ensemble with a held-out (P5) result
    "Research prototype; not a medical device and not for clinical decisions.",
    "Trained on HAM10000 dermoscopic images (7 classes) only; other image types or diseases are out of scope.",
    "Held-out test performance of this ensemble: balanced accuracy 0.685 [0.637, 0.736], macro-F1 0.678 (docs/results.md, P5), "
    "with metadata as recorded. With \"unknown\" recoded to missing (the default) it also scored 0.685 on test (P10, a "
    "post-hoc second use of the test split, so not a clean held-out estimate); in P5, with all metadata missing, it kept "
    "balanced accuracy 0.685, but its macro-F1 fell from 0.678 to 0.648 and its accuracy from 0.793 to 0.764 "
    "(docs/results.md, P8 section C).",
    "Attention fusion was not shown to improve on the image-only model (H1 not supported).",
    "Attention weights are not importance and are not shown. Shapley values are interventional and approximate per case.",
    "EigenCAM is class-agnostic (backbone-level): it does not show why the model chose a class.",
    "Occlusion uses grey blocks the model never saw in training; maps are nearly flat for very confident predictions.",
]


DATA = ROOT / "data" / "processed" / "HAM10000"
CLS_TOL, PROBA_TOL = 1e-3, 1e-4  # the P6 tolerances for recomputed CLS tokens and probabilities


def find_development_image(cls: np.ndarray):
    """Closest cached development embedding (train + validation only; no test file is read): (image_id, max |diff|)."""
    best = (None, float("inf"))
    for part in ("train", "validation"):
        emb = np.load(DATA / "image_features" / f"dinov2_{part}_embeddings.npy", mmap_mode="r")
        idx = pd.read_csv(DATA / "image_features" / f"dinov2_{part}_index.csv")
        diff = np.abs(np.asarray(emb[idx["row_index"].to_numpy()], dtype=np.float32) - cls[None, :]).max(1)
        j = int(diff.argmin())
        if diff[j] < best[1]:
            best = (str(idx["image_id"].iloc[j]), float(diff[j]))
    return best


def recorded_metadata(image_id: str) -> pd.DataFrame:
    for part in ("train", "validation"):
        df = pd.read_csv(DATA / f"{part}.csv", usecols=["image_id", "age", "sex", "localization"])
        row = df[df["image_id"] == image_id]
        if not row.empty:
            return row[["age", "sex", "localization"]].reset_index(drop=True)
    raise KeyError(image_id)


def figure(rgb, eig, occ, phi, title, target, crop=224):
    font = ImageFont.load_default(size=12)
    pos = np.clip(occ, 0, None)
    panels = [rgb, overlay(rgb, eig), overlay(rgb, pos / (pos.max() + 1e-12))]
    canvas = Image.new("RGB", (3 * 234 + 300, 300), "white")
    d = ImageDraw.Draw(canvas)
    d.text((4, 4), title, fill="black", font=font)
    first = "image (224 crop)" if crop == 224 else f"image ({crop} crop, shown at 224)"
    for j, (p, lab) in enumerate(zip(panels, (first, "EigenCAM (class-agnostic)", f"occlusion for p({target})"))):
        canvas.paste(Image.fromarray(p), (j * 234, 30))
        d.text((j * 234 + 4, 258), lab, fill="black", font=font)
    x0, mid, vmax = 3 * 234 + 10, 3 * 234 + 150, max(abs(v) for v in phi.values()) or 1.0
    d.text((x0, 30), f"Shapley values for p({target})", fill="black", font=font)
    for i, (k, v) in enumerate(phi.items()):
        y = 60 + 45 * i
        x1 = mid + 120 * v / vmax
        d.rectangle([min(mid, x1), y, max(mid, x1), y + 22], fill=(214, 39, 40) if v > 0 else (31, 119, 180))
        d.text((x0, y + 4), k, fill="black", font=font)
        d.text((x0 + 40, y + 24), f"{v:+.3f}", fill="black", font=font)
    return canvas


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--age", default="")
    ap.add_argument("--sex", default="", help="male / female / unknown / empty for missing")
    ap.add_argument("--site", default="", help="HAM10000 localization, e.g. back, face, lower extremity; empty for missing")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keep-unknown", action="store_true", help='do not recode "unknown" sex/site as missing')
    ap.add_argument("--ensemble", type=Path, default=ENSEMBLE)
    a = ap.parse_args(argv)
    if a.out.exists():
        sys.exit(f"{a.out} exists; refusing to overwrite.")
    ens_path = a.ensemble.resolve()
    ensemble_label = str(ens_path.relative_to(ROOT)) if ens_path.is_relative_to(ROOT) else ens_path.name  # no local paths
    ens = Ensemble(a.ensemble)
    torch.set_num_threads(int(ens.manifest["environment"]["torch_threads"]))
    try:
        meta, notes = prepare_metadata(a.age, a.sex, a.site, a.keep_unknown)
    except ValueError as e:
        sys.exit(str(e))
    known_sites = {c for c in ens.clinical[0].localization_categories_ if not c.startswith("__")}
    site_used = meta["localization"].iloc[0]
    unseen_site = site_used is not None and site_used != "unknown" and site_used not in known_sites
    if unseen_site:
        notes.append(f'site "{site_used}" was not seen in training: it is encoded as unseen (flag 0)')
    for field, value in (("sex", meta["sex"].iloc[0]), ("site", site_used)):
        if value == "unknown":
            notes.append(f'{field} "unknown" was kept (--keep-unknown): it uses the trained "unknown" input. Recorded '
                         '"unknown" values pushed every earlier model without reliability masking towards nv '
                         "(results.md P4-P6; not measured for the 518-px ensemble).")
    pipe = pipeline_for(ens.manifest)
    caveats = caveats_for(ens.manifest, CAVEATS_V1)
    crop = int(pipe["crop"])
    proc, dino = load_dinov2()
    img = Image.open(a.image).convert("RGB")
    px = proc(images=[img], return_tensors="pt", **pipe["processor_overrides"])["pixel_values"][0]
    if tuple(px.shape) != (3, crop, crop):
        sys.exit(f"processor gave {tuple(px.shape)}, expected (3, {crop}, {crop})")
    tokens = dino_tokens(dino, torch.stack([px] + [occlude(px, [b]) for b in range(GRID * GRID)]))  # same batching as P6
    feats = image_features(tokens, pipe["representation"])
    r = explain_case(ens, feats[0], feats[1:], tokens[0, 1:], meta)
    target = CLASSES[r["predicted_index"]]
    image_id = a.image.stem
    # development-image detection always uses the committed 224-px CLS (one extra 224-px pass for other pipelines)
    cls224 = tokens[0, 0] if pipe["processor_overrides"] in DEFAULT_224 and pipe["representation"] == "cls" else \
        dino_tokens(dino, proc(images=[img], return_tensors="pt")["pixel_values"])[0, 0]
    match_id, cls_diff = find_development_image(cls224)
    check = None
    if cls_diff <= CLS_TOL:
        folds = pd.read_csv(DATA / "cv_folds.csv", usecols=["image_id", "fold"])
        fold = int(folds.loc[folds["image_id"] == match_id, "fold"].iloc[0])
        image_id = match_id
        notes.append(f"This image matches development image {match_id} (fold {fold}; CLS max difference {cls_diff:.1e}): "
                     "9 of the 15 members trained on it, 3 used it for early stopping and 3 held it out, so this is NOT an "
                     "out-of-sample prediction.")
        rec = recorded_metadata(match_id)
        held_out = ens.members[(fold, 0)]
        got = predict_proba(held_out, ens.member_inputs(fold, feats[0][None, :], rec))[0]
        oof = ens.manifest.get("oof_predictions")
        if oof:  # P9: the candidate's stored float32 out-of-fold probabilities
            with np.load(ROOT / oof["file"], allow_pickle=False) as z:
                m = (z["seed"] == 0) & (z["image_id"] == match_id)
                want = z["proba"][m][0].astype(np.float64)
            source = oof["file"]
        else:  # the P5 ensemble: the saved P3 out-of-fold probabilities
            saved = pd.read_csv(ROOT / "runs" / "p3_fusion" / "attention" / "predictions.csv")
            want = saved[(saved.seed == 0) & (saved.image_id == match_id)][[f"p_{c}" for c in CLASSES]].to_numpy()[0]
            source = "runs/p3_fusion/attention/predictions.csv"
        check = float(np.abs(got - want).max())
        status = "PASS" if check <= PROBA_TOL else "FAIL"
        notes.append(f"Consistency check {status}: with the recorded metadata, the held-out seed-0 member reproduces its "
                     f"saved out-of-fold probabilities ({source}) to {check:.1e} (tolerance {PROBA_TOL:g}).")
        used = (meta["age"].iloc[0], meta["sex"].iloc[0], meta["localization"].iloc[0])
        recorded = (rec["age"].iloc[0], rec["sex"].iloc[0], rec["localization"].iloc[0])
        same = all((pd.isna(u) and pd.isna(v)) or u == v for u, v in zip(used, recorded))
        if not same:
            fmt = lambda v: "missing" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
            notes.append(f"The metadata used (age {fmt(used[0])}, sex {fmt(used[1])}, site {fmt(used[2])}) differ from the "
                         f"record (age {fmt(recorded[0])}, sex {fmt(recorded[1])}, site {fmt(recorded[2])}); "
                         "the report uses the metadata used.")
    else:
        notes.append("This image does not match any cached development image. If it is a HAM10000 test image, note that the "
                     "test set was used in P5 and P10 and this output is not an evaluation.")
    a.out.mkdir(parents=True)
    rgb = (np.clip(px.permute(1, 2, 0).numpy() * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]), 0, 1) * 255).astype(np.uint8)
    if crop != 224:  # the figure layout shows 224-px panels
        rgb = np.asarray(Image.fromarray(rgb).resize((224, 224), Image.BILINEAR))
    phi = {k: float(v) for k, v in r["shapley_predicted_class"].items()}
    occ_max = float(r["occlusion_map"].max())
    if occ_max < 0.01:
        notes.append(f"The occlusion map is nearly flat (largest single-block drop {occ_max:.4f}); its colours are not meaningful.")
    if abs(r["eigencam_sign_r"]) < 0.3:
        notes.append(f"EigenCAM's orientation is weakly determined for this image (|r| = {abs(r['eigencam_sign_r']):.2f}); "
                     "its hot and cold regions could be swapped.")
    labels = {"image": "image"}
    for player, value, key in (("age", meta["age"].iloc[0], "age"), ("sex", meta["sex"].iloc[0], "sex"),
                               ("site", meta["localization"].iloc[0], "site")):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            labels[player] = (f"{player} (not provided: training median used)" if player == "age" else
                              missing_label(player, float(ens.manifest["config"]["mask_p"])))
        else:
            labels[player] = player
    if unseen_site:
        labels["site"] = "site (not a training category: encoded by an 'unseen' input never seen in training)"
    figure(rgb, r["eigencam"], r["occlusion_map"], phi, f"{image_id}: predicted {target} ({r['probabilities'][r['predicted_index']]:.2f})",
           target, crop).save(a.out / "figure.png")
    order = np.argsort(-r["probabilities"])
    report = {"image": str(a.image), "metadata_used": {"age": meta["age"].iloc[0], "sex": meta["sex"].iloc[0], "site": meta["localization"].iloc[0]},
              "metadata_entered": {"age": a.age, "sex": a.sex, "site": a.site},
              "prediction": target, "probabilities": {CLASSES[i]: float(r["probabilities"][i]) for i in order},
              "member_sd": {CLASSES[i]: float(r["member_sd"][i]) for i in order},
              "shapley_predicted_class": phi, "shapley_baseline_predicted_class": float(r["shapley_baseline"][r["predicted_index"]]),
              "shapley_efficiency_gap": r["efficiency_gap"], "occlusion_max_drop": occ_max,
              "eigencam_sign_r": float(r["eigencam_sign_r"]), "notes": notes, "caveats": caveats,
              "ensemble": ensemble_label, "pipeline": pipe,
              "development_consistency_check_max_abs_diff": check, "ensemble_manifest_commit": ens.manifest["environment"]["git_commit"]}
    (a.out / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    lines = [f"# Diagnosis report (research prototype): {image_id}", "",
             f"**Predicted class: {target}** ({NAMES[target]}), probability {r['probabilities'][r['predicted_index']]:.3f} "
             f"(mean of 15 models; SD across models {r['member_sd'][r['predicted_index']]:.3f}).", "",
             "| Class | Probability |", "|---|---|"]
    lines += [f"| {CLASSES[i]} ({NAMES[CLASSES[i]]}) | {r['probabilities'][i]:.3f} |" for i in order]
    shown = {k: ("missing" if v is None or (isinstance(v, float) and np.isnan(v)) else v) for k, v in report["metadata_used"].items()}
    lines += ["", f"**Metadata used:** age {shown['age']}, sex {shown['sex']}, site {shown['site']}.", "",
              f"**What moved p({target})** (exact grouped Shapley values; they sum to the probability minus the "
              f"background average {report['shapley_baseline_predicted_class']:.3f}):", ""]
    lines += [f"- {labels[k]}: {v:+.3f}" for k, v in phi.items()]
    lines += ["", f"Largest single-block occlusion drop: {occ_max:.4f}. EigenCAM sign strength |r|: {abs(r['eigencam_sign_r']):.2f}."]
    lines += ["", "![explanations](figure.png)", "",
              f"The figure shows the {crop} x {crop} crop the model sees (displayed at 224 x 224), EigenCAM (class-agnostic) and the occlusion map "
              f"(blocks whose greying-out lowers p({target}) most are hottest).", ""]
    if notes:
        lines += ["**Notes**", ""] + [f"- {n}" for n in notes] + [""]
    lines += ["**Caveats**", ""] + [f"- {c}" for c in caveats]
    (a.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:3]))
    print("Report written to", a.out)


if __name__ == "__main__":
    main()
