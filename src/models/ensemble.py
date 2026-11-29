"""Save and load a cross-validation ensemble of FusionNet members (P5-style: mean of member probabilities).

Each member k (outer fold) has its own StandardScaler (image embedding) and ClinicalPreprocessor
(fitted on that fold's three training folds). Raw inputs are transformed per member, exactly as
``src.evaluation.final_test.member_inputs`` does, and the ensemble probability is the mean over members.
Scalers are stored as JSON parameters (exact float64 round trip), preprocessors with their own JSON
format, weights as state_dicts. A manifest records SHA-256 hashes of every file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.models.fusion import FusionNet
from src.preprocessing.clinical_preprocessor import ClinicalPreprocessor
from src.training.trainer import predict_proba


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scaler_to_dict(s: StandardScaler) -> dict:
    return {"mean_": s.mean_.tolist(), "scale_": s.scale_.tolist(), "var_": s.var_.tolist(),
            "n_samples_seen_": int(s.n_samples_seen_), "n_features_in_": int(s.n_features_in_)}


def scaler_from_dict(d: dict) -> StandardScaler:
    s = StandardScaler()
    s.mean_, s.scale_, s.var_ = (np.asarray(d[k], dtype=np.float64) for k in ("mean_", "scale_", "var_"))
    s.n_samples_seen_, s.n_features_in_ = d["n_samples_seen_"], d["n_features_in_"]
    return s


def save_ensemble(out: Path, config: dict, folds: dict, members: dict, backgrounds: dict, info: dict) -> dict:
    """Write an ensemble to a NEW folder ``out``.

    config: FusionNet settings {mode, reliability_mask, mask_p, clinical_off, d, heads, img_dim, clin_names}
    folds: {k: {"scaler": StandardScaler, "clinical": ClinicalPreprocessor, "age_fill": float}}
    members: {(k, seed): FusionNet}
    backgrounds: {k: {"image_id": array, "x_img": (50, D) scaled, "x_clin": (50, F) encoded}}
    """
    out.mkdir(parents=True)  # refuses an existing folder
    for k, f in folds.items():
        (out / f"scaler_fold{k}.json").write_text(json.dumps(scaler_to_dict(f["scaler"])), encoding="utf-8")
        f["clinical"].save(out / f"clinical_fold{k}.json")
    for (k, seed), model in members.items():
        torch.save(model.state_dict(), out / f"member_fold{k}_seed{seed}.pt")
    for k, b in backgrounds.items():
        np.savez(out / f"background_fold{k}.npz", image_id=np.asarray(b["image_id"]).astype(str),
                 x_img=b["x_img"], x_clin=b["x_clin"])
    manifest = {"config": config, "age_fill": {str(k): float(f["age_fill"]) for k, f in folds.items()},
                "members": [[int(k), int(s)] for k, s in members], **info}
    manifest["files"] = {p.name: _sha256(p) for p in sorted(out.iterdir())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class Ensemble:
    """A loaded ensemble. ``predict_proba(raw_x_img, raw_meta)`` -> (N, 7) mean of member probabilities."""

    def __init__(self, folder: Path, verify: bool = True):
        folder = Path(folder)
        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if verify:
            bad = [n for n, h in self.manifest["files"].items() if _sha256(folder / n) != h]
            if bad:
                raise ValueError(f"ensemble files changed since they were saved: {bad}")
        c = self.manifest["config"]
        self.clin_names = c["clin_names"]
        self.scalers, self.clinical, self.backgrounds, self.members = {}, {}, {}, {}
        for k in sorted({k for k, _ in self.manifest["members"]}):
            self.scalers[k] = scaler_from_dict(json.loads((folder / f"scaler_fold{k}.json").read_text(encoding="utf-8")))
            self.clinical[k] = ClinicalPreprocessor.load(folder / f"clinical_fold{k}.json")
            with np.load(folder / f"background_fold{k}.npz") as z:
                self.backgrounds[k] = {"image_id": z["image_id"], "x_img": z["x_img"], "x_clin": z["x_clin"]}
        for k, seed in self.manifest["members"]:
            model = FusionNet(self.clin_names, c["mode"], reliability_mask=c["reliability_mask"], mask_p=c["mask_p"],
                              age_fill=self.manifest["age_fill"][str(k)], clinical_off=c["clinical_off"],
                              d=c["d"], heads=c["heads"], img_dim=c["img_dim"])
            model.load_state_dict(torch.load(folder / f"member_fold{k}_seed{seed}.pt", weights_only=True))
            self.members[(k, seed)] = model.eval()

    def member_inputs(self, k: int, raw_x_img: np.ndarray, raw_meta: pd.DataFrame):
        return (self.scalers[k].transform(raw_x_img).astype(np.float32),
                self.clinical[k].transform(raw_meta.reset_index(drop=True)).to_numpy(np.float32))

    def member_proba(self, raw_x_img: np.ndarray, raw_meta: pd.DataFrame) -> dict:
        return {(k, s): predict_proba(m, self.member_inputs(k, raw_x_img, raw_meta)) for (k, s), m in self.members.items()}

    def predict_proba(self, raw_x_img: np.ndarray, raw_meta: pd.DataFrame) -> np.ndarray:
        return np.mean(list(self.member_proba(raw_x_img, raw_meta).values()), axis=0)
