"""P9 feature sets F0-F5 (plan: docs/results.md, P9, Stage B1), development pool only.

F0 is the committed DINOv2 CLS (exactly what load_dev() returns). F1-F5 come from the P9 extraction files in
data/processed/HAM10000/image_features/p9/, each checked against its manifest SHA-256 and joined by image_id.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dataset import DATA_DIR, Split

P9_DIR = Path(DATA_DIR) / "image_features" / "p9"
F0_SHA256 = {  # docs/provenance.md (also checked by scripts/extract_dinov2_multiview.py): the committed F0 files
    "train": "6a4696edd4ae39e068058dc31da1b313fab4c186b7896225dcd19e4377cbc1fe",
    "validation": "89ee052ab74950706bd7aa7c4df4ba43a595b3076f9bc0d7279d967693454f44",
}
# name -> (unit, view file, columns) ; None = the committed F0. Order = the tie-break order (simpler first).
FEATURE_SETS = {
    "F0": None,
    "F1": ("s256c224", "orig", slice(None)),     # 224 px, 57% coverage, CLS + patch mean
    "F2": ("s256c224", "mean4", slice(None)),    # ... mean of the 4 flip views
    "F3": ("s224c224", "orig", slice(None)),     # 224 px, 75% coverage, CLS + patch mean
    "F4": ("s518c518", "orig", slice(0, 768)),   # 518 px, 75% coverage, CLS only
    "F5": ("s518c518", "orig", slice(None)),     # 518 px, 75% coverage, CLS + patch mean
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_feature_matrix(name: str, image_ids: np.ndarray, p9_dir: Path = P9_DIR) -> tuple[np.ndarray, dict]:
    """(N, D) float32 features of feature set `name` in the order of `image_ids` (development IDs), plus provenance."""
    unit, view, cols = FEATURE_SETS[name]
    parts, prov = [], {}
    for partition in ("train", "validation"):
        stem = f"dinov2mv_{unit}_{view}_{partition}"
        manifest = json.loads((p9_dir / f"{stem}_manifest.json").read_text(encoding="utf-8"))
        feats_path, index_path = p9_dir / f"{stem}_features.npy", p9_dir / f"{stem}_index.csv"
        for path, key in ((feats_path, "features_sha256"), (index_path, "index_sha256")):
            if _sha256(path) != manifest[key]:
                raise ValueError(f"{path} does not match its manifest ({key})")
        index = pd.read_csv(index_path).astype({"image_id": str})
        x = np.load(feats_path)
        if x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != 1536:
            raise ValueError(f"{feats_path}: expected float32 (N, 1536), got {x.dtype} {x.shape}")
        if len(index) != len(x) or not np.array_equal(index["row_index"].to_numpy(), np.arange(len(x))):
            raise ValueError(f"{index_path} does not index {feats_path}")
        parts.append(pd.DataFrame({"image_id": index["image_id"], "row": np.arange(len(x)), "partition": partition}))
        commits = manifest.get("git_commits") or {v: d.get("git_commits")
                                                  for v, d in manifest.get("derived_from", {}).items()}
        prov[partition] = {"features": feats_path.name, "features_sha256": manifest["features_sha256"],
                           "index_sha256": manifest["index_sha256"],
                           "manifest_sha256": _sha256(p9_dir / f"{stem}_manifest.json"),
                           "extraction_git_commits": commits}
        prov.setdefault("_arrays", {})[partition] = x
    lookup = pd.concat(parts, ignore_index=True).set_index("image_id")
    ids = pd.Index(np.asarray(image_ids).astype(str))
    if lookup.index.duplicated().any() or not ids.isin(lookup.index).all() or len(lookup) != len(ids):
        raise ValueError(f"{name}: the P9 files do not cover the requested development IDs exactly")
    rows = lookup.loc[ids]
    arrays = prov.pop("_arrays")
    out = np.empty((len(ids), arrays["train"][:, cols].shape[1]), dtype=np.float32)
    for partition in ("train", "validation"):
        m = (rows["partition"] == partition).to_numpy()
        out[m] = arrays[partition][rows["row"].to_numpy()[m]][:, cols]
    return out, {"feature_set": name, "unit": unit, "view": view,
                 "columns": [cols.start or 0, cols.stop or out.shape[1]], "files": prov}


def with_feature_set(dev: Split, name: str, p9_dir: Path = P9_DIR) -> tuple[Split, dict]:
    """The development split with x_img replaced by feature set `name` (F0 returns `dev` unchanged)."""
    if name not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {name!r}")
    if FEATURE_SETS[name] is None:  # F0: the committed CLS that load_dev() already returned; hash-checked here
        files = {}
        for partition, expected in F0_SHA256.items():
            path = Path(DATA_DIR) / "image_features" / f"dinov2_{partition}_embeddings.npy"
            if _sha256(path) != expected:
                raise ValueError(f"{path} does not match its provenance.md SHA-256")
            files[partition] = {"features": path.name, "features_sha256": expected}
        return dev, {"feature_set": "F0", "source": "committed dinov2_{train,validation}_embeddings.npy (load_dev)",
                     "files": files}
    x, prov = load_feature_matrix(name, dev.image_id, p9_dir)
    return dataclasses.replace(dev, x_img=x), prov
