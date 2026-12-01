"""P9 multi-view DINOv2 feature extraction, development images only (plan: docs/results.md, P9, Stage B).

Per image and view, from ONE forward pass of frozen DINOv2 ViT-B/14:
  CLS        = last_hidden_state[:, 0]
  patch mean = last_hidden_state[:, 1:].mean(1)      (dinov2-base has no register tokens)
stored as 1,536 float32 values, CLS first. A view is the PIL image flipped BEFORE the processor.

Safety: the image list comes only from the train and validation image manifests and must equal the 8,005 IDs of
cv_folds.csv; nothing globs the image folder. P10 (docs/p10_test_protocol.md) reuses extract_view for the test
partition through its own driver (scripts/extract_p10_test_features.py), which builds a label-free test list. Partial work lives in a progress folder outside the tracked data; a
finished output file is created once (exclusive create) and is never reopened for writing.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image

PREFIX = "dinov2mv"
DIM = 1536
DEV_PARTITIONS = ("train", "validation")
UNITS = {  # name -> (shortest edge, centre crop); coverage is for a 600 x 450 image
    "s256c224": (256, 224),  # as the committed features (about 57% of the image)
    "s224c224": (224, 224),  # same 75% coverage as 518 px, at 224 px
    "s518c518": (518, 518),  # about 75% coverage at 518 px (DINOv2's native 37 x 37 patch grid)
}
VIEWS = ("orig", "hflip", "vflip", "hvflip")
GATE_TOL = 1e-4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def view_image(image: Image.Image, view: str) -> Image.Image:
    if view == "orig":
        return image
    if view == "hflip":
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if view == "vflip":
        return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if view == "hvflip":
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    raise ValueError(f"unknown view {view!r}")


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:  # same loading as the committed extractor (dinov2_extractor._load_rgb)
        return image.convert("RGB")


def processor_kwargs(unit: str) -> dict:
    edge, crop = UNITS[unit]
    return {"size": {"shortest_edge": edge}, "crop_size": {"height": crop, "width": crop}}


def make_featurizer(model, processor, unit: str) -> Callable[[list], np.ndarray]:
    """images -> (B, 1536) float32 [CLS, patch mean] for one unit; asserts the input size and token count."""
    import torch
    crop = UNITS[unit][1]
    tokens = (crop // 14) ** 2 + 1
    kwargs = processor_kwargs(unit)

    def featurize(images: list) -> np.ndarray:
        px = processor(images=images, return_tensors="pt", **kwargs)["pixel_values"]
        if tuple(px.shape[1:]) != (3, crop, crop):
            raise ValueError(f"{unit}: processor gave {tuple(px.shape)}, expected (B, 3, {crop}, {crop})")
        with torch.inference_mode():
            h = model(pixel_values=px).last_hidden_state
        if h.shape[1] != tokens or h.shape[2] != DIM // 2:
            raise ValueError(f"{unit}: model gave {tuple(h.shape)}, expected (B, {tokens}, {DIM // 2})")
        return torch.cat([h[:, 0, :], h[:, 1:, :].mean(1)], dim=1).to(torch.float32).cpu().numpy()

    return featurize


def dev_image_list(data_dir: Path) -> pd.DataFrame:
    """The 8,005 development images (train then validation manifest order); must equal cv_folds.csv."""
    frames = []
    for part in DEV_PARTITIONS:
        f = pd.read_csv(data_dir / "image_manifests" / f"image_manifest_{part}.csv", usecols=["image_id", "image_file"])
        frames.append(f.assign(partition=part))
    rows = pd.concat(frames, ignore_index=True).astype({"image_id": str})
    folds = pd.read_csv(data_dir / "cv_folds.csv", usecols=["image_id"]).astype({"image_id": str})
    if rows["image_id"].duplicated().any() or set(rows["image_id"]) != set(folds["image_id"]):
        raise ValueError("development image list does not equal the cv_folds.csv image IDs")
    if not (rows["image_file"] == rows["image_id"] + ".jpg").all():
        raise ValueError("an image_file does not match its image_id")
    return rows


def ids_sha256(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _exclusive_write(path: Path, data: bytes) -> None:
    with open(path, "xb") as f:  # refuses an existing file
        f.write(data)


def output_paths(out_dir: Path, unit: str, view: str, partition: str) -> dict:
    stem = f"{PREFIX}_{unit}_{view}_{partition}"
    return {"features": out_dir / f"{stem}_features.npy", "index": out_dir / f"{stem}_index.csv",
            "manifest": out_dir / f"{stem}_manifest.json"}


def extract_view(unit: str, view: str, rows: pd.DataFrame, images_dir: Path, out_dir: Path, progress_dir: Path,
                 featurize: Callable[[list], np.ndarray], settings: dict, batch_size: int = 2,
                 gate_reference: dict | None = None, log: Callable[[str], None] = print,
                 git_commit: str | None = None, partitions: tuple = DEV_PARTITIONS) -> dict:
    """Extract one (unit, view) for `partitions` (default: both development partitions). Returns {partition: manifest}.

    gate_reference: {partition: (embeddings (N, 768), image_ids list)} - the committed CLS to reproduce (unit s256c224,
    view orig); any row with max |diff| > GATE_TOL stops the run before anything is finalised.
    Resume is allowed when `settings` (which carry the code hashes, not the git commit) are unchanged; every session's
    git commit is listed in the manifest. The finished array is re-checked (finite, no exact zeros, the gate over all
    rows) before the output file is created.
    """
    if unit not in UNITS or view not in VIEWS:
        raise ValueError(f"unknown unit/view {unit}/{view}")
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for partition in partitions:
        paths = output_paths(out_dir, unit, view, partition)
        part = rows[rows["partition"] == partition].reset_index(drop=True)
        ids = part["image_id"].tolist()
        if paths["manifest"].exists():
            m = json.loads(paths["manifest"].read_text(encoding="utf-8"))
            if m.get("ids_sha256") != ids_sha256(ids) or sha256(paths["features"]) != m.get("features_sha256"):
                raise ValueError(f"{paths['manifest']} exists but does not match; refusing to continue")
            log(f"[{unit}/{view}/{partition}] already complete; skipped")
            result[partition] = m
            continue
        if paths["features"].exists() or paths["index"].exists():
            raise ValueError(
                f"{paths['features']} or its index exists without a manifest (a run stopped while finalising). If "
                f"{progress_dir / (paths['features'].stem + '.progress.json')} shows completed_rows equal to the partition "
                "size, delete this features/index pair and rerun with the same code; do not move the progress files.")
        partial = progress_dir / f"{paths['features'].stem}.partial.npy"
        prog = progress_dir / f"{paths['features'].stem}.progress.json"
        n = len(ids)
        start = 0
        state = {"unit": unit, "view": view, "partition": partition, "ids_sha256": ids_sha256(ids),
                 "settings": settings, "completed_rows": 0, "gate_max_abs_diff": 0.0, "seconds": 0.0,
                 "git_commits": [git_commit]}
        if prog.exists() and partial.exists():
            old = json.loads(prog.read_text(encoding="utf-8"))
            if any(old.get(k) != state[k] for k in ("unit", "view", "partition", "ids_sha256", "settings")):
                diff = [k for k in ("unit", "view", "partition", "ids_sha256", "settings") if old.get(k) != state[k]]
                raise ValueError(f"{prog} does not match this run ({', '.join(diff)} differ); move the progress files aside")
            state.update(completed_rows=old["completed_rows"], gate_max_abs_diff=old["gate_max_abs_diff"],
                         seconds=old["seconds"],
                         git_commits=old["git_commits"] + ([git_commit] if git_commit not in old["git_commits"] else []))
            start = int(state["completed_rows"])
            feats = np.lib.format.open_memmap(partial, mode="r+")
            if feats.shape != (n, DIM):
                raise ValueError(f"{partial} has shape {feats.shape}, expected {(n, DIM)}")
            log(f"[{unit}/{view}/{partition}] resuming at row {start} of {n}")
        elif prog.exists() or partial.exists():
            raise ValueError(f"incomplete progress files for {paths['features'].stem}; move them aside")
        else:
            feats = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(n, DIM))
            _atomic_json(prog, state)
        ref = None
        if gate_reference is not None:
            emb, ref_ids = gate_reference[partition]
            pos = {i: r for r, i in enumerate(ref_ids)}
            ref = emb[[pos[i] for i in ids]]
        t0, done_here, base_seconds = time.perf_counter(), 0, state["seconds"]
        for b in range(start, n, batch_size):
            e = min(b + batch_size, n)
            imgs = [view_image(load_rgb(images_dir / f), view) for f in part["image_file"].iloc[b:e]]
            x = featurize(imgs)
            if x.shape != (e - b, DIM) or not np.isfinite(x).all():
                raise ValueError(f"bad features for rows {b}:{e}")
            if ref is not None:
                d = float(np.abs(x[:, :DIM // 2] - ref[b:e]).max())
                state["gate_max_abs_diff"] = max(state["gate_max_abs_diff"], d)
                if d > GATE_TOL:
                    raise RuntimeError(f"GATE FAILED at rows {b}:{e}: CLS differs from the committed embeddings by {d:.3g}")
            feats[b:e] = x
            feats.flush()
            done_here += e - b
            elapsed = time.perf_counter() - t0
            state.update(completed_rows=e, seconds=base_seconds + elapsed)
            if e % 200 < batch_size or e == n:
                rate = elapsed / done_here
                later = int(rows["partition"].isin(partitions[partitions.index(partition) + 1:]).sum())
                eta = (n - e + later) * rate
                log(f"[{unit}/{view}/{partition}] {e}/{n}  {rate:.3f} s/image  this view done in {eta / 60:.0f} min "
                    f"(~{time.strftime('%a %H:%M', time.localtime(time.time() + eta))})"
                    + (f"  gate max diff {state['gate_max_abs_diff']:.2e}" if ref is not None else ""))
            _atomic_json(prog, state)
        final = np.array(feats)  # read the finished partial into memory
        del feats
        if not np.isfinite(final).all() or (final == 0).any():
            raise ValueError(f"{partial}: non-finite or exact-zero values (data lost in a crash?); move "
                             f"{partial.name} and {prog.name} aside and rerun this partition")
        if ref is not None:  # the gate over every row of the array that is about to be written
            state["gate_max_abs_diff"] = float(np.abs(final[:, :DIM // 2] - ref).max())
            if state["gate_max_abs_diff"] > GATE_TOL:
                raise RuntimeError(f"GATE FAILED on the finished array: {state['gate_max_abs_diff']:.3g}")
        buf = _npy_bytes(final)
        _exclusive_write(paths["features"], buf)
        index = pd.DataFrame({"row_index": np.arange(n), "image_id": ids})
        _exclusive_write(paths["index"], index.to_csv(index=False, lineterminator="\n").encode("utf-8"))
        manifest = {"unit": unit, "view": view, "partition": partition, "rows": n, "dim": DIM,
                    "layout": "[CLS (768), patch mean (768)] float32; patch mean = last_hidden_state[:, 1:].mean(1)",
                    "view_definition": "PIL image flipped before the processor (orig, hflip=left-right, vflip=top-bottom, hvflip=both)",
                    "ids_sha256": ids_sha256(ids), "settings": settings,
                    "features_sha256": sha256(paths["features"]), "index_sha256": sha256(paths["index"]),
                    "gate": None if ref is None else {"reference": "committed dinov2_" + partition + "_embeddings.npy",
                                                      "max_abs_diff_cls": state["gate_max_abs_diff"], "tolerance": GATE_TOL},
                    "git_commits": state["git_commits"], "extraction_seconds": round(state["seconds"], 1)}
        _exclusive_write(paths["manifest"], json.dumps(manifest, indent=1).encode("utf-8"))
        partial.unlink()
        prog.unlink()
        log(f"[{unit}/{view}/{partition}] complete: {n} rows" + (f", gate max diff {state['gate_max_abs_diff']:.2e}" if ref is not None else ""))
        result[partition] = manifest
    return result


def _npy_bytes(array: np.ndarray) -> bytes:
    import io
    b = io.BytesIO()
    np.save(b, np.ascontiguousarray(array, dtype=np.float32), allow_pickle=False)
    return b.getvalue()


def derive_view_mean(unit: str, views: tuple, out_dir: Path, name: str) -> dict:
    """Float64 mean of the listed views (in this order), cast to float32; written once per development partition."""
    result = {}
    for partition in DEV_PARTITIONS:
        srcs = [output_paths(out_dir, unit, v, partition) for v in views]
        mans = [json.loads(s["manifest"].read_text(encoding="utf-8")) for s in srcs]
        if len({m["ids_sha256"] for m in mans}) != 1:
            raise ValueError("views do not share the same image order")
        for s, m in zip(srcs, mans):
            if sha256(s["features"]) != m["features_sha256"] or sha256(s["index"]) != m["index_sha256"]:
                raise ValueError(f"{s['features']} or its index does not match its manifest")
        mean = np.mean([np.load(s["features"]).astype(np.float64) for s in srcs], axis=0).astype(np.float32)
        paths = output_paths(out_dir, unit, name, partition)
        _exclusive_write(paths["features"], _npy_bytes(mean))
        _exclusive_write(paths["index"], srcs[0]["index"].read_bytes())
        manifest = {"unit": unit, "view": name, "partition": partition, "rows": int(mean.shape[0]), "dim": DIM,
                    "layout": mans[0]["layout"], "view_definition": mans[0]["view_definition"],
                    "derived_from": {v: {"features_sha256": m["features_sha256"], "index_sha256": m["index_sha256"],
                                         "settings": m["settings"], "git_commits": m.get("git_commits")}
                                     for v, m in zip(views, mans)},
                    "derivation": f"float64 mean over views {list(views)} in this order, cast to float32",
                    "ids_sha256": mans[0]["ids_sha256"],
                    "features_sha256": sha256(paths["features"]), "index_sha256": sha256(paths["index"])}
        _exclusive_write(paths["manifest"], json.dumps(manifest, indent=1).encode("utf-8"))
        result[partition] = manifest
    return result
