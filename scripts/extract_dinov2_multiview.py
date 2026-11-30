"""P9 Stage B: multi-view DINOv2 features for the 8,005 development images (plan: docs/results.md, P9).

Run from the project root, on mains power, one unit at a time, in the plan's order:
  python scripts/extract_dinov2_multiview.py --unit s256c224 --views orig            # 1: with the reproduction gate
  python scripts/extract_dinov2_multiview.py --unit s224c224 --views orig            # 2
  python scripts/extract_dinov2_multiview.py --unit s518c518 --views orig            # 3 (about 4 h)
  python scripts/extract_dinov2_multiview.py --unit s256c224 --views hflip vflip hvflip   # 4
  python scripts/extract_dinov2_multiview.py --derive-mean4                          # F2: mean of the 4 s256c224 views

There is no partition option: only the train and validation image manifests are read (never the test partition).
An interrupted unit resumes from .p9_progress/; finished files are created once and never rewritten.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the pinned weights are in the local cache
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from src.feature_extraction.dinov2_extractor import DEFAULT_MODEL_ID, DEFAULT_REVISION, load_dinov2
from src.feature_extraction.dinov2_multiview import (UNITS, VIEWS, derive_view_mean, dev_image_list, extract_view,
                                                     make_featurizer, processor_kwargs, sha256)
from src.training.cv import environment

DATA = ROOT / "data" / "processed" / "HAM10000"
IMAGES = ROOT / "data" / "raw" / "HAM10000" / "images"
OUT = DATA / "image_features" / "p9"
PROGRESS = ROOT / ".p9_progress"
LOG = ROOT / "runs" / "console_logs" / "p9_extract.log"
REFERENCE_SHA256 = {  # docs/provenance.md: the committed 224-px CLS embeddings the gate must reproduce
    "train": "6a4696edd4ae39e068058dc31da1b313fab4c186b7896225dcd19e4377cbc1fe",
    "validation": "89ee052ab74950706bd7aa7c4df4ba43a595b3076f9bc0d7279d967693454f44",
}
WEIGHTS_SHA256 = "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"  # provenance.md, model.safetensors


def tee(message: str) -> None:
    print(message, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(message + "\n")


def gate_reference() -> dict:
    ref = {}
    for part, expected in REFERENCE_SHA256.items():
        emb_path = DATA / "image_features" / f"dinov2_{part}_embeddings.npy"
        if sha256(emb_path) != expected:
            sys.exit(f"{emb_path} does not match its provenance.md SHA-256; refusing to use it as the gate reference")
        index = pd.read_csv(DATA / "image_features" / f"dinov2_{part}_index.csv").sort_values("row_index")
        ref[part] = (np.load(emb_path), index["image_id"].astype(str).tolist())
    return ref


def main() -> None:
    ap = argparse.ArgumentParser(description="P9 multi-view DINOv2 extraction (development images only).")
    ap.add_argument("--unit", choices=list(UNITS))
    ap.add_argument("--views", nargs="+", choices=list(VIEWS), default=["orig"])
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--derive-mean4", action="store_true", help="write F2 = mean of the 4 s256c224 views")
    a = ap.parse_args()
    env = environment()
    if env["git_dirty"] is not False:
        sys.exit("src/, scripts/ or tests/ has uncommitted changes (or git is unavailable); commit first.")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    tee(f"--- {' '.join(sys.argv)}  (commit {env['git_commit']})")
    if a.derive_mean4:
        derive_view_mean("s256c224", VIEWS, OUT, "mean4")
        tee("derived s256c224 mean4 (F2)")
        return
    if a.unit is None:
        ap.error("--unit is required unless --derive-mean4")
    torch.set_num_threads(a.threads)
    from huggingface_hub import hf_hub_download
    import PIL
    import transformers
    weights = Path(hf_hub_download(DEFAULT_MODEL_ID, "model.safetensors", revision=DEFAULT_REVISION, local_files_only=True))
    if sha256(weights) != WEIGHTS_SHA256:
        sys.exit("cached DINOv2 weights do not match provenance.md; refusing to extract")
    processor, model = load_dinov2(DEFAULT_MODEL_ID, revision=DEFAULT_REVISION)
    rows = dev_image_list(DATA)
    settings = {"model_id": DEFAULT_MODEL_ID, "revision": DEFAULT_REVISION, "weights_sha256": WEIGHTS_SHA256,
                "processor_overrides": processor_kwargs(a.unit), "batch_size": a.batch_size,
                "torch_threads": torch.get_num_threads(), "git_commit": env["git_commit"],
                "versions": {"python": env["python"], "torch": torch.__version__, "transformers": transformers.__version__,
                             "numpy": np.__version__, "pillow": PIL.__version__}}
    featurize = make_featurizer(model, processor, a.unit)
    ref = gate_reference() if a.unit == "s256c224" and "orig" in a.views else None
    for view in a.views:
        extract_view(a.unit, view, rows, IMAGES, OUT, PROGRESS, featurize, settings, a.batch_size,
                     gate_reference=ref if view == "orig" else None, log=tee)
    tee(f"unit {a.unit} views {a.views}: done")


if __name__ == "__main__":
    main()
