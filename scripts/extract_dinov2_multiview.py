"""P9 Stage B: multi-view DINOv2 features for the 8,005 development images (plan: docs/results.md, P9).

Run from the project root, one unit at a time, in the plan's order (keep the charger connected and the lid open):
  python scripts/extract_dinov2_multiview.py --unit s256c224 --views orig            # 1: with the reproduction gate
  python scripts/extract_dinov2_multiview.py --unit s224c224 --views orig            # 2
  python scripts/extract_dinov2_multiview.py --unit s518c518 --views orig            # 3 (about 4 h)
  python scripts/extract_dinov2_multiview.py --unit s256c224 --views hflip vflip hvflip   # 4
  python scripts/extract_dinov2_multiview.py --derive-mean4                          # F2: mean of the 4 s256c224 views

There is no partition option: only the train and validation image manifests are read (never the test partition).
Batch size 2 and 4 torch threads are fixed: with them the committed CLS is reproduced exactly.
An interrupted unit resumes from .p9_progress/ if the extractor code is unchanged (docs-only commits are fine).
The full console output is appended to runs/console_logs/p9_extract.log.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the pinned weights are in the local cache
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "processed" / "HAM10000"
IMAGES = ROOT / "data" / "raw" / "HAM10000" / "images"
OUT = DATA / "image_features" / "p9"
PROGRESS = ROOT / ".p9_progress"
LOG = ROOT / "runs" / "console_logs" / "p9_extract.log"
BATCH_SIZE, THREADS = 2, 4
CODE_FILES = ("src/feature_extraction/dinov2_multiview.py", "src/feature_extraction/dinov2_extractor.py",
              "scripts/extract_dinov2_multiview.py")
REFERENCE_SHA256 = {  # docs/provenance.md: the committed 224-px CLS embeddings the gate must reproduce
    "train": "6a4696edd4ae39e068058dc31da1b313fab4c186b7896225dcd19e4377cbc1fe",
    "validation": "89ee052ab74950706bd7aa7c4df4ba43a595b3076f9bc0d7279d967693454f44",
}
WEIGHTS_SHA256 = "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"  # provenance.md, model.safetensors


class Tee:
    """Write a stream to the console and to the log (as in scripts/run_test.py)."""

    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, data):
        self.stream.write(data)
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def gate_reference(sha256) -> dict:
    import numpy as np
    import pandas as pd
    ref = {}
    for part, expected in REFERENCE_SHA256.items():
        emb_path = DATA / "image_features" / f"dinov2_{part}_embeddings.npy"
        if sha256(emb_path) != expected:
            sys.exit(f"{emb_path} does not match its provenance.md SHA-256; refusing to use it as the gate reference")
        index = pd.read_csv(DATA / "image_features" / f"dinov2_{part}_index.csv").sort_values("row_index")
        ref[part] = (np.load(emb_path), index["image_id"].astype(str).tolist())
    return ref


def run(a) -> None:
    from src.training.cv import environment
    from src.feature_extraction.dinov2_multiview import (UNITS, VIEWS, derive_view_mean, dev_image_list, extract_view,
                                                         make_featurizer, processor_kwargs, sha256)
    env = environment()
    if env["git_dirty"] is not False:
        sys.exit("src/, scripts/ or tests/ has uncommitted changes (or git is unavailable); commit first.")
    log(f"--- {' '.join(sys.argv)}  (commit {env['git_commit']})")
    if a.derive_mean4:
        derive_view_mean("s256c224", VIEWS, OUT, "mean4")
        log("derived s256c224 mean4 (F2)")
        return
    if a.unit is None:
        sys.exit("--unit is required unless --derive-mean4")
    import numpy as np
    import torch
    torch.set_num_threads(THREADS)
    import PIL
    import transformers
    from huggingface_hub import hf_hub_download
    from src.feature_extraction.dinov2_extractor import DEFAULT_MODEL_ID, DEFAULT_REVISION, load_dinov2
    weights = Path(hf_hub_download(DEFAULT_MODEL_ID, "model.safetensors", revision=DEFAULT_REVISION, local_files_only=True))
    if sha256(weights) != WEIGHTS_SHA256:
        sys.exit("cached DINOv2 weights do not match provenance.md; refusing to extract")
    processor, model = load_dinov2(DEFAULT_MODEL_ID, revision=DEFAULT_REVISION)
    rows = dev_image_list(DATA)
    settings = {"model_id": DEFAULT_MODEL_ID, "revision": DEFAULT_REVISION, "weights_sha256": WEIGHTS_SHA256,
                "processor_class": type(processor).__name__, "processor_overrides": processor_kwargs(a.unit),
                "batch_size": BATCH_SIZE, "torch_threads": torch.get_num_threads(),
                "code_sha256": {f: sha256(ROOT / f) for f in CODE_FILES},
                "versions": {"python": env["python"], "torch": torch.__version__, "transformers": transformers.__version__,
                             "numpy": np.__version__, "pillow": PIL.__version__}}
    featurize = make_featurizer(model, processor, a.unit)
    ref = gate_reference(sha256) if a.unit == "s256c224" and "orig" in a.views else None
    for view in a.views:
        extract_view(a.unit, view, rows, IMAGES, OUT, PROGRESS, featurize, settings, BATCH_SIZE,
                     gate_reference=ref if view == "orig" else None, log=log, git_commit=env["git_commit"])
    log(f"unit {a.unit} views {a.views}: done")


def main() -> None:
    ap = argparse.ArgumentParser(description="P9 multi-view DINOv2 extraction (development images only).")
    ap.add_argument("--unit", choices=["s256c224", "s224c224", "s518c518"])
    ap.add_argument("--views", nargs="+", choices=["orig", "hflip", "vflip", "hvflip"], default=["orig"])
    ap.add_argument("--derive-mean4", action="store_true", help="write F2 = mean of the 4 s256c224 views")
    a = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(LOG, "a", encoding="utf-8")
    saved = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = Tee(saved[0], log_file), Tee(saved[1], log_file)  # before transformers is imported
    try:
        run(a)
    except SystemExit as e:
        print(f"EXIT: {e}")
        raise
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        sys.stdout, sys.stderr = saved
        log_file.close()


if __name__ == "__main__":
    main()
