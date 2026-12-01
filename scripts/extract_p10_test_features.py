"""P10: label-free DINOv2 features of the 2,008 test images (docs/p10_test_protocol.md §4). Takes NO options.

Units s256c224 (with the gate: its CLS must reproduce the committed dinov2_test_embeddings.npy) and s518c518 (the P9
ensemble's input), view orig, are written to data/processed/HAM10000/image_features/p10_test/ together with the console
log. The run refuses unless HEAD is the `p10-approved` commit and the working tree is clean outside that folder.

No label is read: the image list comes from dinov2_test_index.csv, read with usecols (row_index, image_id, sha256) after
its file hash is checked, and each image must match its recorded SHA-256. image_manifest_test.csv is never opened.
scripts/dry_run_p10.py calls extract() with 20 validation images standing in for the test list.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the pinned weights are in the local cache
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.feature_extraction.dinov2_multiview import extract_view, make_featurizer, processor_kwargs, sha256

DATA = ROOT / "data" / "processed" / "HAM10000"
IMAGES = ROOT / "data" / "raw" / "HAM10000" / "images"
OUT_SUBDIR = "data/processed/HAM10000/image_features/p10_test"
OUT = ROOT / OUT_SUBDIR
PROGRESS = ROOT / ".p10_progress"
LOG_NAME = "extract_log.txt"  # inside OUT, committed with the features (never runs/console_logs/)
APPROVED_TAG = "p10-approved"
BATCH_SIZE, THREADS = 2, 4
UNITS_TO_RUN = ("s256c224", "s518c518")
INDEX_COLUMNS = ["row_index", "image_id", "sha256"]  # never dx, dx_type or lesion_id
CODE_FILES = ("src/feature_extraction/dinov2_multiview.py", "src/feature_extraction/dinov2_extractor.py",
              "scripts/extract_p10_test_features.py")
WEIGHTS_SHA256 = "d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841"  # provenance.md


@dataclass
class Source:
    """What to extract: `partition` names the outputs; the index gives the label-free image list."""
    partition: str
    index: Path
    index_sha256: str
    embeddings: Path  # the committed 224-px CLS the s256c224 gate must reproduce
    embeddings_sha256: str
    limit: int | None = None  # dry run only: the first `limit` rows in index order


REAL = Source("test", DATA / "image_features" / "dinov2_test_index.csv",
              "3ab49d70308c3c3d231bab381c730e9cc6ef66dbc95a8920c37f4b3001647cff",
              DATA / "image_features" / "dinov2_test_embeddings.npy",
              "f7140031c515ff43ba8fcf13aa04f023de6f28558efd24e72b80877037034f11")


class Tee:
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


def image_list(src: Source) -> tuple[pd.DataFrame, np.ndarray]:
    """Label-free image list in row_index order, and the committed CLS rows in the same order."""
    if sha256(src.index) != src.index_sha256:
        raise ValueError(f"{src.index} does not match its expected SHA-256")
    idx = pd.read_csv(src.index, usecols=INDEX_COLUMNS, dtype={"image_id": str, "sha256": str})
    idx = idx.sort_values("row_index").reset_index(drop=True)
    if not np.array_equal(idx["row_index"].to_numpy(), np.arange(len(idx))) or idx["image_id"].duplicated().any():
        raise ValueError(f"{src.index}: row_index is not 0..N-1 or image IDs repeat")
    if sha256(src.embeddings) != src.embeddings_sha256:
        raise ValueError(f"{src.embeddings} does not match its expected SHA-256")
    emb = np.load(src.embeddings)
    if emb.shape != (len(idx), 768):
        raise ValueError(f"{src.embeddings} has shape {emb.shape}, expected ({len(idx)}, 768)")
    if src.limit is not None:
        idx, emb = idx.iloc[:src.limit].reset_index(drop=True), emb[:src.limit]
    rows = pd.DataFrame({"image_id": idx["image_id"], "image_file": idx["image_id"] + ".jpg",
                         "partition": src.partition, "image_sha256": idx["sha256"]})
    return rows, emb


def check_images(rows: pd.DataFrame, images_dir: Path) -> None:
    bad = [r.image_id for r in rows.itertuples() if sha256(images_dir / r.image_file) != r.image_sha256]
    if bad:
        raise ValueError(f"{len(bad)} image(s) differ from their recorded SHA-256 (first: {bad[:3]})")


def extract(src: Source, out_dir: Path, progress_dir: Path, git_commit: str | None, log=log) -> dict:
    import PIL
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from src.feature_extraction.dinov2_extractor import DEFAULT_MODEL_ID, DEFAULT_REVISION, load_dinov2
    torch.set_num_threads(THREADS)
    rows, ref = image_list(src)
    check_images(rows, IMAGES)
    log(f"{len(rows)} images ({src.partition}), all matching their recorded SHA-256")
    weights = Path(hf_hub_download(DEFAULT_MODEL_ID, "model.safetensors", revision=DEFAULT_REVISION, local_files_only=True))
    if sha256(weights) != WEIGHTS_SHA256:
        raise ValueError("cached DINOv2 weights do not match provenance.md")
    processor, model = load_dinov2(DEFAULT_MODEL_ID, revision=DEFAULT_REVISION)
    result = {}
    for unit in UNITS_TO_RUN:
        settings = {"model_id": DEFAULT_MODEL_ID, "revision": DEFAULT_REVISION, "weights_sha256": WEIGHTS_SHA256,
                    "processor_class": type(processor).__name__, "processor_overrides": processor_kwargs(unit),
                    "batch_size": BATCH_SIZE, "torch_threads": torch.get_num_threads(),
                    "code_sha256": {f: sha256(ROOT / f) for f in CODE_FILES},
                    "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                                 "transformers": transformers.__version__, "numpy": np.__version__,
                                 "pillow": PIL.__version__}}
        gate = {src.partition: (ref, rows["image_id"].tolist())} if unit == "s256c224" else None
        result[unit] = extract_view(unit, "orig", rows, IMAGES, out_dir, progress_dir, make_featurizer(model, processor, unit),
                                    settings, BATCH_SIZE, gate_reference=gate, log=log, git_commit=git_commit,
                                    partitions=(src.partition,))[src.partition]
    return result


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def guard() -> str:
    """The approved commit, or exit: HEAD must be the p10-approved commit, the tree clean outside OUT, .venv in use."""
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        sys.exit("Refusing to run: use .venv/Scripts/python.exe (the pinned environment).")
    try:
        tagged = git("rev-parse", f"{APPROVED_TAG}^{{commit}}")
    except subprocess.CalledProcessError:
        sys.exit(f"Refusing to run: tag {APPROVED_TAG!r} does not exist (the owner has not given the final go-ahead).")
    head = git("rev-parse", "HEAD")
    if head != tagged:
        sys.exit(f"Refusing to run: HEAD {head[:7]} is not the approved commit {tagged[:7]}.")
    if git("status", "--porcelain", "--untracked-files=all", "--", ".", f":(exclude){OUT_SUBDIR}"):
        sys.exit(f"Refusing to run: the working tree is not clean outside {OUT_SUBDIR}.")
    return head


def main() -> None:
    if len(sys.argv) > 1:
        sys.exit("extract_p10_test_features.py takes no command-line options (docs/p10_test_protocol.md §4).")
    head = guard()  # before any test file is opened
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / LOG_NAME, "a", encoding="utf-8") as log_file:
        saved = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(saved[0], log_file), Tee(saved[1], log_file)
        try:
            log(f"--- P10 test-feature extraction at approved commit {head}")
            extract(REAL, OUT, PROGRESS, head)
            log("P10 test-feature extraction complete")
        except SystemExit as e:
            print(f"EXIT: {e}")
            raise
        except BaseException:
            traceback.print_exc()
            raise
        finally:
            sys.stdout, sys.stderr = saved


if __name__ == "__main__":
    main()
