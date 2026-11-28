"""Dry run of the P5 test pipeline with the validation partition substituted for the test set.

The temporary data directory copies the processed data WITHOUT any file whose name
contains "test" and without splits.csv, so no real test file or test label is opened. The validation files are
then copied in under the test names. `clinical_features_test.csv` is deliberately
absent, which proves the runner never reads it. The numbers are meaningless,
because validation images are inside the members' training data, and are discarded.
Only the fact that every stage ran is recorded.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import DATA_DIR
from src.evaluation.final_test import sha256_file

sys.path.insert(0, str(ROOT / "scripts"))
import run_test  # noqa: E402


def build_substitute(target: Path) -> dict:
    # Skip every *test* file and splits.csv (which also holds test rows): no real test label is copied.
    shutil.copytree(DATA_DIR, target, ignore=lambda _dir, names: [n for n in names if "test" in n or n == "splits.csv"])
    shutil.copyfile(DATA_DIR / "validation.csv", target / "test.csv")
    feat_src, feat_dst = DATA_DIR / "image_features", target / "image_features"
    for b in ("dinov2", "resnet50", "efficientnet_b0"):
        for suffix in ("embeddings.npy", "index.csv", "manifest.json"):
            shutil.copyfile(feat_src / f"{b}_validation_{suffix}", feat_dst / f"{b}_test_{suffix}")
    assert not (target / "clinical_features" / "clinical_features_test.csv").exists()
    return {name: ("manifest" if value == "manifest" else sha256_file(target / name))
            for name, value in run_test.REAL_EXPECTED.items()}


def main() -> None:
    base = Path(tempfile.gettempdir()) / "p5_dry_run"
    if base.exists():
        shutil.rmtree(base)  # our own scratch area from a previous dry run
    data_dir, out_root = base / "data", base / "out"
    expected = build_substitute(data_dir)
    attempt = run_test.run(run_test.Config(data_dir, out_root, expected, enforce_git=False, label="dry-run"))
    print(f"\nDRY RUN finished: {attempt}. Its numbers are meaningless (validation stand-in) and are discarded.")


if __name__ == "__main__":
    main()
