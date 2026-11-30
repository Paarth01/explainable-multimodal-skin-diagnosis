"""Regression test for the overwrite guards on the writers of committed data (added after the 2026-11-29 incident).

Each script is COPIED into its own temporary folder; every script resolves its paths from its own location (or, for
the DINOv2 extractor's defaults, from the working directory, which is the temporary folder). A fake existing output is
created there and the copy is run without --force: it must refuse, and its folder must be left exactly as it was.
No script is ever run from the project tree, so the real data cannot be touched even if a guard is removed.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (script, an existing output that must block it), both relative to the project root / the sandbox
CASES = [
    ("create_dataset_splits.py", "data/processed/HAM10000/splits.csv"),
    ("verify_ham10000.py", "reports/dataset_validation/class_distribution.csv"),
    ("analyze_clinical_metadata.py", "reports/clinical_metadata/age_distribution.csv"),
    ("scripts/prepare_clinical_features.py", "artifacts/preprocessing/clinical_preprocessor.json"),
    ("scripts/train_image_baseline.py", "artifacts/image_baseline/mlp_best.pt"),
    ("scripts/extract_dinov2_features.py", "data/processed/HAM10000/image_features/dinov2_train_manifest.json"),
    ("scripts/extract_cnn_features.py", "data/processed/HAM10000/image_features/resnet50_train_embeddings.npy"),
]
ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def snapshot(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts}


def sandbox_with(script: str, marker: str, tmp: Path, source: Path = ROOT) -> Path:
    shutil.copytree(source / "src", tmp / "src", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp / script).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / script, tmp / script)
    (tmp / marker).parent.mkdir(parents=True, exist_ok=True)
    (tmp / marker).write_bytes(b"existing output")
    return tmp


def run_copy(sandbox: Path, script: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-X", "utf8", str(sandbox / script)], cwd=sandbox, env=ENV,
                          capture_output=True, text=True, timeout=600)


class TestOverwriteGuards(unittest.TestCase):
    def test_every_guarded_writer_refuses_without_force(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            self.assertNotIn(ROOT, base.parents)  # never inside the project
            boxes = [sandbox_with(s, m, base / str(i)) for i, (s, m) in enumerate(CASES)]
            before = [snapshot(b) for b in boxes]
            with ThreadPoolExecutor(len(CASES)) as pool:  # each copy imports torch/pandas: run them concurrently
                results = list(pool.map(run_copy, boxes, [s for s, _ in CASES]))
            for (script, _), box, snap, r in zip(CASES, boxes, before, results):
                with self.subTest(script=script):
                    self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
                    self.assertIn("refusing to overwrite", r.stderr)
                    self.assertEqual(snapshot(box), snap)  # nothing written, nothing changed


if __name__ == "__main__":
    unittest.main()
