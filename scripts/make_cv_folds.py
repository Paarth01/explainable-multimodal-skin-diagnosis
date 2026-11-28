"""Create lesion-grouped CV folds over train + validation (the development pool).

Writes data/processed/HAM10000/cv_folds.csv and cv_folds_manifest.json.
The test split is never read except to prove it is disjoint from the folds.
An existing fold file is never overwritten: re-running either confirms it is
identical or stops with an error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import sklearn

from src.data.dataset import DATA_DIR, load_dev, make_cv_folds


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = p.parse_args()

    dev = load_dev(args.data_dir)
    folds = make_cv_folds(dev, args.n_splits, args.seed)

    test_ids = set(pd.read_csv(args.data_dir / "test.csv")["image_id"].astype(str))
    test_lesions = set(pd.read_csv(args.data_dir / "test.csv")["lesion_id"].astype(str))
    if test_ids & set(folds["image_id"]) or test_lesions & set(folds["lesion_id"]):
        raise RuntimeError("Test images or lesions found in the development folds")

    out_csv = args.data_dir / "cv_folds.csv"
    out_json = args.data_dir / "cv_folds_manifest.json"
    if out_csv.exists():
        existing = pd.read_csv(out_csv)
        if existing.astype(str).equals(folds.astype(str)):
            print(f"{out_csv} already exists and is identical; nothing written.")
            return
        raise RuntimeError(f"{out_csv} exists and differs from the regenerated folds; refusing to overwrite.")

    folds.to_csv(out_csv, index=False)
    counts = folds.groupby(["fold", "dx"]).size().unstack(fill_value=0)
    manifest = {
        "description": "Lesion-grouped, class-stratified CV folds over train+validation. Test excluded.",
        "method": "sklearn.model_selection.StratifiedGroupKFold(shuffle=True), groups=lesion_id, y=dx",
        "n_splits": args.n_splits,
        "random_seed": args.seed,
        "sklearn_version": sklearn.__version__,
        "images": len(folds),
        "lesions": int(folds["lesion_id"].nunique()),
        "images_per_fold": folds["fold"].value_counts().sort_index().tolist(),
        "class_counts_per_fold": {int(k): row.to_dict() for k, row in counts.iterrows()},
        "test_disjoint": True,
        "source_sha256": {f: sha256(args.data_dir / f) for f in ("train.csv", "validation.csv")},
        "fold_file_sha256": sha256(out_csv),
    }
    out_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(counts.assign(total=counts.sum(axis=1)).to_string())
    print(f"\nWrote {out_csv} ({len(folds)} images, {manifest['lesions']} lesions) and {out_json}")


if __name__ == "__main__":
    main()
