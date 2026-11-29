"""Fit clinical preprocessing on train only, then transform all partitions."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.preprocessing import ClinicalPreprocessor
DATA_DIR = ROOT / "data" / "processed" / "HAM10000"
OUTPUT_DIR = DATA_DIR / "clinical_features"
ARTIFACT_PATH = ROOT / "artifacts" / "preprocessing" / "clinical_preprocessor.json"

PARTITIONS = {
    "train": DATA_DIR / "train.csv",
    "validation": DATA_DIR / "validation.csv",
    "test": DATA_DIR / "test.csv",
}

IDENTIFIER_COLUMNS = ["image_id", "lesion_id", "dx"]


def main() -> None:
    if ARTIFACT_PATH.exists() and "--force" not in sys.argv:  # guard added 2026-11-29
        sys.exit(f"{ARTIFACT_PATH} exists and is committed; refusing to overwrite (pass --force only to rebuild deliberately).")
    frames = {}
    for name, path in PARTITIONS.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing split file: {path}. Run create_dataset_splits.py first."
            )
        frames[name] = pd.read_csv(path)

    # Critical leakage safeguard: fit exclusively on training records.
    preprocessor = ClinicalPreprocessor()
    preprocessor.fit(frames["train"])

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    preprocessor.save(ARTIFACT_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "fit_partition": "train",
        "partitions_transformed": [],
        "feature_names": preprocessor.get_feature_names_out(),
        "artifact": str(ARTIFACT_PATH.relative_to(ROOT)),
    }

    for name, frame in frames.items():
        transformed = preprocessor.transform(frame)
        identifiers = frame[IDENTIFIER_COLUMNS].reset_index(drop=True)
        output = pd.concat(
            [identifiers, transformed.reset_index(drop=True)],
            axis=1,
        )
        output_path = OUTPUT_DIR / f"clinical_features_{name}.csv"
        output.to_csv(output_path, index=False)
        summary["partitions_transformed"].append({
            "partition": name,
            "rows": len(output),
            "output": str(output_path.relative_to(ROOT)),
        })
        print(f"{name}: {len(output)} rows -> {output_path}")

    manifest_path = OUTPUT_DIR / "clinical_preprocessing_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nClinical preprocessing completed.")
    print("Fitted only on: train")
    print("Feature count:", len(summary["feature_names"]))
    print("Saved fitted artifact:", ARTIFACT_PATH)
    print("Saved manifest:", manifest_path)


if __name__ == "__main__":
    main()
