from __future__ import annotations

import argparse
import filecmp
import json
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.preprocessing.image_preprocessor import (
    prepare_partition,
    validate_split_frames,
)


def main():
    parser = argparse.ArgumentParser(description="Validate HAM10000 images against existing splits.")
    parser.add_argument("--images-dir", default="data/raw/HAM10000/images")
    parser.add_argument("--splits-dir", default="data/processed/HAM10000")
    parser.add_argument("--output-dir", default="data/processed/HAM10000/image_manifests")
    parser.add_argument("--skip-sha256", action="store_true",
                        help="Skip file hash verification (not recommended).")
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    splits_dir = Path(args.splits_dir)
    output_dir = Path(args.output_dir)

    frames = {
        name: pd.read_csv(splits_dir / f"{name}.csv")
        for name in ("train", "validation", "test")
    }
    validate_split_frames(frames)

    # Guard (2026-11-29): build the manifests in a temporary folder first. Committed manifests are replaced only
    # if the new ones are byte-identical (the documented "re-download, verify, git diff is empty" flow); otherwise refuse.
    final_dir, output_dir = output_dir, Path(tempfile.mkdtemp(prefix="image_manifests_"))
    results = []
    for partition, frame in frames.items():
        output_csv = output_dir / f"image_manifest_{partition}.csv"
        result = prepare_partition(
            frame=frame,
            partition=partition,
            images_dir=images_dir,
            output_csv=output_csv,
            verify_sha256=not args.skip_sha256,
        )
        result["output"] = str(final_dir / f"image_manifest_{partition}.csv")  # record the final path, not the temporary one
        results.append(result)
        print(f"{partition}: {result['rows']} images validated -> {output_csv}")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_split_directory": str(splits_dir),
        "images_directory": str(images_dir),
        "partitions": results,
        "cross_partition_image_id_overlap": False,
    }
    (output_dir / "image_validation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    new_files = sorted(p.name for p in output_dir.iterdir())
    existing = [n for n in new_files if (final_dir / n).exists()]
    differ = [n for n in existing if not filecmp.cmp(output_dir / n, final_dir / n, shallow=False)]
    if differ:
        sys.exit(f"New manifests differ from the committed ones in {final_dir}: {differ}. Nothing was replaced; "
                 f"the new manifests are in {output_dir} for inspection.")
    final_dir.mkdir(parents=True, exist_ok=True)
    for n in new_files:
        if n not in existing:
            shutil.copy2(output_dir / n, final_dir / n)
    shutil.rmtree(output_dir)
    print(f"\nImage validation completed successfully ({len(existing)} manifests identical to the committed ones, "
          f"{len(new_files) - len(existing)} written).")


if __name__ == "__main__":
    main()
