from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_extraction.dinov2_extractor import (
    DEFAULT_MODEL_ID,
    DEFAULT_REVISION,
    extract_partition,
    load_dinov2,
)


def main():
    parser = argparse.ArgumentParser(description="Extract frozen DINOv2 ViT-B/14 CLS embeddings on CPU.")
    parser.add_argument("--images-dir", default="data/raw/HAM10000/images")
    parser.add_argument("--manifest-dir", default="data/processed/HAM10000/image_manifests")
    parser.add_argument("--output-dir", default="data/processed/HAM10000/image_features")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--partitions", nargs="+",
                        choices=["train", "validation", "test"],
                        default=["train", "validation", "test"])
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="pinned model revision (provenance.md)")
    args = parser.parse_args()
    # Guard (2026-11-29): a partition is complete once its manifest exists; complete embeddings are never overwritten.
    # Interrupted runs (embeddings + progress, no manifest) still resume. To rebuild, move the dinov2_<p>_* files aside.
    done = [p for p in (Path(args.output_dir) / f"dinov2_{s}_manifest.json" for s in args.partitions) if p.exists()]
    if done:
        raise SystemExit(f"{[str(p) for p in done]} exist (complete extractions); refusing to overwrite. "
                         "Move the dinov2_<partition>_* files aside to rebuild.")

    print(f"Loading {args.model_id} on CPU...")
    processor, model = load_dinov2(args.model_id, device="cpu", revision=args.revision)

    for partition in args.partitions:
        manifest_csv = Path(args.manifest_dir) / f"image_manifest_{partition}.csv"
        if not manifest_csv.is_file():
            raise FileNotFoundError(
                f"Missing {manifest_csv}. Run scripts/prepare_images.py first."
            )
        result = extract_partition(
            manifest_csv=manifest_csv,
            images_dir=args.images_dir,
            output_dir=args.output_dir,
            partition=partition,
            processor=processor,
            model=model,
            model_revision=args.revision,
            batch_size=args.batch_size,
            model_id=args.model_id,
            num_threads=args.num_threads,
        )
        print(f"Completed {partition}: {result['rows']} x {result['embedding_dimension']}")

    print("\nDINOv2 feature extraction completed.")


if __name__ == "__main__":
    main()
