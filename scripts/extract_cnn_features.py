"""Extract frozen ResNet-50 / EfficientNet-B0 features for train, validation and test.

Writes data/processed/HAM10000/image_features/<backbone>_<partition>_{embeddings.npy,
index.csv,manifest.json}, using the same image manifests and row order as the
DINOv2 features. Existing outputs are never overwritten. Test features are
extracted for the final evaluation only; no model selection uses them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import transformers
from huggingface_hub import hf_hub_download

from src.feature_extraction.cnn_extractor import (BACKBONES, GEOMETRY, extract, load_backbone, load_geometry_processor,
                                                  normalisation_record)
from src.training.cv import environment


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--backbones", nargs="+", choices=list(BACKBONES), default=list(BACKBONES))
    p.add_argument("--partitions", nargs="+", choices=["train", "validation", "test"],
                   default=["train", "validation", "test"])
    p.add_argument("--images-dir", type=Path, default=ROOT / "data" / "raw" / "HAM10000" / "images")
    p.add_argument("--manifest-dir", type=Path, default=ROOT / "data" / "processed" / "HAM10000" / "image_manifests")
    p.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed" / "HAM10000" / "image_features")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-threads", type=int, default=4)
    args = p.parse_args()

    planned = [(b, part) for b in args.backbones for part in args.partitions]
    existing = [f"{b}_{part}" for b, part in planned if (args.output_dir / f"{b}_{part}_embeddings.npy").exists()]
    if existing:
        sys.exit(f"Outputs already exist for {existing}; refusing to overwrite.")

    torch.set_num_threads(args.num_threads)
    geometry = load_geometry_processor()
    for name in args.backbones:
        spec = BACKBONES[name]
        model, proc = load_backbone(name)
        weights = hf_hub_download(spec["repo"], spec["weights_file"], revision=spec["revision"], local_files_only=True)
        for part in args.partitions:
            frame = pd.read_csv(args.manifest_dir / f"image_manifest_{part}.csv")
            feats = extract(frame, args.images_dir, name, geometry, model, proc, batch_size=args.batch_size)

            stem = args.output_dir / f"{name}_{part}"
            tmp = Path(f"{stem}_embeddings.tmp.npy")
            np.save(tmp, feats)
            os.replace(tmp, f"{stem}_embeddings.npy")
            index = pd.DataFrame({"row_index": np.arange(len(frame)), "image_id": frame["image_id"], "dx": frame["dx"]})
            for col in ("lesion_id", "split", "sha256"):
                index[col] = frame[col].values
            index.to_csv(f"{stem}_index.csv", index=False)
            manifest = {
                "partition": part, "backbone": name, "model_repo": spec["repo"], "model_revision": spec["revision"],
                "weights_file": spec["weights_file"], "weights_sha256": sha256(weights),
                "representation": "pooler_output (global average pool), ImageNet classifier removed",
                "geometry": f"{GEOMETRY['repo']}@{GEOMETRY['revision']} processor without normalisation "
                            "(shortest edge 256 bicubic, centre crop 224, rescale 1/255): same pixels as DINOv2 features",
                "normalisation": normalisation_record(proc), "batch_size": args.batch_size, "num_threads": args.num_threads,
                "rows": len(frame), "embedding_dimension": spec["dim"], "dtype": "float32", "device": "cpu",
                "transformers": transformers.__version__, "environment": environment(),
                "embeddings_sha256": sha256(f"{stem}_embeddings.npy"),
                "test_partition_used_for_training_or_tuning": False,
            }
            Path(f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"{name} {part}: {feats.shape} -> {stem}_embeddings.npy", flush=True)


if __name__ == "__main__":
    main()
