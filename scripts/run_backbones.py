"""P3b: frozen ResNet-50 and EfficientNet-B0 backbones under the P3 protocol (test never used).

Synopsis Objective 6 asks for ResNet-50 and EfficientNet-B0 baselines trained
under identical settings, and its Problem Statement asks to separate the
backbone effect from the fusion effect. Each CNN backbone gets the same three
FusionNet arms as DINOv2 in P3 (fusion_image, concat, attention), with the same
code (src/training/fusion_experiments.py), recipe, folds and seeds. The DINOv2
arms are reused from runs/p3_fusion (commit 79d4aa3; the refactored code
reproduces them bit-for-bit).

Pre-registered analysis (fixed before any CNN result existed):
  PRIMARY (synopsis Objective 6, literal): the proposed model vs the CNN baselines.
    dinov2/attention - resnet50/fusion_image
    dinov2/attention - efficientnet_b0/fusion_image
    Same rule as P3: intersection-union on balanced accuracy and macro-F1, Holm
    across these 2 comparisons within each metric, SESOI 0.02 for "equivalent",
    AUROC descriptive. These contrasts mix backbone and fusion; the secondary
    decomposition separates them.
  SECONDARY (decomposition, exploratory, uncorrected):
    backbone effect, image-only: dinov2 - resnet50, dinov2 - efficientnet_b0,
      resnet50 - efficientnet_b0 (fusion_image arms)
    fusion effect within each CNN backbone b: b/attention - b/fusion_image,
      b/concat - b/fusion_image, b/attention - b/concat
    (amendment, before any result) dinov2/attention - dinov2/fusion_image, and
      like-for-like dinov2/attention - b/attention, dinov2/concat - b/concat
  Scope: CNN baselines are frozen-feature probes under the identical head and
  recipe; conclusions do not extend to fine-tuned CNNs. A primary "improvement"
  is a system-level result and does not change the status of H1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import load_dev, load_folds
from src.training.cv import prepare_fold, run_cv
from src.training.fusion_experiments import (D, DESCRIPTIVE_METRICS, HEADS, PRIMARY_METRICS, RECIPE,
                                             compare_families, fusion)

CNN_BACKBONES = ("resnet50", "efficientnet_b0")
ARMS = {  # name: (mode, reliability_mask, mask_p, clinical_off), identical to P3
    "fusion_image": ("image", False, 0.0, False),
    "concat": ("concat", False, 0.0, False),
    "attention": ("attention", False, 0.0, False),
}
PRIMARY = [("dinov2/attention", "resnet50/fusion_image"), ("dinov2/attention", "efficientnet_b0/fusion_image")]
SECONDARY = [
    ("dinov2/fusion_image", "resnet50/fusion_image"),
    ("dinov2/fusion_image", "efficientnet_b0/fusion_image"),
    ("resnet50/fusion_image", "efficientnet_b0/fusion_image"),
    ("dinov2/attention", "dinov2/fusion_image"),  # P3 term of the primary decomposition (amendment)
] + [(f"{b}/{x}", f"{b}/{y}") for b in CNN_BACKBONES
     for x, y in (("attention", "fusion_image"), ("concat", "fusion_image"), ("attention", "concat"))] + [
    (f"dinov2/{arm}", f"{b}/{arm}") for b in CNN_BACKBONES for arm in ("attention", "concat")  # like-for-like (amendment)
]


def verified_features(backbone: str) -> dict:
    """Check train/validation embeddings against their manifests; return the provenance to record."""
    feat_dir = ROOT / "data" / "processed" / "HAM10000" / "image_features"
    record = {}
    for part in ("train", "validation"):
        manifest = json.loads((feat_dir / f"{backbone}_{part}_manifest.json").read_text())
        actual = hashlib.sha256((feat_dir / f"{backbone}_{part}_embeddings.npy").read_bytes()).hexdigest()
        if actual != manifest["embeddings_sha256"]:
            raise ValueError(f"{backbone}_{part}_embeddings.npy does not match its manifest SHA-256")
        record[part] = {"embeddings_sha256": actual, "model_revision": manifest["model_revision"],
                        "weights_sha256": manifest["weights_sha256"],
                        "extracted_at_commit": manifest["environment"]["git_commit"],
                        "normalisation": manifest["normalisation"]}
    return record


def load_results(p3_dir: Path, out_dir: Path) -> dict:
    """All available arms keyed "<backbone>/<arm>", with the experiment label set to that key."""
    results = {}
    sources = [("dinov2", p3_dir)] + [(b, out_dir / b) for b in CNN_BACKBONES]
    for backbone, directory in sources:
        for arm in ARMS:
            path = directory / arm / "results.json"
            if path.exists():
                r = json.loads(path.read_text())
                results[f"{backbone}/{arm}"] = {**r, "experiment": f"{backbone}/{arm}"}
    return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--backbones", nargs="+", choices=CNN_BACKBONES, default=list(CNN_BACKBONES))
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "p3b_backbones")
    p.add_argument("--p3-dir", type=Path, default=ROOT / "runs" / "p3_fusion")
    args = p.parse_args()

    existing = [f"{b}/{a}" for b in args.backbones for a in args.arms
                if (args.out_dir / b / a / "results.json").exists()]
    if existing:
        sys.exit(f"Results already exist for {existing}; refusing to overwrite. Use a new --out-dir.")

    provenance = {b: verified_features(b) for b in args.backbones}  # fail fast, before any training
    for backbone in args.backbones:
        dev = load_dev(backbone=backbone)
        folds = load_folds(dev)
        fold_data = [prepare_fold(dev, folds, k) for k in range(int(folds.max()) + 1)]
        for arm in args.arms:
            mode, reliability_mask, mask_p, clinical_off = ARMS[arm]
            config = {"backbone": backbone, "embedding_dim": int(dev.x_img.shape[1]),
                      "features": provenance[backbone], "mode": mode,
                      "reliability_mask": reliability_mask, "mask_p": mask_p, "clinical_off": clinical_off,
                      "d": D, "heads": HEADS, **RECIPE, "loss": "class-weighted cross-entropy",
                      "selection": "early stopping on inner-fold macro-F1"}
            run_cv(arm, fusion(mode, reliability_mask, mask_p, clinical_off), fold_data, args.seeds,
                   args.out_dir / backbone, config)

    results = load_results(args.p3_dir, args.out_dir)
    print(f"\n{'model':30s} {'params':>8s} {'bal_acc':>15s} {'macro_f1':>15s} {'macro_auroc':>15s} {'ece':>7s}")
    for m, r in results.items():
        s = r["summary"]
        print(f"{m:30s} {r['runs'][0]['selection']['parameters']!s:>8s} "
              + " ".join(f"{s[k]['mean']:.4f}±{s[k]['sd']:.4f}".rjust(15) for k in PRIMARY_METRICS + DESCRIPTIVE_METRICS)
              + f" {s['ece']['mean']:7.4f}")
    report = compare_families(results, PRIMARY, SECONDARY,
                              decision_rule=__doc__.split("Pre-registered analysis")[1].strip())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "comparisons.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print()
    for c in report["comparisons"]:
        holm = f" holm={c['p_holm']:.4f}" if c["p_holm"] is not None else ""
        print(f"[{c['family']}] {c['a']} - {c['b']} [{c['metric']}]: {c['mean_difference']:+.4f} "
              f"CI [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}] p={c['p_value']:.4f}{holm}")
    print("\nDecisions:", json.dumps(report["decisions"], indent=2))
    for s in report["skipped"]:
        print("SKIPPED:", s)


if __name__ == "__main__":
    main()
