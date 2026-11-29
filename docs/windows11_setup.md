> **HISTORICAL — superseded by README.md.** This page describes the original setup.
> - Install from `requirements.lock`, as described in README.md.
> - Use this page only for PowerShell activation troubleshooting (§2).
> - Do not follow its merge steps, unpinned installs or feature extraction: the committed embeddings must not be regenerated.

# DINOv2 CPU pipeline — Windows 11

## Environment

Designed for Python 3.12.x, Windows 11, approximately 16 GB RAM, and CPU inference.
No CUDA or NVIDIA GPU is required.

Run commands from the project root (`Major Project`).

## 1. Back up the project

Before adding files, make a copy of the project or commit the current state to version control.
Merge this package into the existing project. Do not replace the existing clinical preprocessing files.

## 2. Activate the existing virtual environment

If you already have one:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

If no virtual environment exists:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 3. Install CPU-only PyTorch

```powershell
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Verify:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

`CUDA available: False` is expected.

## 4. Install remaining dependencies

```powershell
python -m pip install -r requirements-dinov2-cpu.txt
```

Verify imports:

```powershell
python -c "import torch, transformers, pandas, numpy, PIL; print('Imports OK'); print('Transformers:', transformers.__version__)"
```

## 5. Merge the package into the project

Copy the package's `src/`, `scripts/`, `tests/`, `docs/` and requirements file into the existing project root.
Merge directories; do not overwrite `src/preprocessing/clinical_preprocessor.py`,
`scripts/prepare_clinical_features.py`, or existing tests.

Expected additions:

```text
src/
  preprocessing/
    image_preprocessor.py
  feature_extraction/
    __init__.py
    dinov2_extractor.py
scripts/
  prepare_images.py
  extract_dinov2_features.py
tests/
  test_image_preprocessor.py
  test_dinov2_extractor.py
docs/
  windows11_setup.md
requirements-dinov2-cpu.txt
```

## 6. Run tests

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

These tests do not download DINOv2 weights. They test image resolution, image decoding,
split consistency and the expected ViT-B embedding dimension.

## 7. Validate images and existing split CSVs

The default paths are based on the dataset layout established in this project:

- `data/raw/HAM10000/images`
- `data/processed/HAM10000/train.csv`
- `data/processed/HAM10000/validation.csv`
- `data/processed/HAM10000/test.csv`

Run:

```powershell
python scripts/prepare_images.py
```

This checks image readability and verifies each image's SHA-256 against the `sha256`
column in the split CSV. It also checks image-ID uniqueness across partitions.
It writes manifests under:

`data/processed/HAM10000/image_manifests/`

If the image directory is different, pass it explicitly:

```powershell
python scripts/prepare_images.py --images-dir "D:\your\HAM10000\images"
```

Do not use `--skip-sha256` unless you have a specific reason to skip integrity verification.

## 8. Extract DINOv2 features

Start with a small CPU batch:

```powershell
python scripts/extract_dinov2_features.py --batch-size 2 --num-threads 4
```

The first run downloads the pretrained `facebook/dinov2-base` model and image processor
from Hugging Face. An internet connection is required for this first download unless
the model is already cached.

The model is frozen and runs in evaluation/inference mode. The script extracts the
CLS token from `last_hidden_state`; expected shape is `(number_of_images, 768)`.

Outputs:

```text
data/processed/HAM10000/image_features/
  dinov2_train_embeddings.npy
  dinov2_train_index.csv
  dinov2_train_progress.json
  dinov2_train_manifest.json
  dinov2_validation_embeddings.npy
  dinov2_validation_index.csv
  dinov2_validation_progress.json
  dinov2_validation_manifest.json
  dinov2_test_embeddings.npy
  dinov2_test_index.csv
  dinov2_test_progress.json
  dinov2_test_manifest.json
```

The `.npy` files contain float32 embeddings. The matching index CSV defines the row-to-image
mapping. Never detach an embedding file from its matching index CSV.

## 9. Resume after interruption

The extraction script checkpoints after every batch. If interrupted, run the same command
again with the same model ID, manifest, image ordering and output directory. It resumes
from the last completed batch.

Do not edit or reorder a manifest after extraction has begun. If you intentionally change
the manifest or model, move the affected partition's `dinov2_<partition>_*` files out of
the output directory before starting a fresh extraction.

## 10. CPU performance

With 16 GB RAM, start at batch size 2. If memory pressure occurs, use:

```powershell
python scripts/extract_dinov2_features.py --batch-size 1 --num-threads 2
```

If stable and memory use is comfortable, try batch size 4. CPU inference over 10,013
images may take many hours. Keep the laptop plugged in, use adequate ventilation, and
disable sleep during a long run through Windows power settings.

## Research and leakage safeguards

- The scripts use the existing train/validation/test CSVs; they do not create new splits.
- The split design is lesion-disjoint, not patient-disjoint. Do not describe it as patient-independent.
- The pretrained DINOv2 model is used as a frozen feature extractor. No HAM10000 labels are
  used to fit DINOv2 in this stage.
- Keep the test embeddings separate. Do not use test results for model selection, tuning,
  or training.
- The 768-dimensional CLS embedding is a feature representation, not a disease prediction.
- Do not report any accuracy until a model has been genuinely trained and evaluated.
