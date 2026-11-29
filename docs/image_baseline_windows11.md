> **HISTORICAL — superseded by README.md.** This page describes the v1 image-only baseline as first built.
> - Do not run its training command. `scripts/train_image_baseline.py` would overwrite the committed v1 artifacts in `artifacts/image_baseline/`; it now refuses unless `--force` is passed.
> - To reproduce those artifacts exactly, use `python scripts/run_baselines.py --check-v1`.
> - Install from `requirements.lock`.

# Image-only DINOv2 baseline — Windows 11

## Expected existing data
- `data/processed/HAM10000/train.csv`
- `data/processed/HAM10000/validation.csv`
- `data/processed/HAM10000/image_features/dinov2_train_embeddings.npy`
- `data/processed/HAM10000/image_features/dinov2_train_index.csv`
- `data/processed/HAM10000/image_features/dinov2_validation_embeddings.npy`
- `data/processed/HAM10000/image_features/dinov2_validation_index.csv`

Do not replace existing split CSVs, clinical preprocessing outputs, or embeddings.

## Install
Activate your existing `.venv`, then:

```powershell
python -m pip install -r requirements-image-baseline.txt
```

If PyTorch is not installed, install its CPU build first:
```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy pandas scikit-learn joblib
```

## Tests
```powershell
python -m unittest discover -s tests -p "test_image_baseline.py" -v
```

## Train both models
```powershell
python scripts/train_image_baseline.py --models all --epochs 100 --batch-size 128 --patience 12
```
For a single experiment use `--models linear` or `--models mlp`.

## Output
Default output directory: `artifacts/image_baseline/`
- `embedding_scaler.joblib`
- `linear_probe.joblib`
- `mlp_best.pt`
- `mlp_history.json`
- `validation_metrics.json`
- validation prediction CSVs

The scaler is fitted on training embeddings only. Validation macro F1 selects the best MLP epoch. Test data is never loaded by this script.

## Interpretation
Report accuracy, balanced accuracy, macro precision/recall/F1, weighted F1, confusion matrix, and per-class results. Do not infer success from accuracy alone. These are validation results, not final test results. The dataset split is lesion-disjoint, not patient-disjoint. No performance number should be reported until an actual run completes.
