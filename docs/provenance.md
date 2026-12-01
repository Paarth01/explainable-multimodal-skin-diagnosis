# Provenance of existing data and artifacts

Recorded 2026-11-28, at baseline commit `524658b`. This file records where the existing artifacts came from, so later runs can be traced and compared. **It does not regenerate anything.**

## Environment

| Item | Value |
|---|---|
| OS | Windows 11 |
| CPU | 11th Gen Intel Core i5-1135G7 @ 2.40 GHz, 8 logical cores |
| RAM | 15.7 GB |
| GPU | none (CPU-only project) |
| Python | 3.12.7 |
| Key packages (at recording time) | torch 2.15.0+cpu, transformers 5.24.0, huggingface_hub 2.4.0, numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, pillow 13.0.0 |
| Full list | `requirements.lock` (`pip freeze --all`) |

**Unknown:** the package versions in use when the artifacts below were created (2026-11-24/25) were not logged. They are assumed to be the same `.venv`, but this is unverified.

## Image features (DINOv2)

| Item | Value |
|---|---|
| Model | `facebook/dinov2-base` (ViT-B/14), frozen, `eval()` mode |
| Hugging Face revision | `f9e44c814b77203eaa57a6bdbbd535f21ede1415`. Confirmed in P6: CLS tokens recomputed from pixels at this revision equal the cached embeddings exactly (maximum difference 0.0) for all 49 sampled development images. This is the only cached snapshot. It was downloaded 2026-11-24 10:12, just before extraction began, so it is almost certainly the revision used. Not recorded by the extraction script. |
| `model.safetensors` SHA-256 | `d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841` |
| `config.json` SHA-256 | `f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70` |
| `preprocessor_config.json` SHA-256 | `14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828` |
| Preprocessing | `BitImageProcessor`: RGB → resize shortest edge 256 (bicubic) → centre crop 224×224 → rescale 1/255 → normalise mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225) |
| Representation | `last_hidden_state[:, 0, :]` (CLS token), 768-d float32 |
| Extraction window | 2026-11-24, about 10:07–11:42 (file timestamps) |

**Resolution note:**
- The synopsis specifies 518×518. The project uses 224×224, as decided on 2026-11-28 because of the CPU-only constraint. The synopsis says resolution "will be verified later".
- The centre crop keeps about 57% of each 600×450 image's area.
- These embeddings must not be regenerated. New backbones get new files alongside them.

## P9 multi-view DINOv2 features (2026-11-30)

- **Extracted by** `scripts/extract_dinov2_multiview.py` at commit `bcf64f4`, with the same pinned revision and weights as above. Batch size 2, 4 threads, development images only (train + validation manifests, checked against `cv_folds.csv`).
- **Files.** `data/processed/HAM10000/image_features/p9/`, committed in `d43e980`. Every features and index file's SHA-256 is in its manifest, along with the settings, versions and code hashes.
- **Gate.** The 224-px original-view CLS reproduced the committed `dinov2_{train,validation}_embeddings.npy` exactly (largest difference 0.0 on all 8,005 rows).
- **Kept locally only.** The raw arrays of the three flip views are gitignored. Their manifests and indexes are committed, and so is the mean of the four 224-px views (original + three flips), used by F2.

## P10 test features (2026-12-01)

- **Extracted by** `scripts/extract_p10_test_features.py` at the `p10-approved` commit `574c1b2`, after the owner's final go-ahead, with the same pinned revision and weights, batch size 2 and 4 threads. Committed in `fb75935`.
- **Label-free.** The image list came from `dinov2_test_index.csv` (SHA-256 `3ab49d70…`), read with usecols row_index, image_id, sha256. Every image matched its recorded SHA-256.
- **Files.** `data/processed/HAM10000/image_features/p10_test/`: units s256c224 and s518c518, view orig, 2,008 rows each. Hashes, settings and code hashes are in each manifest; the console log is `extract_log.txt` in the same folder.
- **Gate.** The 224-px CLS reproduced the committed `dinov2_test_embeddings.npy` exactly (largest difference 0.0 on all 2,008 rows).

## CNN image features (P3b, 2026-11-28)

| Item | ResNet-50 | EfficientNet-B0 |
|---|---|---|
| Weights | `microsoft/resnet-50@34c2154c194f829b11125337b98c8f5f9965ff19` (`model.safetensors`, SHA-256 `9c6061af…13a1e`) | `google/efficientnet-b0@3d8d75d0812b65064f0151b456f869c6344bf20c` (`pytorch_model.bin`, SHA-256 `30753ee4…de6f`) |
| Representation | `pooler_output`: global average pool, 2,048-d | `pooler_output`: global average pool, 1,280-d |
| Pixels | DINOv2 processor with normalisation disabled (short edge 256, bicubic, centre crop 224). These are the same pixels as the DINOv2 features. | same |
| Normalisation | effectively ImageNet mean/std, single division | effectively ImageNet mean/std: the native processor divides by std ≈ 0.479 twice (`include_top=True`) |
| Extractor code | `285180e`. The manifests record `508bf3e`, because `environment()` reads git HEAD when each manifest is written, and `508bf3e` was committed during the extraction. `git diff 285180e 508bf3e` over the extractor files is empty, so the code that ran is identical. | `41fbcbb`, after the normalisation fix |
| Files | `resnet50_{train,validation,test}_{embeddings.npy,index.csv,manifest.json}` | `efficientnet_b0_{…}` |

**Checks:**
- Row order is identical to the DINOv2 index for every partition.
- Every embeddings file matches the SHA-256 in its manifest.
- All values are finite, with no zero or duplicate rows.
- Test features exist for the final evaluation only.

The ResNet-50 features were extracted before the EfficientNet normalisation fix. For ResNet-50 the old single-division path is identical to the native processor (verified: max difference 0.0), so they were kept. No EfficientNet feature was ever written with the buggy normalisation.

## Dataset split

| Item | Value |
|---|---|
| Script | `create_dataset_splits.py` |
| Method | Exact-duplicate removal by SHA-256 (2 groups; first `image_id` kept), then `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `lesion_id`. Outer fold 0 → test; inner fold 0 of the remainder → validation |
| Counts | train 6,400 / validation 1,605 / test 2,008 images (lesions 4,780 / 1,196 / 1,494) |
| Guarantees | Lesion-disjoint and hash-disjoint (verified 2026-11-28). **Not patient-disjoint**: HAM10000 has no patient IDs. |

**Why the split must never be regenerated:** the scikit-learn version used to create it is unknown, so re-running the script could produce a different split. The CSVs below are authoritative.

**Accidental regeneration on 2026-11-29 (recovered; nothing committed or used).**
- **What happened.** While overwrite guards were being added, `create_dataset_splits.py` and `scripts/prepare_clinical_features.py` were run once by mistake, before the guards existed. `scripts/train_image_baseline.py` was also run, but it failed before writing anything.
- **Result.** With scikit-learn 1.9.1 the split script produced a **different split**: train / validation / test 6,408 / 1,602 / 2,003 images, instead of 6,400 / 1,605 / 2,008. This confirms the warning above.
- **Recovery.**
  - The committed files were restored from git, and all of them match the SHA-256 values in this file.
  - The fold file and `artifacts/image_baseline/` were untouched.
  - No run, model or result used the regenerated files.
- **Prevention.** These scripts now refuse to overwrite committed outputs unless `--force` is passed; the guards were tested on sandbox copies.
- **Disclosure.** The printed class counts of the regenerated split were seen. They are not the project's test set.

## Cross-validation folds (added in P1, 2026-11-28)

| Item | Value |
|---|---|
| Files | `data/processed/HAM10000/cv_folds.csv` (`image_id, lesion_id, dx, fold`), `cv_folds_manifest.json` |
| Script | `scripts/make_cv_folds.py`. It refuses to overwrite: a re-run either confirms the file is identical or stops with an error. |
| Pool | train + validation = 8,005 images, 5,976 lesions. The test split is excluded (checked by image and by lesion). |
| Method | `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, groups = `lesion_id`, y = `dx`, scikit-learn 1.9.1 |
| Images per fold | 1,602 / 1,601 / 1,601 / 1,600 / 1,601. Every fold has all 7 classes (df 18 per fold, vasc 22–23). |
| `cv_folds.csv` SHA-256 | `2d3d24b06835cc6e8893e2325d62b291f7f4109175a27d4002112baa26d73cf5` |

The fold file is authoritative. A different scikit-learn version may assign folds differently, so do not regenerate it.

## Authoritative file hashes (SHA-256)

| File | SHA-256 |
|---|---|
| `data/raw/HAM10000/HAM10000_metadata.csv` | `de17ec44cb25ea9c3f6378ba18d69224c740afd62e86ec2edc6a894d6aa663d3` |
| `data/processed/HAM10000/splits.csv` | `82e49dd86166f9ce4c58d8a2e0dc078577f66360502d9531b8a4ee7185811279` |
| `data/processed/HAM10000/train.csv` | `33e7d0f7492b147c66a5ad1dc874aac1d4ef4e846bf4b845b736d62da5792d80` |
| `data/processed/HAM10000/validation.csv` | `b3c6e6dbcdcf9da5710b99c9174cbaf6013ef6fa3c49931dff23a642907dfac5` |
| `data/processed/HAM10000/test.csv` | `c52154e4c509c3a0a55b0573716364e0f9773232fc2fe36740534d1c78c9f63f` |
| `.../image_features/dinov2_train_embeddings.npy` | `6a4696edd4ae39e068058dc31da1b313fab4c186b7896225dcd19e4377cbc1fe` |
| `.../image_features/dinov2_validation_embeddings.npy` | `89ee052ab74950706bd7aa7c4df4ba43a595b3076f9bc0d7279d967693454f44` |
| `.../image_features/dinov2_test_embeddings.npy` | `f7140031c515ff43ba8fcf13aa04f023de6f28558efd24e72b80877037034f11` |
| `artifacts/preprocessing/clinical_preprocessor.json` | `25acb3ad9f15dfc13ff4605d6bba092f6a56c04734f507dbad3d3268c0788de8` |
| `.../clinical_features/clinical_features_train.csv` | `6a924b88666fd878d2b7173a1a3197dc5177e5ff767fd7fa3ae89d4348695b8a` |
| `.../clinical_features/clinical_features_validation.csv` | `2b963d9b3362df9d4ea966765c2e4a44e937b151b6c42a0c8b5201ed7cf76065` |
| `.../clinical_features/clinical_features_test.csv` | `596f813aed2dc5169e2db6caf878eb5ee9df120ebd46234c9da3e31e7bff703d` |
| `artifacts/image_baseline/mlp_best.pt` | `bb58d815a2671263ae804b2dbcb3288d95729ef1e578dfd926cb84a0efbc5259` |
| `artifacts/image_baseline/validation_metrics.json` | `08f0ee0fd0f903138ed3c2e2d9824e3cbcc9a962ff5176bbef7badae5c094f8a` |

Git also guarantees these files' contents. The hashes let the files be checked outside Git (for example, after copying from a backup).

## Raw images

- 10,015 JPEG files (600×450) in `data/raw/HAM10000/images/`. They are **not tracked by Git** (2.7 GB).
- Per-image SHA-256 values are stored in the `sha256` column of the split CSVs. They were verified against the files by `scripts/prepare_images.py` (see `image_manifests/image_validation_manifest.json`).
- **No separate backup is kept.** As of 2026-11-28, OneDrive was not syncing this folder.

**Recovery plan (decided 2026-11-28):**
1. Re-download HAM10000 (Harvard Dataverse, or the Kaggle mirror cited in the synopsis).
2. Place the images in `data/raw/HAM10000/images/`.
3. Run `python scripts/prepare_images.py`. It fails on any SHA-256 mismatch, so a successful run proves that the 10,013 modelling images are byte-identical to the originals.

The 2 excluded duplicates (`ISIC_0029861`, `ISIC_0029938`) are not hash-checked, because they are not in the splits.

## Existing results and their status

| Result | Status |
|---|---|
| `artifacts/image_baseline/` (linear probe, MLP; validation only; seed 42) | Traceable. Metrics recompute exactly from the saved prediction CSVs. Treated as the historical **v1 baseline**; not to be overwritten. The fitted scaler, the linear-probe pickle and the MLP training history were never read by any later step; they were removed on 2026-11-30 and remain in git history. The prediction CSVs, metrics and `mlp_best.pt` are kept. |
| Clinical-only 49.66%, standard multimodal 80.44%, reliability-aware 80.00% | **Withdrawn.** No checkpoint, predictions, configuration or log exist. |
| 78.38% "test accuracy" (synopsis Conclusion) | **Fabricated.** No such experiment was run. Never cite it. |
