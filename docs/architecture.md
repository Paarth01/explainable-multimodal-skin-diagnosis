# System architecture

This document describes the system **as built and evaluated**. The results are in [results.md](results.md), and the differences from the submitted synopsis are listed in [synopsis_errata.md](synopsis_errata.md).

## 1. Research questions

| ID | Question | Where it is tested |
|---|---|---|
| H1 (synopsis Objective 3) | With the image backbone fixed, does attention-based fusion of metadata beat image-only and plain concatenation? | P3 (CV), P5 family A (test) |
| Objective 6 | Does the proposed system beat ResNet-50 and EfficientNet-B0 under identical settings, and how much of any gain is the backbone? | P3b (CV), P5 family B (test) |
| H2 (extension, not in the synopsis) | Does reliability conditioning help beyond masking augmentation when metadata is degraded? | P4 (CV), P5 family C (test) |
| Objective 5 | Can predictions be explained at image and metadata level, and are the explanations faithful? | P6 (development data) |

## 2. Data flow

```text
HAM10000 (10,015 JPEGs 600x450 + metadata CSV)
  |  exact-duplicate removal by SHA-256 (2 dropped)                  create_dataset_splits.py (repo root)
  v
10,013 images -> lesion-grouped, class-stratified split (seed 42)
  |  train 6,400 / validation 1,605 / test 2,008 images (not patient-disjoint: no patient IDs exist)
  v
image manifests + per-image SHA-256 check                            scripts/prepare_images.py
  |
  +--> DINOv2 ViT-B/14, frozen: resize 256 -> centre crop 224 -> CLS token (768-d)   scripts/extract_dinov2_features.py
  +--> ResNet-50 / EfficientNet-B0, frozen: same pixels -> pooled (2,048-d / 1,280-d)  scripts/extract_cnn_features.py
  +--> clinical encoder fitted on train only -> 26-d vector                            scripts/prepare_clinical_features.py
  v
development pool = train + validation (8,005 images, 5,976 lesions)
  |  5 lesion-grouped, class-stratified folds                        scripts/make_cv_folds.py
  v
per outer fold k: train on 3 folds, select on fold (k+1) mod 5, evaluate on fold k; seeds 0, 1, 2
  |  StandardScaler and clinical encoder refitted on the 3 training folds of each k
  v
P2 baselines; FusionNet heads (P3, P3b, P4)  ->  one-shot test of 15-member ensembles (P5)  ->  explanations (P6)  ->  second test use, prototype ensembles only (P10)
```

All splits, folds and features are committed; their key hashes are in [provenance.md](provenance.md). Every loader aligns rows by `image_id`, and `load_folds` checks the fold file against the SHA-256 in its manifest (`src/data/dataset.py`).

## 3. Inputs

### 3.1 Image features

| Backbone | Weights (pinned revision) | Representation |
|---|---|---|
| DINOv2 ViT-B/14 (proposed) | `facebook/dinov2-base@f9e44c8` (see note) | `last_hidden_state[:, 0]` (CLS), 768-d |
| ResNet-50 (baseline) | `microsoft/resnet-50@34c2154` | global-average-pooled, 2,048-d |
| EfficientNet-B0 (baseline) | `google/efficientnet-b0@3d8d75d` | global-average-pooled, 1,280-d |

- **Note on the DINOv2 revision.** It was not recorded at extraction; it is inferred from the only cached snapshot (provenance.md). P6 supports it: CLS tokens recomputed with this pinned revision matched the cached embeddings exactly for all 49 sampled images.
- All three see identical 224 × 224 pixels, normalised with the ImageNet mean and std.
- The backbones are frozen and their features cached, so a GPU is not needed.
- **224, not 518 (as the synopsis planned).** This was decided because the project is CPU only. The centre crop keeps about 57% of each 600 × 450 image.
- **P9 multi-view features** (`src/feature_extraction/dinov2_multiview.py`, development images only). From one forward pass of the same frozen DINOv2: CLS and the mean of the patch tokens (1,536 values). Three crops: 224 px as above, 224 px at 75% coverage, and 518 px at 75% coverage. Flip views (the PIL image flipped before the processor) at 224 px. Loaded as feature sets F0–F5 by `src/data/p9_features.py` (hash-checked). The main P2–P8 results use F0, the committed CLS.

### 3.2 Clinical features (26-d; [clinical_feature_contract.md](clinical_feature_contract.md))

| Columns | Encoding |
|---|---|
| `age_scaled` | Age standardised with training statistics. A missing age is imputed with the training median. An age of 0 (35 development images) is kept as recorded and treated as observed. Treating it as missing instead (P7 sensitivity analysis) left the H1 decisions unchanged. That is weak evidence, because all three were already "inconclusive". It did change predictions for the 35 images themselves. |
| `age_reliable`, `sex_reliable`, `localization_reliable` | 1 if age is observed and finite, or if sex/site is a category seen in training other than "unknown"; else 0 (missing, unknown or unseen). These flags signal input quality, not clinical confidence. In FusionNet, `age_reliable` is part of the age token; `sex_reliable` and `localization_reliable` are used only by the reliability mask. |
| sex one-hot (5) | female, male, `__UNKNOWN__`, `__MISSING__`, `__UNSEEN__` (in this column order) |
| site one-hot (17) | 14 observed sites (alphabetical), then `__UNKNOWN__`, `__MISSING__`, `__UNSEEN__` |

One-hot encoding replaces the synopsis's label encoding, which would impose a false order on the categories. The three reserved states are kept separate on purpose. In HAM10000, "unknown" is a recorded value that occurs mostly for benign lesions; it is not the same as a value that is absent.

## 4. Model family: FusionNet (`src/models/fusion.py`)

Every arm builds only the components it needs from the same set, with the same head shape (the concat head's first layer takes 4d = 512 inputs); only the fusion step differs. Defaults: d = 128, 4 heads.

```text
image token   t_I = Dropout0.3(ReLU(W_I x_img))                       x_img: scaled embedding
clinical      t_age = W_a [age_scaled, age_reliable];  t_sex = W_s sex_onehot;  t_site = W_l site_onehot
head          logits = W_2 Dropout0.2(ReLU(W_1 z)),  64 hidden units, 7 classes
```

| Mode | Fused representation z |
|---|---|
| `image` | t_I (image-only arm) |
| `clinical` | mean(t_age, t_sex, t_site) (metadata-only arm) |
| `concat` | [t_I; t_age; t_sex; t_site] |
| `gated` | t_I + σ(W_g [t_I; c]) ⊙ c, where c = mean of the clinical tokens |
| `attention` (**proposed**) | LayerNorm(t_I + MHA(query = t_I, keys/values = [t_I, t_age, t_sex, t_site])), with 4 heads and dropout 0.1 on the attention weights during training. The reported weights are averaged over the heads. |

**About the attention weights.** They are per-instance weights over the 4 tokens, but **they are not modality importance**:
- the image also reaches z through the residual connection;
- the weights ignore the magnitudes of the value vectors.

P3 showed this with contribution norms, and P6 confirmed it with exact Shapley values. The weights put 77% on the metadata tokens, while the Shapley values give the metadata about 20%.

**Reliability extension** (not in the synopsis):
- `reliability_mask=True` excludes clinical tokens whose reliability flag is 0. It uses a key-padding mask for attention, and a masked mean for gated and clinical.
  - With every flag 0, the metadata cannot influence the output.
  - The gated variant then reduces exactly to its image path.
- `mask_p = 0.25` is training-time augmentation: each clinical feature is independently replaced by its `__MISSING__` encoding with probability 0.25.
- `clinical_off=True` is a control: the same architecture with metadata always missing.

**P3 arms** (11, defined in `scripts/run_fusion.py`):
- fusion_image, fusion_clinical, concat, gated, attention;
- attention_noclin (clinical_off + reliability mask);
- {concat, gated, attention}_maskaug (mask_p 0.25);
- {attention, gated}_relmask (reliability mask + mask_p 0.25). Because these also use masking augmentation, relmask − maskaug isolates the mask (H2).

Parameter counts are 12,167–176,903 for DINOv2; see results.md.

## 5. Training (`src/training/trainer.py`, `fusion_experiments.py`)

One procedure trains every neural model:
- **Loss:** class-weighted cross-entropy, with weights n / (7 · count_c) from the training folds.
- **Optimiser:** AdamW (lr 1e-3, weight decay 1e-4 in P2–P8), batch size 128, at most 100 epochs. P9 also used lr 3e-4 and weight decay 1e-2 (recipes R1–R4, `src/training/p9.py`); the P9 prototype ensemble uses R4 (lr 3e-4, weight decay 1e-2).
- **Early stopping:** patience 12, on the inner fold's macro-F1. The best state is kept, with no refit.
- **Seeding:** seeded before the model is built, with a seeded data loader. With the same torch thread count (4), runs reproduce bit for bit.

The integrity gates in P5 and P6 rely on this. Each retrains its members and stops unless they reproduce the saved predictions bit for bit, before anything new is computed (in P5, before any test file is read). P4 retrains the same way and checks afterwards that its clean predictions reproduce P3 (maximum difference 0.0 for all 8 arms); that check is reported but does not stop the run. The trainer also reproduces the historical v1 baseline exactly (`run_baselines.py --check-v1`).

## 6. Evaluation (`src/training/cv.py`, `src/evaluation/metrics.py`)

- **Metrics:**
  - primary: balanced accuracy and macro-F1;
  - descriptive: macro AUROC, per-class recall, accuracy, ECE;
  - reported post-hoc in P8: macro precision, weighted F1, Brier score, log loss, per-class precision/recall/F1, confusion matrices, melanoma sensitivity at fixed specificity. All are new in development CV; on test, the ensemble Brier score and the confusion matrices were pre-specified P5 outputs, first reported in P8.

  Accuracy is never a headline metric, because nv is 67% of the data.
- **Cross-validation comparisons:**
  - Seeds are averaged within each fold, giving J = 5 fold-level differences.
  - These go into the corrected resampled t-test (Nadeau–Bengio; df = 4), with 95% CIs.
  - Seeds on the same partition are not independent replicates.
- **Decision rule** (pre-registered from P3 onward), with Holm correction within each family and metric:
  - *improvement* or *worse*: Holm p < 0.05 with the same sign on both primary metrics;
  - *equivalent*: both CIs lie within ±0.02 (the smallest effect of interest);
  - otherwise *inconclusive*.
- **Pooled out-of-fold CIs:** lesion-grouped percentile bootstrap.

## 7. Robustness to degraded metadata (P4; `src/evaluation/degradation.py`)

- **How degradation is applied.** The raw metadata of the evaluation fold is modified, then re-encoded with the clinical encoder fitted on that outer fold's three training folds, exactly as real input would be. Degradation is never used in training.
- **Three states:**
  - *missing*: the value is absent (NaN);
  - *unknown*: the value is the recorded "unknown" category;
  - *unseen*: a category never seen in training.

  Age has no unknown or unseen state. In those conditions a degraded age is set missing (median-imputed, flag 0).
- **19 conditions:**
  - joint degradation of age, sex and site at 25 / 50 / 75 / 100% in each state;
  - single-feature 100% conditions.
- **Common random numbers.** Every model and seed sees identical degraded inputs, and masks are nested across rates.

## 8. Pre-registered held-out test (P5; [p5_test_protocol.md](p5_test_protocol.md), `scripts/run_test.py`)

**Final models.** Each arm is a cross-validation ensemble: the average of its 15 development members. There was no refit.

**Execution, in order:**
1. The runner refuses to start unless HEAD is the tag `p5-approved` and the tree is clean.
2. Every member must pass a bit-exact integrity gate (180/180).
3. The SHA-256 of the 7 test files (test.csv, 3 embedding files, 3 index files) is verified; any mismatch stops the run.
4. Test predictions are made **without labels** and locked (hashed).
5. Only then are the labels read, for scoring.

**Comparisons** use a lesion-grouped paired bootstrap (B = 5,000), in three pre-registered families:
- A: H1;
- B: Objective 6;
- C: H2.

The single execution is recorded in `runs/p5_test/attempt_1/`.

## 8a. Second test use (P10; [p10_test_protocol.md](p10_test_protocol.md), `scripts/run_p10_test.py`)

A post-hoc, disclosed and pre-registered second use of the test split compared the two prototype ensembles once (`runs/p10_test/attempt_1`).
- **Test features** (`scripts/extract_p10_test_features.py`): label-free (the image list is read with usecols), units s256c224 and s518c518, written to `data/processed/HAM10000/image_features/p10_test/`. The 224-px CLS reproduced the committed test embeddings exactly.
- **Before any label:** G1 (the P9 ensemble reproduces its development predictions), G2 (the P5 lock is intact), G3 (the saved P5 ensemble reproduces P5's locked test predictions), G4 (feature provenance), then a prediction lock.
- **After the labels:** R1 (P5's published results reproduced exactly), then the paired lesion-level bootstrap with P5's resamples. The runner refuses once a completed attempt exists.

## 9. Explainability (P6; `src/explain/xai.py`, `scripts/run_xai.py`)

All P6 explanations are on development data and out-of-fold, for the proposed attention model. The prototype (§9.1) explains the saved 15-member ensemble for any input image; for a development image this is in-sample, because 9 of the 15 members trained on it.

| Method | Level | What it shows | Verdict (P6) |
|---|---|---|---|
| **Exact grouped Shapley values** | metadata + image | Contribution of each player (image, age, sex, site) to a class probability. All 16 coalitions are evaluated with a 50-row interventional background, so the values are exact (the quantity KernelSHAP estimates); they replace the synopsis's DeepExplainer. | The image carries about 80% of the attribution. Agreement across seeds and backgrounds is above a shuffle reference. |
| **Occlusion** (8 × 8 blocks of 28 px) | image, class-specific | Drop in the target probability when each block is set to the ImageNet mean colour (0 after normalisation) | Faithful ordering: better than random on deletion and insertion. Caveats: the method and the test use the same perturbation, and the grey substrate is not neutral. |
| **Deletion / insertion** | evaluation | Area under the target-probability curve as blocks are removed or revealed, against a random ordering | Used to test occlusion and EigenCAM |
| **Randomisation check** | evaluation | Occlusion maps from an untrained head should differ | Occlusion passes; this shows only that the maps depend on the trained head |
| **EigenCAM** | backbone, class-agnostic | First principal component of the DINOv2 patch tokens | Not shown to be faithful; sign weakly determined; no agreement with occlusion. Use only as a backbone visualisation. |

### 9.1 Saved ensemble and single-case prototype

**The saved ensemble.** `scripts/save_attention_ensemble.py` rebuilds the 15 attention members. Each must reproduce P3 bit for bit before the ensemble is saved to `artifacts/attention_ensemble/` (`src/models/ensemble.py`). The folder contains:
- the weights;
- each fold's image scaler (JSON) and clinical encoder;
- each fold's 50-row Shapley background (P6 background A);
- a SHA-256 manifest.

The ensemble is written to an `.unverified` folder and renamed only after a reload reproduces every member exactly. The ensemble probability is the mean of the 15 members, as in P5.

**The P9 ensemble.** `scripts/save_p9_ensemble.py` saves the pre-registered P9 choice for attention_maskaug, F5_R4 (518 px, CLS + patch mean, masking augmentation), to `artifacts/attention_maskaug_ensemble_p9/`.
- **Gate.** Each member must reproduce its stored factorial predictions exactly (float32).
- **Manifest.** It adds the image pipeline, the caveats and the development-CV estimate. The stored caveats predate P10; `caveats_for` (`src/explain/diagnose.py`) replaces their "no held-out test estimate" item with the P10 result and keeps the development-CV estimate that item carried (from the manifest). The artifact itself is never edited.

**The prototype.** `scripts/diagnose.py` handles one image plus age, sex and site. Its default ensemble is the P9 one; `--ensemble artifacts/attention_ensemble` selects the P5 ensemble:
- **Inputs.** The image goes through DINOv2 at the pinned revision, at the size and representation given by the ensemble's manifest (the built-in 224-px CLS pipeline for the P5 ensemble), using the full image plus 64 occluded copies. "Unknown" sex or site is recoded as missing by default.
- **Geometry.** The EigenCAM grid follows the token count (16 × 16 at 224 px, 37 × 37 at 518 px), and the occlusion blocks follow the input size (`src/explain/xai.block_edges`).
- **Explanations** (`src/explain/diagnose.py`, computed for the ensemble):
  - exact grouped Shapley values: the mean of each member's values against its own background;
  - occlusion for the predicted class;
  - EigenCAM.
- **Report.** `report.md`, `report.json` and `figure.png`, with caveats.
- **Checks.**
  - Development images are recognised by matching the 224-px CLS embedding to the cache (one extra 224-px pass for a 518-px ensemble).
  - For these, the held-out member is checked against its stored out-of-fold prediction (P3 for the P5 ensemble, the P9 factorial for the P9 ensemble), using the recorded metadata and the P6 tolerances.
- **The default recoding** was evaluated out-of-fold on the natural development records for the P5 ensemble only (results.md, P8 addendum): it removes the "unknown ⇒ nv" lean but lowers accuracy and bkl recall relative to the recorded metadata (on average also slightly below image-only). On the development records it was not evaluated for the default P9 ensemble. On test (P10, a second use of the test split; 48 affected images) it changed neither prototype ensemble's balanced accuracy or macro-F1 by more than 0.001 (results.md, P10).

## 10. Reproducibility and integrity safeguards

- **Pinned inputs.** The environment is pinned (`requirements.lock`). Model revisions and the key data-file hashes are recorded in `provenance.md`; the CNN embedding hashes are in their feature manifests.
- **Provenance in results.** Each cross-validation and P6 `results.json` (and P5's `environment.json`) records:
  - the git commit;
  - whether `src/`, `scripts/` or `tests/` had uncommitted changes;
  - the library versions;
  - the torch thread count;
  - the fold-file hash.

  The same record is in P7's `sensitivity.json`, P8's and the P8 addendum's `results.json`, and `runs/report_figures/forest_preregistered.json`. The P5 runner also refuses to start unless the whole tree is clean. `runs/p6_posthoc/results.json` has no environment record.
- **Overwrite protection.**
  - The phase runners (`run_*.py`, `p6_posthoc.py`) refuse to overwrite, so earlier results stay as they were.
  - The fold file is write-once: `scripts/make_cv_folds.py` either confirms that the file is identical or refuses to write.
  - The CNN feature extractor refuses to overwrite.
  - **Writers of the original data artifacts** have had guards since 2026-11-29, added after an accidental regeneration that was recovered from git (provenance.md):
    - `create_dataset_splits.py`, `verify_ham10000.py`, `analyze_clinical_metadata.py`, `prepare_clinical_features.py` and `train_image_baseline.py` refuse to overwrite unless `--force` is passed;
    - the DINOv2 extractor refuses completed partitions and pins the cached revision;
    - `prepare_images.py` replaces committed manifests only with byte-identical ones.

    The split must still never be regenerated: with today's scikit-learn the split script produces a different split.
  - `tests/test_guards.py` runs copies of seven guarded writers (the five `--force` scripts, the DINOv2 extractor and the CNN feature extractor) in temporary folders, each with a fake existing output, and checks that every one refuses and changes nothing. `prepare_images.py`, `make_cv_folds.py` and the phase runners are not covered by it.
- **Process.**
  - **Plans and review.** From P3 onward, each phase had a written plan committed before the full run, and its code had an adversarial review. P2 had a code review but no written plan.
  - **Disclosure.** Any smoke run seen before a plan or amendment was written is disclosed in results.md.
  - **Commit order.** In P2–P4 the raw results were committed together with the write-up. In P5–P10 the raw results were committed first, and the audited write-up followed in a separate commit.
  - **Audits.** The write-ups were audited from P3 onward.

## 11. Module map

| Module | Responsibility |
|---|---|
| `src/data/dataset.py` | `Split` container; `load_split` / `load_dev` (row alignment by `image_id`); `make_cv_folds`, `load_folds` (hash-checked) |
| `src/preprocessing/clinical_preprocessor.py` | Train-fitted 26-d clinical encoder with reliability flags |
| `src/preprocessing/image_preprocessor.py` | Image path resolution, decode check, per-image SHA-256 verification, split-file validation, image manifests |
| `src/baselines/image_baseline.py` | Class list and label encoding, `seed_everything`, label-based metrics, the v1 MLP (P2 image_mlp and `--check-v1`) |
| `src/feature_extraction/` | DINOv2 and CNN feature extraction with manifests; `dinov2_multiview.py`: P9 multi-view features (development images; used for the test partition only by the P10 driver) |
| `src/data/p9_features.py` | P9 feature sets F0–F5, hash-checked against their manifests and joined by image_id |
| `src/training/p9.py` | P9 arms, recipes, candidates and tie order, Stage C/D selection, τ operating points |
| `src/models/fusion.py` | FusionNet, the missing-value encoding used by masking, attention contribution norms |
| `src/training/trainer.py` | The shared training procedure and `predict_proba` (float64 softmax) |
| `src/training/cv.py` | Fold preparation, CV runner, environment record, fold-level comparisons |
| `src/training/fusion_experiments.py` | Recipe and head size, `fit_member` (shared member training for P3–P5), the fit/predict factory, attention diagnostics, decision rule, family comparisons. The arms are defined in `scripts/run_fusion.py`. |
| `src/evaluation/metrics.py` | Metrics, ECE, lesion-grouped bootstrap, corrected resampled t-test, Holm |
| `src/evaluation/degradation.py` | P4 degradation conditions and paired masks |
| `src/evaluation/final_test.py` | P5 label-free test loading, member inputs, bootstrap weights, paired statistics |
| `src/explain/xai.py` | EigenCAM, occlusion, deletion/insertion, exact grouped Shapley, overlays |
| `src/explain/diagnose.py` | Single-case ensemble explanation (probabilities, Shapley, occlusion, EigenCAM) and metadata preparation for the prototype |
| `src/models/ensemble.py` | Save/load a hashed CV ensemble with per-fold scalers, clinical encoders and Shapley backgrounds |
