# Explainable multimodal skin-lesion classification (HAM10000)

Final-year B.Tech major project (team MP2026CSE246). The question is a controlled one:

> With the image backbone held fixed, does **attention-based fusion** of clinical metadata (age, sex, lesion site) with frozen **DINOv2** image features improve 7-class skin-lesion diagnosis over an image-only model? And can the predictions be explained faithfully?

The repository also contains:
- frozen-feature versions of the ResNet-50 and EfficientNet-B0 baselines the synopsis asks for (same head and recipe as the proposed model; not fine-tuned);
- an extension that is not in the synopsis: robustness to missing, "unknown" and unseen metadata (reliability masking);
- an explainability study: EigenCAM, occlusion with faithfulness tests, and exact grouped Shapley values.

**Positioning.** Metadata-driven attention or gating of image features, missingness indicators and quality-aware fusion all have prior work, including a peer-reviewed MetaBlock extension for missing metadata (2025) and two 2026 arXiv papers on metadata masking and availability-aware fusion for skin lesions, one reported by its authors as accepted at MMM 2027 (see [docs/synopsis_errata.md](docs/synopsis_errata.md), "Prior work and references to add"; checked references in [docs/references.md](docs/references.md)). The contribution here is the controlled, pre-registered study and its results, not a new fusion block.

Every result in this README comes from a committed run under `runs/` and is reported in full, with CIs and caveats, in [docs/results.md](docs/results.md). The withdrawn and fabricated figures listed below are documented in [docs/provenance.md](docs/provenance.md).

## Quick start

- **Get it.** Clone with git, not as a ZIP download: one unit test and the P9 scripts need the git history. Then follow [Setup](#setup-windows-11-cpu-only).
- **Test.** `python -m unittest discover -s tests -p "test_*.py"` reads no test-split file ([Running the tests](#running-the-tests)).
- **Prototype.** `python scripts/diagnose.py --image <a development image> --age 65 --sex male --site face --out $env:TEMP\my_case` writes a report ([Single-case prototype](#single-case-prototype)). It is a research prototype, not a medical device.
- **Never run** `scripts/run_test.py`, `scripts/run_p10_test.py` or `scripts/extract_p10_test_features.py`: the test set is spent ([Rules](#rules-for-anyone-continuing-this-work)).

## Results at a glance

**Held-out test set:** 2,008 images and 1,494 lesions, lesion-grouped. Used for the pre-registered comparisons in P5, and a second and final time in P10 to compare the two prototype ensembles (a disclosed deviation; see below). Each model is a cross-validation ensemble of 15 members.

**Headline: the prototype's model on the test set (P10).** The model the prototype runs (frozen DINOv2 at 518 px + attention fusion with masking augmentation; a 15-member ensemble) scored **accuracy 0.813, balanced accuracy 0.711 [0.665, 0.760], macro-F1 0.694 [0.645, 0.734] and macro AUROC 0.962** on the 2,008 test images (accuracy has no CI and is dominated by nv, 67% of test images; the decision metrics are balanced accuracy and macro-F1).
- **How to read it.** This is a post-hoc, pre-registered second use of the test split (P10). The comparison that produced it also kept this ensemble as the prototype default, and its arm was chosen after the P5 test results were known, when it already had the highest clean test balanced accuracy of P5's 12 arms (0.704), so it is not a clean held-out estimate. The +0.018 arm term in the next bullet is probably mostly specific to this test split. In development CV the two arms differed by −0.001 balanced accuracy (results.md, P10). Their single members differed by only +0.006 on test (P5 record, member level). The interval above does not account for the arm already having the highest clean ensemble balanced accuracy of P5's 12 arms on this split when it was chosen.
- **Against the earlier model.** The P5 ensemble of the proposed model scored accuracy 0.793 and balanced accuracy 0.685 on the same images; the test could not show which ensemble is better: balanced accuracy +0.026 [−0.008, +0.060], macro-F1 +0.015 [−0.020, +0.049] ("inconclusive"; the accuracy difference, +0.019, is descriptive and was not tested). +0.018 of the balanced-accuracy difference was already seen on this test split in P5 (attention_maskaug − attention).
- **What it does not cover.** The pre-registered hypothesis tests (H1, Objective 6, H2) were decided in development CV (P3, P3b, P4) and on test in P5, below; P10 did not test them. Shown first at the project owner's request, decided on 2026-12-01 after the P10 results were known. The P10 protocol planned these numbers under their own heading (§0) and beside P5's, never in place of them (§8); putting them first is a presentation choice it did not foresee. Both are shown, and P5's verdicts are not revised.

**Pre-registered evaluation (P5, the first use of the test split by project code).**

| Model (frozen backbone + head) | Balanced accuracy [95% CI] | Macro-F1 | Macro AUROC |
|---|---|---|---|
| **DINOv2 + attention fusion (proposed)** | 0.685 [0.637, 0.736] | 0.678 | 0.959 |
| DINOv2 image-only | 0.685 [0.634, 0.736] | 0.656 | 0.958 |
| Metadata-only (age, sex, site; no image features) | 0.338 [0.288, 0.387] | 0.220 | 0.740 |
| DINOv2 + concatenation | 0.701 [0.655, 0.750] | 0.677 | 0.958 |
| DINOv2 + attention + reliability masking (extension) | 0.701 [0.654, 0.750] | 0.677 | 0.956 |
| ResNet-50 image-only | 0.614 [0.566, 0.660] | 0.604 | 0.923 |
| EfficientNet-B0 image-only | 0.636 [0.587, 0.680] | 0.613 | 0.941 |

These are selected arms; all 12 are in docs/results.md (P5). Differences between rows are not significant unless stated below. The exception is metadata-only: it was not tested against the other rows on test, but its CI does not overlap theirs. The values are ensembles, so they are not comparable with the development CV values, which score single models.

**Conclusions.** H1, H2 and the Objective 6 baseline comparison are pre-registered decisions; the metadata-only ablation (post-hoc) and the robustness and explainability findings are descriptive.

| Question | Answer |
|---|---|
| H1: attention fusion beats image-only and concatenation (DINOv2 fixed) | **Not supported.** All three comparisons were inconclusive, in CV and on test. At member level, attention − image-only is about zero on test. |
| Objective 6: proposed system vs ResNet-50 / EfficientNet-B0 | **Partly supported.** In development CV it was an improvement over both baselines. On test it was an improvement over ResNet-50, but inconclusive against EfficientNet-B0 (balanced accuracy +0.049 [−0.004, +0.105], Holm p = 0.067; macro-F1 +0.065, Holm p = 0.014). The gain comes mainly from the DINOv2 backbone, not from fusion. |
| H2: reliability conditioning helps beyond masking augmentation | **Not confirmed** (inconclusive in all three metadata states). On test, under "unknown", balanced accuracy favoured the reliability mask (+0.029, Holm p = 0.013), but macro-F1 did not (−0.009). |
| Ablation (Objective 6; the metadata-only comparison is post-hoc): image-only, metadata-only and fused, with the same backbone and recipe | **Done.** Metadata alone is weak (test balanced accuracy 0.338). Every DINOv2 image-based model tested is far above it (development CV +0.32 to +0.34, post-hoc), and fusion adds no shown gain over image-only (H1). |
| Robustness (descriptive) | In a synthetic stress test with every field set to "unknown", fusion models without reliability masking lose melanoma recall (test, concatenation: 0.62 → 0.27). Reliability masking avoids this state-specific drop by construction, but at a melanoma-recall cost: attention_relmask has 0.55 when metadata are lost, against 0.60 for image-only (the CIs overlap). Exclude "unknown" fields or recode them as missing before inference. For the proposed model, trained without masking augmentation, recoding on the naturally incomplete development records also lowered accuracy and bkl recall, to slightly below image-only on average (results.md, P8 addendum). |
| Explainability (Objective 5; development data) | See below. |

**Explainability findings** (Objective 5; development data):
- **What drives the model.** The image carries about 80% of the exact Shapley attribution (share of |φ| for the predicted-class probability), and metadata about 20%. These shares depend on the grouping (one image player against three metadata players) and on the background. The attention weights put 77% on the metadata tokens, so attention weights must not be presented as an explanation.
- **The "unknown" site code** raises the nv probability by about +0.05 to +0.07, relative to the background mix of recorded sites.
  - It is the largest positive site effect, but foot, ear, genital and trunk come close.
  - It also pushes the few unknown-site melanomas towards nv.
  - It is a learned dataset association, not proof of a spurious shortcut.
- **Occlusion** maps passed the pre-set checks, a "faithful ordering": better than random on both the deletion and the insertion curve (49 development images, the 224-px model). This is a consistency check under the same grey-block perturbation, not proof that the maps are correct. The default prototype's 518-px explanations were not re-tested.
- **EigenCAM** is class-agnostic and is not shown to be faithful to the classifier. Use it only as a backbone-level visualisation.

**Numbers that must not be used:**
- **78.38%** ("test accuracy" in the synopsis Conclusion) is **fabricated**: no such experiment was run.
- The historical **49.66% / 80.44% / 80.00%** results are **withdrawn**: no checkpoint, predictions or log exist.

See [docs/synopsis_errata.md](docs/synopsis_errata.md).

**Improvement study (P9; post-hoc; development cross-validation only).**
- **Result.** On development cross-validation, a nested per-fold selection over six DINOv2 feature sets and four training recipes changed the proposed model's balanced accuracy by +0.044 (95% CI +0.002 to +0.085; 0.631 → 0.674) and macro-F1 by +0.046 (95% CI +0.028 to +0.064; 0.602 → 0.648); the study could not confirm an improvement. The selection chose 518-px features (CLS + patch-token mean) in 4 of 5 outer folds. Plain accuracy went from 0.764 to 0.787.
- **Decision.** Both pre-registered decisions (attention and concatenation, each against its P3 version) are "inconclusive". For the proposed model, macro-F1 passed Holm correction (p = 0.004) and balanced accuracy did not (p = 0.089); the rule needs both.
- **Cause (exploratory, uncorrected).** The one-factor contrasts point mostly to the higher resolution (224 → 518 px at equal coverage: +0.035 to +0.051 balanced accuracy across arms). Fusion was still not shown to improve on image-only (H1; attention − image-only +0.010 balanced accuracy, 95% CI −0.017 to +0.037).
- **Use of these numbers.** They are not comparable with the test results above (P5 or P10): those are ensembles on the test split, and these are development CV estimates (results.md, P9).

**Second test-set evaluation (P10; a post-hoc, disclosed second use of the test split, pre-registered in docs/p10_test_protocol.md, 2026-12-01).**
- **Question.** Is the P9 prototype ensemble (518 px) better than the P5 ensemble (224 px) on the test split?
- **Result.** The test could not show which ensemble is better: balanced accuracy +0.026 [−0.008, +0.060], macro-F1 +0.015 [−0.020, +0.049] ("inconclusive"). +0.018 of the balanced-accuracy difference was already known from P5 (the attention_maskaug arm against attention). The P9 pipeline's own part (518-px features and the new recipe, same arm) was +0.007 [−0.023, +0.037] balanced accuracy (exploratory, uncorrected).
- **The P9 ensemble on test:** balanced accuracy 0.711 [0.665, 0.760], macro-F1 0.694, accuracy 0.813 (P5 ensemble: 0.685, 0.678, 0.793). These come from the P10 comparison that kept this ensemble as the default (rule D2), on a second use of the test split, so they are not a clean held-out estimate. Its arm was declared after P5's test results were known, when it already had P5's highest clean test balanced accuracy (0.704). P5 remains the project's pre-registered held-out result.
- **Prototype default.** It stays the P9 ensemble, under the pre-registered rule (revert only if "worse"). This is not evidence that the P9 ensemble is better (results.md, P10).

**More results.** Supplementary descriptive results are in docs/results.md (P8), with figures in `runs/p8_supplementary/figures/`. They include:
- accuracy for every main model in CV and on test, and macro precision in CV;
- melanoma precision/recall/F1 on test for every main model;
- per-class precision/recall/F1 for the proposed model and the three image-only baselines (DINOv2, ResNet-50, EfficientNet-B0), in CV and on test (all arms in `runs/p8_supplementary/results.json`);
- test macro-F1 and accuracy with all metadata missing;
- confusion matrices, and a forest plot of the 16 pre-registered decisions of P3, P3b, P4 and P5 (`runs/report_figures/`);
- performance by acquisition source;
- melanoma sensitivity at fixed specificity (the threshold is set on the evaluated fold, so it is a ranking summary, not an operating point);
- case studies that combine image and metadata explanations;
- the prototype's recoding of "unknown" on natural records, and melanomas imaged in two sources (P8 addendum);
- P11 (post-hoc, development data): what the CV design could detect, subgroups by age, sex, site and source, a source probe and single-member calibration (`runs/p11_dev_analyses/`);
- P12 (post-hoc, development CV): combining DINOv2 with EfficientNet-B0 (concatenated features, or averaging with the stored EfficientNet-B0 member) did not show a gain. Both pre-registered decisions were inconclusive: a gain of a few points can be neither confirmed nor excluded (`runs/p12_combined_backbones/`).

docs/results.md opens with a summary of every synopsis objective and an index of figures and tables.

## How the study was run

**Design:**
- **Development data.** 8,005 images (train + validation), split into 5 lesion-grouped, class-stratified folds. For each outer fold k, a model is trained on 3 folds, early-stopped and tuned on fold (k+1) mod 5, and evaluated on fold k (no refit). Seeds 0, 1 and 2.
- **Test set.** 2,008 images, kept apart. The pre-registered evaluation (P5) ran under a protocol committed and tagged (`p5-approved`) before any test label, test prediction or test metric was computed by project code; its 224-px test features had been extracted earlier and, up to P5, were never used for training, tuning or selection. A post-hoc, disclosed and pre-registered second use (P10, `p10-approved`) compared the two prototype ensembles once and, by rule D2, kept the default ensemble on that result (a test-based model choice; docs/p10_test_protocol.md).
  - **What "first use" rests on.** The test class counts were on record from the time the split was made. The experiments behind the withdrawn pre-baseline figures left no record of which partition they were scored on (docs/provenance.md, "Existing results and their status").
  - **How the order is attested.** Only local commit and tag metadata and the lock hashes attest the order of plan, tag and run. The repository was first pushed to GitHub on 2026-11-30, after P5, and the P10 protocol reached GitHub after the P10 run.

**Statistics:**
- **Cross-validation comparisons** use the corrected resampled t-test (Nadeau–Bengio; 5 fold-level differences, df = 4), with Holm correction.
- **Test comparisons** use a lesion-grouped paired bootstrap.
- **Decision rule.** Every decision needs both balanced accuracy and macro-F1, with a smallest effect of interest of 0.02. AUROC is descriptive only.

**Integrity safeguards:**
- **Plans and review.** From P3 onwards, every experiment had a written plan committed before its full run, and an adversarial code review. P2 had a code review but no written plan.
- **Audits.** The write-ups of P3–P10 were independently audited for numbers and claims before they were committed.
- **Commit order.** From P5 onwards, raw results were committed before the write-up. In P2–P4 they were committed in the same commit as the write-up.
- **No overwriting.** The phase runners (`run_*.py`, `p6_posthoc.py`) refuse to overwrite existing outputs.

## Repository layout

```text
src/
  data/dataset.py              load splits, features and CV folds (aligned by image_id)
  preprocessing/               clinical encoder (26-d, train-fitted), image checks
  feature_extraction/          DINOv2 and ResNet-50 / EfficientNet-B0 feature extractors
  models/fusion.py             FusionNet: image / clinical / concat / gated / attention (+ reliability extension)
  training/                    shared trainer, CV runner, comparisons, fusion experiment definitions
  evaluation/                  metrics, bootstrap and t-tests, metadata degradation, final-test helpers
  explain/xai.py               EigenCAM, occlusion, deletion/insertion, exact grouped Shapley
  explain/diagnose.py          single-case ensemble explanation for the prototype
  models/ensemble.py           save/load the hashed CV ensemble
  baselines/image_baseline.py  v1 baseline code (MLP); also the class list, label encoding and seeding used everywhere
scripts/                       phase runners (run_*.py, p6_posthoc.py), the prototype (diagnose.py), the two ensemble savers, data-preparation and extraction scripts, dry_run_test.py and dry_run_p10.py (the records of the P5 and P10 dry runs; not needed again)
tests/                         unit tests (python -m unittest)
data/processed/HAM10000/       splits, CV folds, clinical features, cached image features (tracked)
data/raw/HAM10000/             metadata CSV (tracked); images/ is NOT tracked (2.7 GB)
runs/                          every committed experiment record (results.json, predictions, comparisons); console_logs/ holds the console output of P2–P4, the P5 dry runs, the P6 smoke runs and the P9 runs
artifacts/                     v1 baseline, the fitted clinical preprocessor, and the two saved ensembles (P5: attention_ensemble; P9, the prototype default: attention_maskaug_ensemble_p9)
reports/                       two v1 summaries from the root-level scripts (class and age distributions); they also act as overwrite guards
docs/                          results, architecture, protocols, provenance, synopsis errata
```

The root-level scripts are the original data-preparation steps: `verify_ham10000.py`, `create_dataset_splits.py` and `analyze_clinical_metadata.py`. Their outputs, in `data/processed/HAM10000/` and `reports/`, are committed and authoritative. The other v1 report CSVs, which nothing used, were removed on 2026-11-30 and remain in git history.

**Scripts that write committed files are guarded** (since 2026-11-29, after an accidental regeneration recorded in docs/provenance.md). They should still not be re-run except as described under Data.
- **Refuse to overwrite unless `--force` is passed:**
  - `create_dataset_splits.py` (the split);
  - `verify_ham10000.py` and `analyze_clinical_metadata.py` (`reports/`);
  - `scripts/prepare_clinical_features.py`;
  - `scripts/train_image_baseline.py` (the historical v1 artifacts).
- **`scripts/extract_dinov2_features.py`** refuses any partition that is already complete, and pins the cached model revision.
- **`scripts/prepare_images.py`** replaces committed manifests only if the new ones are byte-identical; otherwise it refuses.

## Setup (Windows 11, CPU only)

Python 3.12. No GPU is needed: all backbones are frozen, and the heads are small.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cpu
```

`requirements.lock` is the exact recorded environment (torch 2.15.0+cpu, transformers 5.24.0, scikit-learn 1.9.1).

**Torch threads.** Bit-exact reproduction also depends on 4 torch threads. This is recorded as `torch_threads` in each CV `results.json` and in `runs/p5_test/attempt_1/environment.json`.
- `run_baselines.py`, `run_fusion.py`, `run_backbones.py` and `run_robustness.py` do not set the count; they use torch's default, which was 4 on the original 4-core CPU.
- On other hardware, set it before running (for example `$env:OMP_NUM_THREADS = "4"` in PowerShell), then check `torch_threads` in the new `results.json`.
- A different CPU may still not reproduce bit for bit.

**If PowerShell blocks activation**, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first; it applies to the current window only.

**Pretrained weights** are needed for P6, for the single-case prototype (`scripts/diagnose.py`, which loads DINOv2 with `local_files_only=True`) and for feature re-extraction.
- `run_xai.py` and `extract_cnn_features.py` load them with `local_files_only=True` at the revisions recorded in [docs/provenance.md](docs/provenance.md): `facebook/dinov2-base`, `microsoft/resnet-50` and `google/efficientnet-b0`. Download those exact revisions first, for example with `huggingface_hub.snapshot_download(repo_id, revision=...)`.
- `extract_dinov2_features.py` pins the same revision but does not set `local_files_only`, so it can download that revision.

## Data

**Source and licence.** HAM10000 is described in P. Tschandl, C. Rosendahl and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions", *Scientific Data* 5, 180161 (2018).
- Its Harvard Dataverse record (doi:10.7910/DVN/DBW86T, version 4.0) gives the terms of use as the **Creative Commons Attribution-NonCommercial 4.0 International** licence.
- The files in this repository derived from it (metadata, splits, cached features) inherit those terms.
- **This repository's licences.**
  - **Code and documentation:** everything outside `data/`, `artifacts/` and `runs/` is under the MIT licence ([LICENSE](LICENSE)).
  - **`data/`, `artifacts/` and `runs/`:** these hold material derived from HAM10000 (metadata, splits, features, trained weights, predictions and figures). They stay under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use only, with attribution to the dataset paper above.

The split CSVs, CV folds, clinical features and cached image features are committed. **Do not regenerate them.** A different library version could produce a different split, and every result depends on these exact files (hashes in [docs/provenance.md](docs/provenance.md)).

The raw images are needed only to re-extract features, to run the image explanations (P6) or to run the single-case prototype on a dataset image:
1. Download HAM10000 (Harvard Dataverse or the Kaggle mirror).
2. Put the JPEGs in `data/raw/HAM10000/images/`.
3. Run:

   ```powershell
   python scripts/prepare_images.py
   ```

   It fails on any SHA-256 mismatch, so a successful run proves the images are identical to the ones used. It builds the manifests in a temporary folder and compares them with the committed ones: identical files are left as they are, and any difference stops the run without replacing anything.
   Run it from the project root on Windows with the default arguments: the committed manifests were written on Windows (CRLF line endings, and Windows-style relative paths in `image_validation_manifest.json`), so a run with other paths or on another operating system reports a difference even for identical images.
   It also reads test.csv and hashes the 2,008 test images. No allowed workflow needs the test images any more, so skip this step unless you must prove the downloaded images are identical.

## Running the tests

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

This reads no test-split file.
- **Expected output:** `Ran 119 tests ... OK (skipped=5)` on a fresh clone. The two real-image tests in `test_cnn_extractor.py` run only when the raw images and the cached weights are present; then the line reads `skipped=3`.
- **The 3 tests of `TestRealData` (`tests/test_dataset.py`) are opt-in.** Two of them load the spent test split (test.csv with its labels, the test features and the test clinical features). The third reads only development files and is gated with them; `TestFoldPreparation` in `tests/test_training.py` covers the same fold checks by default. They run only with `$env:ALLOW_TEST_SPLIT_READ = "1"`. Leave them off.

## Reproducing the experiments

Each phase runner **refuses to overwrite** an existing result. Most write to `runs/<phase>/`; the ensemble scripts write to `artifacts/attention_ensemble/` and `artifacts/attention_maskaug_ensemble_p9/`, and the P9 extractor to `data/processed/HAM10000/image_features/p9/`.
- To re-run a phase that has an `--out-dir` option, pass a new folder.
- `run_xai.py`, `run_age0_sensitivity.py`, `run_p8_supplementary.py` and `save_attention_ensemble.py` take no options. Call their `main(out=Path(...))` from Python with a new folder, or move the existing output aside.
  - `save_attention_ensemble.py` also refuses if an `artifacts/attention_ensemble.unverified` folder exists.
- `p6_posthoc.py` reads `runs/p6_xai` and writes `runs/p6_posthoc` (both hard-coded), so move `runs/p6_posthoc` aside to re-run it. `run_p8_addendum.py` (`runs/p8_addendum`), `make_report_figures.py` (`runs/report_figures`), `run_p9.py` (`runs/p9_improvement`) and `save_p9_ensemble.py` (`artifacts/attention_maskaug_ensemble_p9`) work the same way.
- `extract_dinov2_multiview.py` skips finished units, so to re-extract, move `data/processed/HAM10000/image_features/p9/` aside (the raw images are required). The three flip-view arrays are gitignored, so a fresh clone does not have them; their mean, used by F2, is committed, so `run_p9.py` does not need them.
- The data-writing scripts in the project root (`create_dataset_splits.py`, `verify_ham10000.py`, `analyze_clinical_metadata.py`) do their work at import time, so run them only as scripts, never import them. They refuse to overwrite their committed outputs, as `tests/test_guards.py` checks.

| Phase | Command | What it does |
|---|---|---|
| P1 | `python scripts/make_cv_folds.py` | Confirms the committed CV folds (never rewrites them). It reads test.csv to check that no fold holds a test image or lesion; the folds are committed and hash-checked on load, so it need not be run |
| P2 | `python scripts/run_baselines.py` (`--check-v1` reproduces the historical v1 baseline) | Majority, metadata-only and image-only baselines |
| P3 | `python scripts/run_fusion.py` | 11 FusionNet arms on DINOv2 (image, clinical, concat, gated, attention, controls, extension arms) |
| P3b | `python scripts/run_backbones.py` | ResNet-50 and EfficientNet-B0 under the identical protocol, using the committed CNN features (`scripts/extract_cnn_features.py` produced them; it refuses to run while they exist) |
| P4 | `python scripts/run_robustness.py` | Metadata degradation (missing / unknown / unseen; 19 conditions) |
| P5 | **Do not run.** `scripts/run_test.py` was executed once (`runs/p5_test/attempt_1`). The code cannot stop a run from a checkout of the `p5-approved` tag; there it would create a new `attempt_1` and read the spent test set. | The pre-registered held-out test. P10 later used the test set a second and final time. |
| P6 | `python scripts/run_xai.py`, then `python scripts/p6_posthoc.py` | Explainability (about 55 min on a 4-core laptop CPU; needs the raw images) |
| P7 | `python scripts/run_age0_sensitivity.py` | Sensitivity of the H1 decisions to treating age 0 as missing (about 20 min; development data only) |
| P8 | `python scripts/run_p8_supplementary.py` | Post-hoc descriptive analyses: unreported metrics, per-source results, melanoma sensitivity at fixed specificity, case studies, figures, data-card statistics (seconds; trains nothing) |
| P8 addendum | `python scripts/run_p8_addendum.py` | The prototype's recoding on the naturally incomplete development records (out-of-fold, using the saved P5 ensemble), and melanoma lesions imaged in two sources (seconds) |
| Figures | `python scripts/make_report_figures.py` | Forest plot of the 16 pre-registered decisions of P3, P3b, P4 and P5, from the committed records |
| P9 features | `python scripts/extract_dinov2_multiview.py --unit …` (see the script's docstring for the order) | Multi-view DINOv2 features of the development images only, with a gate that reproduces the committed CLS exactly (about 11 h on this laptop, 6 h of it for the 518-px unit) |
| P9 | `python scripts/run_p9.py --stage a0`, then `--stage factorial`, then `--stage analyse` | Improvement study: exact rebuild of P3 (A0), the 96-experiment factorial and the nested selection (about 7 h) |
| P9 ensemble | `python scripts/save_p9_ensemble.py` | Rebuilds the 15 prototype members (each must reproduce its stored predictions exactly) and saves `artifacts/attention_maskaug_ensemble_p9/` (about 5 min) |
| P10 | **Do not run.** `scripts/extract_p10_test_features.py` and `scripts/run_p10_test.py` were executed once (`runs/p10_test/attempt_1`); the runner refuses once a completed attempt exists, and the extractor refuses unless HEAD is the `p10-approved` commit. | The second and final test use: the P9 against the P5 prototype ensemble. `scripts/dry_run_p10.py` is the record of the P10 dry runs (validation stand-ins only); not needed again |
| Ensemble | `python scripts/save_attention_ensemble.py` | Rebuilds the 15 attention members, checks them bit for bit against P3, and saves `artifacts/attention_ensemble/` (about 7 min) |

DINOv2 feature extraction (`scripts/extract_dinov2_features.py`) took about 1.5 h on CPU. The cached features must be kept, not regenerated.

## Single-case prototype

`scripts/diagnose.py` runs a saved 15-member DINOv2 attention-fusion ensemble on **one** dermoscopic image with age, sex and site: by default the P9 prototype-arm ensemble (with masking augmentation), or, with `--ensemble artifacts/attention_ensemble`, the P5 ensemble of the proposed model. It writes a report (`report.md`, `report.json`, `figure.png`) to a new folder:

```powershell
python scripts/diagnose.py --image data\raw\HAM10000\images\ISIC_0026963.jpg --age 65 --sex male --site face --out $env:TEMP\my_case
```

**What it does:**
- **Pipeline.** The image goes through the frozen DINOv2 at the pinned revision (from the local cache), then through a saved 15-member ensemble. The P9 ensemble's manifest gives its image pipeline and caveats (its stored test caveat is replaced by the P10 result); for the P5 ensemble (saved before P9), diagnose.py uses the built-in 224-px CLS pipeline and its P5 caveats.
  - **Default: the P9 ensemble** (`artifacts/attention_maskaug_ensemble_p9/`): 518 px, CLS + patch mean, attention fusion with masking augmentation. Its arm has only a nested development-CV estimate of the P9 selection procedure (balanced accuracy 0.660, macro-F1 0.639, single models, metadata as recorded); there is no development estimate for this fixed configuration or for the 15-member ensemble. On test (P10, a post-hoc second use of the test split) it scored balanced accuracy 0.711 [0.665, 0.760] and macro-F1 0.694, from the P10 comparison that kept it as the default, on a test split used for the second time; not a clean held-out estimate. Against the P5 ensemble the difference was inconclusive (+0.018 of the +0.026 balanced-accuracy difference was already seen on this test split in P5). A report takes about 2.8 min.
  - **The P5 ensemble** (`--ensemble artifacts/attention_ensemble`): 224 px, CLS, attention fusion; the held-out tested model (P5). A report takes about 50 s.
- **Report contents:**
  - the 7 class probabilities and their spread across members;
  - exact grouped Shapley values (image, age, sex, site) for the predicted class;
  - an occlusion map, plus EigenCAM labelled class-agnostic. For the P9 ensemble, the 518-px occlusion (8 × 8 blocks of 64–65 px) and EigenCAM (37 × 37 patches) were not re-tested for faithfulness; the P6 results apply to the 224-px P3 model only;
  - notes and caveats.
- **"Unknown" values.** Sex or site recorded as "unknown" is recoded as missing by default, because of the P4–P6 finding; `--keep-unknown` disables this.
  - The P9 ensemble was trained with masking augmentation, so a missing sex or site is an input it has seen. The P5 ensemble was not, and never saw one (clinical_feature_contract.md).
  - On the natural development records the recoding was evaluated only for the P5 ensemble (below). On test (P10, a post-hoc second use of the test split, not a clean held-out estimate; see "How to read it" under Results at a glance; 48 affected images) it changed neither ensemble's balanced accuracy or macro-F1 by more than 0.001.
  - P5 did not evaluate the recoding on test. With all metadata missing, the test ensemble kept the same balanced accuracy (0.685), but its macro-F1 fell from 0.678 to 0.648 and its accuracy from 0.793 to 0.764 (results.md, P8 §C).
  - On the 196 development records with sex or site recorded "unknown" (out-of-fold, P8 addendum), the recoding removed the "unknown ⇒ nv" lean, but it also lowered accuracy and bkl recall relative to the recorded metadata (in every seed), to slightly below the image-only model on average (accuracy by about 4 of 196 images, bkl by about 1 of 18), and it raised melanoma calls on non-melanomas. Neither setting is clearly better; `--keep-unknown` remains available.
- **Development images.** If the image is a development image (recognised from its embedding), the report says so: 9 of the 15 members trained on it. It also checks that the held-out seed-0 member reproduces its stored out-of-fold prediction (the P3 predictions for the P5 ensemble; the P9 factorial predictions for the P9 ensemble).
- **Demos.** `runs/prototype_demo/` (P5 ensemble) and `runs/prototype_demo_p9/` (P9 ensemble) hold the same three development-image reports, including one melanoma recorded with site "unknown", with and without recoding.
  - They were generated before P10, so their test caveats (no held-out estimate for the P9 ensemble; recoding not evaluated on test) are superseded: a report generated now shows the P10 result. The demo folders are records and are not edited.
  - Most members trained on these images, so the demo predictions are in-sample and optimistic.
  - For example, for ISIC_0026963 (a melanoma) the P5 ensemble predicts mel (0.571), while its out-of-fold seed-0 member predicts akiec (0.51; results.md P8 §G). The default P9 ensemble predicts bkl (0.495; mel 0.478), which is what the example command above shows, and its out-of-fold seed-0 member predicts bkl (0.998; results.md P9, Stage D).

**It is a research prototype, not a medical device.** Do not use it for clinical decisions, and do not run it on held-out test images.

## Documentation

| Document | Contents |
|---|---|
| [docs/results.md](docs/results.md) | Plans and amendments (P3, P3b, P4, P6, P7, P8, P9), results and write-ups (P2–P10; audited from P3), phase by phase |
| [docs/architecture.md](docs/architecture.md) | System design: data flow, encoders, fusion models, training, evaluation, explainability |
| [docs/synopsis_errata.md](docs/synopsis_errata.md) | Claim-by-claim corrections to the submitted synopsis, with evidence |
| [docs/p5_test_protocol.md](docs/p5_test_protocol.md) | The pre-registered P5 test protocol, as approved before the test set was opened |
| [docs/p10_test_protocol.md](docs/p10_test_protocol.md) | The second, final test use (P10): protocol, review and dry-run records |
| [docs/provenance.md](docs/provenance.md) | Hashes, model revisions, split and fold provenance, withdrawn results |
| [docs/clinical_feature_contract.md](docs/clinical_feature_contract.md) | The 26 clinical columns in order, how each result's encoder was fitted, never-active and redundant columns |
| [docs/data_card.md](docs/data_card.md) | Dataset facts: splits, classes, acquisition sources and diagnosis types, metadata quality by source, near-duplicate check, licence |

## Rules for anyone continuing this work

- **The test set is spent.** It was used in P5 and, by the owner's decision, a second and final time in P10, a disclosed deviation from this rule (docs/p10_test_protocol.md). Never use it again, for model selection, tuning or new comparisons. Only the ensemble choice follows from P10 (rule D2); any later change informed by P10's results is test-informed, must be labelled so, and cannot be evaluated on this test split. Every new experiment uses the development folds.
- **Keep the committed inputs.** Never regenerate the split, the folds or the cached embeddings. Add new files alongside them instead.
- **Write the plan before the full run.** Disclose any preview of results.
- **Commit raw results before writing them up.**
- **Never cite 78.38%, 49.66%, 80.44% or 80.00%.**

## Limitations

- **Low statistical power.** Comparisons rest on 5 lesion-grouped folds (df = 4 in the corrected resampled t-test), with Holm correction. With the observed fold-to-fold variation, a true difference had to be about 2.7–5.5 points (H1, P3) or 5.5–10.5 points (H2, P4) to be detected with 80% power at α = 0.05, and more at Holm's first step. "Equivalent" could not have been reached in any pre-registered CV comparison (results.md P11, B0). So "inconclusive" was the expected outcome for smaller effects. Seeds on the same folds are not independent replicates.
- **Source confounding.** The images come from four acquisition sources with very different class mixes. The recorded "unknown" values come mostly from one source (vidir_modern), and within it unknown-site records are far more often nv (84%) than records with a site (52%). The source is never a model input, but it is linearly decodable from the frozen image features: a lesion-grouped probe recovers it with balanced accuracy 0.95 (224-px CLS) and 0.99 (518-px features), also within nevi alone (results.md P11, B2; development data). Decodable does not mean the models use it. Every DINOv2 model in P3–P8, image-only included, misses almost all melanomas from the nv-dominated vidir_molemax source (recall about 0.11–0.14, 19 images; results.md P8); the P9 procedures still miss most of them (0.12–0.23, development CV). The cause is not shown.
- **No capacity matching.** Fusion arms have more parameters than the image-only arm, and concatenation's extra parameters sit on the metadata path. attention_noclin is the same-capacity control for attention.
- **One untuned recipe in P2–P8.** All P2–P8 heads use the same recipe, which was not tuned per arm. P9 selected among four recipes (learning rate × weight decay) in development CV only; the default P9 prototype ensemble uses learning rate 3e-4 and weight decay 1e-2. Bit-exact determinism was established empirically, by reproducing saved predictions, not by enforcing deterministic algorithms.
- **Single dataset.** One dataset (HAM10000) and one held-out split from the same distribution: no external validation.
- **Lesion-grouped splits, not patient-grouped.** HAM10000 has no patient IDs.
- **Frozen backbones at 224×224 in P2–P8** (the synopsis planned 518×518). There is no fine-tuning, because the project is CPU only. P9 tested 518-px DINOv2 features in development CV only (+0.035 to +0.051 balanced accuracy at equal coverage; exploratory, uncorrected). On test (P10, a post-hoc second use of the test split, not a clean held-out estimate; see "How to read it" under Results at a glance), the P9 pipeline's own part (518-px CLS + patch mean with recipe R4, together; not a resolution-only contrast) was +0.007 [−0.023, +0.037] balanced accuracy and +0.016 [−0.018, +0.048] macro-F1 (exploratory, uncorrected).
- **Synthetic degradation.** The metadata degradation is synthetic and missing completely at random (MCAR); the "unknown"-state test is a worst-case stress test.
- **Development-to-test shift.** Individual members of every image-based model scored higher balanced accuracy on test than in development CV, by +1.9 to +4.7 points, most for the CNN baselines. The cause is not established. Training-set size is not the cause, because the test members are the CV members. In development, the best fold lies 2.5–5.4 points above the arm's mean, and folds move together across arms (results.md P11, B0). For 8 of the 11 image-based arms the shift is smaller than that arm's best fold. For 3 it is larger: EfficientNet-B0, ResNet-50 and attention_maskaug. A common favourable draw of the test split is one possible explanation, not established. The shift narrows the member-level gaps to the baselines (attention − EfficientNet-B0: +0.090 in CV, +0.068 on test; results.md P5, item 6).
- **Many uncorrected exploratory tests.** Only the pre-registered decisions are Holm-corrected. The secondary and post-hoc tests are not (42 in the P3b secondary family alone, plus the secondary and descriptive comparisons in P2, P3, P4, P5, P6, P7 and P8), so a single p < 0.05 among them is hypothesis-generating only.
- **Calibration.** Class-weighted training leaves the single models poorly calibrated (development ECE 0.10–0.18 for the image-based arms). On every backbone the attention arm has the highest ECE of the three arms compared (0.143 / 0.176 / 0.156, against 0.104 / 0.132 / 0.138 for concatenation; results.md P3b). The P5 ensemble (`--ensemble artifacts/attention_ensemble`) averages the 15 attention members; on test, with metadata as recorded, its ECE is 0.048 (results.md P5, "ensemble calibration"), which is not comparable with the development values because averaging lowers confidence. On test the default P9 ensemble's ECE is 0.042 (P10, a post-hoc second use of the test split, from the comparison that kept it as the default; not a clean held-out estimate; see "How to read it" under Results at a glance), likewise not comparable with the development values. Neither ensemble's probabilities were recalibrated or validated as clinical risks, and they should not be read as such. Development reliability diagrams of single members and 3-seed averages are in results.md P11, B3.
- **Explanations not clinically validated.** No dermatologist assessed them.
- **Reference standard.** Not every label is histopathology-confirmed. In the development pool, 3,005 images (all nv) are labelled by follow-up, 59 (all bkl) by confocal microscopy and 717 by expert consensus (data_card.md).
- **Skin type.** HAM10000 records no skin type, so performance across skin types is unknown.
- **Subgroups** (post-hoc, development data, single members; results.md P11, B1).
  - **Young patients.** The two attention-fusion arms analysed trade melanoma sensitivity in young patients for fewer false alarms. Under 30 (21 melanoma images, 10 lesions), melanoma recall is 0.22 for attention against 0.60 for image-only at 224 px: a difference of −0.38 [−0.67, −0.10]. At 518 px it is 0.21 for the prototype's configuration against 0.44 for image-only (both F5_R4: a fixed configuration selected on these folds, optimistic and not a performance estimate; single members, not the 15-member ensemble). There are few lesions, so the intervals are wide, and the under-30 band was chosen knowing the audit's preview. In return, the false-melanoma rate under 30 falls from 0.127 to 0.032 (224 px). From about 50 years on, these fusion arms raise more false alarms.
  - **Sex and site.** Balanced accuracy is lower for males than for females in every arm, image-only included. Among sites with at least 20 melanoma images, melanoma recall is lowest on the face in every arm (0.39–0.44, 90 images); smaller sites are not interpreted.
  - **Not on test.** None of this was examined on test.
- **Age 0 kept as recorded.** An age of 0 (35 development images) is treated as observed. A sensitivity check that treats it as missing instead (P7, development data):
  - left all three H1 decisions unchanged, which is weak evidence because all three were already "inconclusive";
  - changed the arm-level metrics only within an approximate retraining-noise band;
  - did change predictions for the 35 images themselves, in different directions for different models.
