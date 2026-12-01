# P5 — Final test-set evaluation protocol

> **EXECUTED ONCE on 2026-11-29**: `runs/p5_test/attempt_1`; the write-up is in docs/results.md (P5). The test set is now spent.
> - Never run `scripts/run_test.py` again, including from a checkout of the `p5-approved` tag. It would create `attempt_2` and read the test files a second time.
> - P10 later used the test split a second and final time (docs/p10_test_protocol.md).
> - The text below is the frozen protocol as approved before execution.

**Status: FINAL — approved for execution at the commit tagged `p5-approved` (2026-11-29).** The single test run starts only after the project owner's explicit go-ahead. Before that tag, no test label, test prediction or test metric was computed by any project code.

The test split is evaluated **once**. Every choice that could affect the result is fixed here before execution.

## 0. Order of steps (nothing touches test data before step 6)

1. **Design decisions** Q1 and Q2 (§13) are made by the project owner.
2. **The P5 runner and its unit tests are written.** The runner takes **no command-line options**: arms, seeds, conditions, seeds for masks and bootstrap, and output paths are constants in code.
3. **Dry run.** The full pipeline runs end to end with the **validation partition substituted for the test set** in a temporary data directory: member rebuild, integrity gate, label-free prediction, prediction lock, scoring, bootstrap, Holm, decisions. The dry-run numbers are meaningless (validation images are inside the members' training data) and are **discarded**. Only the fact that the pipeline ran correctly is recorded.
4. **Adversarial review** of the runner, like the reviews in P2–P4.
5. **Approval.**
   - This protocol is finalised with the decisions recorded and §1's hash values filled in, then committed.
   - The commit is tagged `p5-approved`.
   - The project owner gives explicit final approval.
   - The owner may share the tag's commit hash with the supervisor before execution.
6. **Single execution** (§9).
7. **Results committed immediately**, then the write-up is audited for numbers and claims, as in P3–P4.

## 1. Test set

**Facts already on record since P0:**
- 2,008 images and 1,494 lesions, lesion-disjoint from the development pool. Not patient-disjoint: HAM10000 has no patient IDs.
- Classes: akiec 71, bcc 115, bkl 213, df 25, mel 210, nv 1,343, vasc 31. df and vasc are too small for per-class interpretation.

**Hashes, verified before any test file is read; execution stops on any mismatch:**
- `test.csv`: SHA-256 `c52154e4c509c3a0a55b0573716364e0f9773232fc2fe36740534d1c78c9f63f` (from `docs/provenance.md`).
- `dinov2_test_embeddings.npy`: SHA-256 `f7140031c515ff43ba8fcf13aa04f023de6f28558efd24e72b80877037034f11` (from `docs/provenance.md`).
- `resnet50_test_embeddings.npy` and `efficientnet_b0_test_embeddings.npy`: must match `embeddings_sha256` in their own manifests.
- The three `*_test_index.csv` files (`dinov2`, `resnet50`, `efficientnet_b0`): SHA-256 `3ab49d70308c3c3d231bab381c730e9cc6ef66dbc95a8920c37f4b3001647cff`. All three are byte-identical: every extractor wrote the same columns in the same row order. They are tracked by git and were hashed at step 5 (2026-11-29) by reading bytes only.

## 2. What is frozen

- **Code:** the commit tagged `p5-approved`. The runner refuses to run unless:
  - HEAD equals that tag;
  - `git status --porcelain --untracked-files=all` is empty for the **whole** working tree, which covers the development predictions the integrity gate compares against. The only exclusion is `runs/p5_test/`, which holds the kept attempt folders: otherwise the first attempt's own log would block every later attempt and make the crash rule (§9) impossible to follow.
- **Folds, features, architectures, recipe, seeds:** exactly as in P2–P4.
- **No new hyperparameter** is introduced or tuned.

## 3. Final models: cross-validation ensembles (option A, recommended for Q1)

**Members.**
- For each evaluated arm, the 15 cross-validation models (5 outer folds × seeds 0, 1, 2) are rebuilt deterministically with the exact P3/P3b/P4 training code. Each trains on its 3 training folds and is early-stopped on its inner fold.
- **These members are the validated models:** each was evaluated out of fold in P3–P4.
- **Their average was not evaluated in development.** Ensembling is a new, fixed, untuned step. Its gain is expected to differ by arm: in development a 3-seed average raised balanced accuracy by about 0.009 to 0.015.

**Per-member preprocessing.** Each member transforms the test inputs with its own fold-fitted preprocessing:
- the image `StandardScaler` is refitted deterministically on that member's raw training-fold embeddings (`cv.py` is not changed);
- the `ClinicalPreprocessor` is the one `prepare_fold` produces, applied to raw test metadata.

`clinical_features_test.csv` is **never read**, and `load_split("test")` is **never called**.

**Integrity gate (before any test file is read).** Every member must pass two checks:
- (i) Its outer-fold development predictions, recomputed through the **same transform-and-predict function used for test** (raw embeddings and raw metadata → the member's scaler and preprocessor → predict), must equal the saved development predictions **bit for bit**.
- (ii) For every arm degraded on test (§6), its outer-fold metrics at joint100 for missing, unknown and unseen, computed with the **test degradation function**, must equal the values saved in `runs/p4_robustness` exactly.

Any failure stops the run before test data is touched.

**Ensemble prediction.** The mean of the 15 members' class probabilities; the predicted class is the argmax.

**Test versus development.** Only member-level test values are compared with development: per arm, the mean ± SD of the 15 members' scores. Ensemble values are reported as the test result but are not compared with development, because ensembling inflates them.

## 4. Arms evaluated on test (closed list)

| Role | Arms (DINOv2 unless stated) |
|---|---|
| Family A (H1) | fusion_image, concat, attention |
| Family B (Objective 6) | attention, resnet50/fusion_image, efficientnet_b0/fusion_image |
| Family C (H2 extension) | attention_relmask, attention_maskaug |
| Secondary and descriptive only | gated, concat_maskaug, gated_maskaug, gated_relmask, fusion_clinical (metadata-only arm of the synopsis ablation) |

**Not evaluated on test:**
- The P2 logistic-regression baselines. Their refits are not bit-reproducible (probability differences of about 1e-8, with identical argmax), so they cannot pass the gate.
- The P2 majority baseline.
- The ResNet-50 / EfficientNet-B0 concat and attention arms. The within-CNN fusion contrasts therefore remain development-only.

## 5. Label-free prediction and prediction lock

1. Test inputs are read **without the `dx` column**:
   - `test.csv` through `usecols = image_id, lesion_id, age, sex, localization`;
   - the index files through `usecols = row_index, image_id`.
2. The following test probabilities are written at full precision before any label is read, with a SHA-256 for every array and file:
   - every member's and every ensemble's predictions on clean data and at joint100;
   - the ensemble's predictions for each joint50 draw.

   The SHA-256 of the lock manifest is written to the log.

   *(Amended after the runner review: per-member joint50 probabilities are not locked. They would add about 200 MB, and joint50 is secondary only, so at joint50 only the ensemble is evaluated and there is no member-level test-versus-development comparison.)*
3. Only then does a **separate scoring step** read `dx`. Scoring is a deterministic function of the saved probabilities and the labels.

## 6. Test-metadata degradation

- **Arms:** the 8 metadata-using DINOv2 arms (concat, gated, attention, concat_maskaug, gated_maskaug, attention_maskaug, attention_relmask, gated_relmask).
- **Conditions:** clean, joint50_{missing, unknown, unseen} and joint100_{missing, unknown, unseen}. Single-feature and 25%/75% conditions are not evaluated on test.
- **Encoding:** as in P4, raw test metadata is degraded and re-encoded with each member's own preprocessor.
- **Masks:**
  - At 100% the masks are deterministic and no seed is used.
  - At 50%, draws d = 0…4 use u_d = `numpy.random.default_rng([P5_SEED, d]).random((2008, 3))`, with **P5_SEED = 20261129**, identical for every member and arm. Each draw is scored; metrics are averaged over draws, and the per-draw SD is reported.
- **The P4 caveats carry over:**
  - "unknown" also tests the learned "unknown ⇒ nv/bkl" shortcut;
  - "unseen" feeds an untrained input to non-relmask arms;
  - at 100% the comparison tests fallback, not conditioning.

## 7. Statistics

**Resampling.**
- One set of B = 5,000 lesion-level bootstrap resamples (seed **P5_BOOT_SEED = 20261130**) is shared by every arm, metric and comparison.
- For 50% conditions, every draw is scored on each resample and averaged across draws within that resample.

**Per-arm results:**
- Balanced accuracy and macro-F1 (primary), each with a percentile 95% CI.
- Macro AUROC (descriptive).
- Ensemble ECE and Brier, labelled *ensemble calibration*. Averaging lowers confidence, so these are not comparable with development ECE.
- Per-class recall with lesion-grouped bootstrap CIs. Not interpreted for df or vasc.
- Confusion matrix.
- Member-level mean ± SD for every metric, on clean data and at joint100. Joint50 has ensemble results only, plus the per-draw SD.

**Paired comparisons.**
- Δ*_b is the uncentred paired difference of arm a minus arm b on resample b.
- The 95% CI is the 2.5th to 97.5th percentile of Δ*_b.
- The two-sided p is min(1, 2 · min((1 + #{Δ*_b ≤ 0}) / (B + 1), (1 + #{Δ*_b ≥ 0}) / (B + 1))).

**Families and decision rule** (as in development). Holm is applied across each family's comparisons within each primary metric:
- *improvement*: Holm p < 0.05 and Δ > 0 on **both** balanced accuracy and macro-F1;
- *worse*: the same with Δ < 0;
- *equivalent*: both CIs within ±0.02 (the smallest effect size of interest, SESOI);
- *inconclusive*: otherwise.

The families and their comparisons:
- **A:** attention − fusion_image; attention − concat; concat − fusion_image.
- **B:** attention − resnet50/fusion_image; attention − efficientnet_b0/fusion_image.
- **C:** attention_relmask − attention_maskaug at joint100, for each of missing, unknown and unseen.

Family-wise error is controlled **within** each family. There is no correction across families, and no claim pools families.

**Expected precision (stated in advance).** Paired CI half-widths of roughly ±0.03 are expected for families A and C. "Equivalent" is therefore unlikely to be reachable, and "inconclusive" is the likely outcome for family A.

**Inference scope.**
- The bootstrap quantifies test-sample uncertainty for these fixed, fitted ensembles only. A test verdict is a statement about these ensembles, not about the training procedure.
- Training variability per primary contrast is shown descriptively by the 5 fold-level paired test differences: the member of arm a minus the member of arm b from the same outer fold, averaged over seeds. They are reported with the number of the 5 that share the sign of the ensemble difference, on both primary metrics.
- The member-level SD describes single members, not the ensemble.

## 8. Secondary and descriptive results (closed list; exploratory, uncorrected, cannot change any verdict)

1. **Backbone terms:**
   - dinov2/fusion_image − resnet50/fusion_image;
   - dinov2/fusion_image − efficientnet_b0/fusion_image;
   - resnet50/fusion_image − efficientnet_b0/fusion_image.
2. **Gated pair:** gated_relmask − gated_maskaug at joint100, for each state.
3. **Partial degradation:** attention_relmask − attention_maskaug at joint50, for each state.
4. **Graceful degradation:** each of the 8 degraded arms at joint100 minus fusion_image (clean), with the descriptive non-inferiority label (balanced accuracy and macro-F1 only; CI lower bound > −0.02).
5. **Descriptive:** per-class recall at joint100 for each state and arm; fusion_clinical's clean metrics.

Any other analysis is *post hoc* and labelled as such.

## 9. Execution and crash rule

- **Attempt folders.** Before reading any test file, the runner creates `runs/p5_test/attempt_<n>/` with a non-overwriting directory creation. Its **full console output** (stdout and stderr, including warnings, tracebacks and exit reasons) is teed into `log.txt` there. Attempt folders are never deleted.
- **Unfilled hashes are refused first.** If any expected hash in the runner is still a placeholder, the runner stops before it creates an attempt folder.
- **After a crash.** A new attempt may be started only at the same `p5-approved` commit.
  - If the crashed attempt had already written test probabilities or metrics, they are kept, and the new attempt must reproduce them exactly. The pipeline is deterministic.
  - **The code enforces this.** Every array in every earlier attempt's lock files is compared with this attempt's arrays, including partial locks without a manifest; a file cut off by the crash is reported as unreadable and ignored. Any earlier `results.json` must also be reproduced exactly. Each comparison's outcome is logged, and any mismatch stops the run.
  - If a crash requires a code change, that is a **protocol deviation**. The fix is committed separately, and its diff is reported with the results.
- **Committing.** The results, all attempt folders and the log are committed immediately after a successful attempt.

## 10. Mapping verdicts to hypotheses

- **Hypotheses.** H1 ↔ family A; Objective 6 ↔ family B; H2 ↔ family C.
- **Test verdicts are the headline result.** The development verdicts remain the development evidence and are not revised.
- **If test and development verdicts differ** (for example, development "inconclusive" and test "improvement"), both are reported side by side. The member-level test values and the 5 fold-level differences (§7) show whether the difference reflects the ensembles or the test sample.
- **A verdict is a statement about these frozen-feature ensembles on this HAM10000 test split.** It is not about clinical performance or other datasets.

## 11. What will be claimed

- Claims are limited to the three pre-registered families and the decision rule. Everything else is descriptive.
- These scope limits stay attached to every claim:
  - frozen feature extractors, CPU only;
  - lesion-grouped (not patient-grouped) splits;
  - a single held-out test split from the same distribution, not external validation;
  - synthetic MCAR degradation.

## 12. Cost

- **Models to rebuild:** 12 arms × 15 members = 180 members (8 metadata-using DINOv2 arms, dinov2/fusion_image, fusion_clinical, and two CNN image-only arms), plus integrity-gate re-scoring.
- **Time:** about 75–90 minutes on this CPU.
- **Feature extraction:** none.

## 13. Decisions (recorded 2026-11-28 by the project owner)

- **Q1 — final models: A, cross-validation ensembles (§3).**
  - Considered and not chosen: B, refit on the full development pool with a fixed epoch count (an unvalidated procedure, no integrity gate); C, the original train/validation split (a different split from development, no integrity gate).
- **Q2 — scope: families A + B + C.** All of §4, §6 and §8 apply.

Remaining before execution:
- §0 steps 2–5: runner, dry run, review, tagged approval;
- the index-file hashes in §1.

## Dry-run record (§0 step 3, 2026-11-28/29; numbers discarded)

- **Code:** commit `7a75bd3`, clean tree, run by `scripts/dry_run_test.py`.
- **Data:** the validation partition (1,605 images, 1,196 lesions) stood in for the test set. The temporary data directory was built without any file whose name contains "test", so the real test files were never opened. `clinical_features_test.csv` was absent, which shows the runner never reads it.
- **Stages, all completed (exit 0):**
  1. Rebuilt 180 members (12 arms × 5 folds × 3 seeds) in 32 minutes.
  2. Integrity gate passed for **180/180** members: maximum probability difference 0.0, and every degraded arm reproduced its P4 joint100 metrics exactly.
  3. Stand-in hash checks passed.
  4. Label-free prediction and a hashed prediction lock: 12 files, 696 probability arrays, about 58 MB.
  5. Scoring from the lock: B = 5,000, 22 seconds.
  6. Every family produced a decision; 33 secondary rows and 12 per-arm reports were written.
- **Numbers:** meaningless, because the validation images are inside the members' training data. They are not recorded and must not be interpreted.
- **Console logs** (added 2026-11-30): `runs/console_logs/p5_dry_run.log` and `p5_dry_run2.log`. They print those meaningless numbers; read them only as the record of the gate and the stages above.

## Runner review record (§0 step 4)

An adversarial review of the runner was run (3 lenses, each checked by a skeptic). The statistics lens confirmed the numerics: bootstrap weights equal explicit lesion resampling, the fast metrics match scikit-learn, and the p formula, Holm order and decision rule match this protocol. Fixed before tagging:

1. **Clean-tree guard.** It now excludes only `runs/p5_test/`. Before the fix, the first attempt's log would have blocked every later attempt, making the crash rule impossible to follow. This was found independently by two lenses.
2. **Joint50 member-level predictions** are not locked; §5 and §7 are amended accordingly.
3. **`log.txt`** is now the full console output.
4. **Unfilled hashes** are refused before any attempt folder exists.
5. **The crash rule is enforced and logged by code**, covering partial locks and earlier results.
6. **The dry-run stand-in no longer copies `splits.csv`**, which contains test rows. The runner never read it.

Tests were added for the guard (in a temporary git repository), the crash rule and hash validation; 75/75 tests pass. Because the runner code changed, **the dry run is repeated on the final code before tagging.**

## Second dry-run record (final runner code; numbers discarded)

- **Code:** commit `8cd2ff7` (runner-review fixes), clean tree. Started 2026-11-29 01:09; completed in 28 minutes.
- **Stand-in data:** the validation partition again. The temporary data directory had no `*test*` file and no `splits.csv`.
- **Integrity gate:** **180/180** members passed.
- **Prediction lock:** 12 files and 696 arrays; the manifest SHA-256 was logged.
- **Crash-rule checks:** ran and were logged (no earlier attempt existed).
- **Scoring:** B = 5,000; all families and the 33 secondary rows were produced.
- **Logging:** `log.txt` captured the full console output (209 lines; the 3 console-only lines came after the run returned).
- **Repository:** `runs/` and the working tree were untouched.

Remaining before execution (§0 step 5): fill in the three index-file hashes (§1 and `REAL_EXPECTED` in `scripts/run_test.py`), commit, tag `p5-approved`, and the owner's explicit approval.

## Finalisation (§0 step 5, 2026-11-29)

- **Pre-flight.** The runner's own hash verification passed for all 7 test files. It read bytes only and parsed nothing:
  - `test.csv` and `dinov2_test_embeddings.npy` match `docs/provenance.md`;
  - the ResNet-50 and EfficientNet-B0 test embeddings match their manifests;
  - the index files match the value above.
- **Approval.** `REAL_EXPECTED` in `scripts/run_test.py` is filled in, and this commit is tagged `p5-approved`.
- **Execution.** `python scripts/run_test.py` (no options). It runs only at this tag, with a clean tree outside `runs/p5_test/`.
