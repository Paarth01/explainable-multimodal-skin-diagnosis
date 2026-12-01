# P10 — Second test-set evaluation: the P9 prototype ensemble (protocol)

> **EXECUTED ONCE on 2026-12-01** (`runs/p10_test/attempt_1`; test features `fb75935`; raw record `3c0bd5b`). The owner gave the final go-ahead on 2026-12-01, before any test image was read. Every gate passed; C1 was "inconclusive". The write-up is in docs/results.md (P10).
> - The test split is not used again (D3). `scripts/run_p10_test.py` refuses once a completed attempt exists.
> - Presentation change (2026-12-01, after the P10 results and write-up): at the owner's request, the README and the results summary lead with the P10 numbers, labelled as a post-hoc second use. §0 planned P10 under its own heading and §8 beside P5's, never in place of them; putting P10 first is a presentation choice the protocol did not foresee. Both are shown, and P5 remains the result for the pre-registered hypotheses.
> - The text below is the protocol as approved and tagged before execution.

**Status: APPROVED by the project owner on 2026-12-01** (v2, after review by 3 lenses with skeptics; every confirmed finding applied). D2 was approved as written in §8: only a "worse" C1 reverts the default, and the melanoma guard was not added. **Code reviewed and both dry runs passed (§7 steps 3–4; records below). This commit is tagged `p10-approved`; the owner's final go-ahead (§7 step 5) is pending.** Wording corrected since the approval, all procedural: how `TestRealData` is excluded (§6.5; pytest is not installed); and, from the code review, `FEATURE_TAG` (§5 G4), when attempt folders are committed (§7) and the limits of D3's enforcement (§0). No 518-px test feature, P9 test prediction or P9 test metric has been computed.

## 0. Why this exists, and what it costs

- **The question** (project owner, 2026-12-01): which of the two prototype ensembles is better on the HAM10000 test split?
- **The test split was used once already, in P5** (`runs/p5_test/attempt_1`). Those results are published:

  | Ensemble (clean test) | Balanced accuracy | Macro-F1 |
  |---|---|---|
  | attention, M_P5 below | 0.685 [0.637, 0.736] | 0.678 |
  | attention_maskaug, M_P5m below | 0.704 [0.657, 0.752] | 0.678 |

- **The owner chose a second, pre-registered use** over keeping the test split closed (decision D1, 2026-12-01). This departs from three earlier commitments, all disclosed here:
  1. the P5 protocol: the test split "is evaluated once";
  2. README.md: "Never use it for model selection, tuning or new comparisons". P10 is a new comparison, and rule D2 (§8) chooses a model on its result;
  3. the P9 plan (results.md): "No P9 model is evaluated on it, and no test-partition features are extracted".
- **What was chosen when:**
  - The P9 feature set and recipe (F5_R4) were chosen on development data only.
  - The P9 arm (attention_maskaug) was pre-declared in the P9 plan on 2026-11-30, after the P5 test results were known.
    - The stated reason was development-based. The prototype recodes "unknown" to missing, following the P4 development finding that P5 replicated, and only masking-augmented models were trained on missing inputs. In development the two arms differed by −0.001 balanced accuracy.
    - Even so, on the P5 test this arm already had the highest clean ensemble balanced accuracy of the 12 arms.
- **What is already known.** Both models are scored on the same images with the same bootstrap resamples, so **C1 = (M_P5m − M_P5) + C2 exactly** (§2). This holds for the point estimate and for every resample.
  - The first term is already known from P5: **+0.018 balanced accuracy, −0.000 macro-F1**.
  - Only C2 contains information not previously seen on this test split.
- **Status of the results.** P10 is a **post-hoc second use** of the test split, not a clean held-out estimate.
  - **P5 remains the project's pre-registered held-out result.** P10 is reported separately, under its own heading.
  - **No third use** (D3): after P10 the test split is not used again, for any model or analysis. The runner refuses any run once a completed attempt exists in the history (§7). Code cannot stop a deliberate rerun from an older checkout, `scripts/run_test.py` at `p5-approved`, or `TestRealData`; D3 rests on the owner's commitment.

## 1. Models (closed list)

| Name | What it is | Source of its test probabilities |
|---|---|---|
| **M_P9** | The P9 prototype ensemble: attention fusion with masking augmentation, 518 px, CLS + patch mean, recipe R4 (`artifacts/attention_maskaug_ensemble_p9/`, 15 members; `manifest.json` SHA-256 `9a55bb4d71725554…`). The prototype default. | Computed in P10 (§4–§6) |
| **M_P5** | The P5 ensemble of the proposed model: attention fusion, 224 px, CLS (`artifacts/attention_ensemble/`, 15 members; `manifest.json` SHA-256 `c2d6e22ba6093edd…`). The previous prototype default. | P5's locked arrays (`runs/p5_test/attempt_1/lock/dinov2__attention.npz`) |
| **M_P5m** | The P5 attention_maskaug ensemble: the same arm as M_P9, at 224 px with the P3 recipe. Not saved as an artifact. | P5's locked arrays (`dinov2__attention_maskaug.npz`) |

No other model is evaluated. Nothing is retrained or tuned. The two artifact folders are never edited.

## 2. Comparisons and decision rule

**Primary (one comparison):** C1 = M_P9 − M_P5, on clean test data (metadata as recorded, "unknown" kept, as in P5's headline results). It answers the owner's question. C1 is always reported next to its decomposition, (M_P5m − M_P5) + C2, with both terms.

**Decision rule:** `decide()` (`src/training/fusion_experiments.py`), unchanged, with p_holm = p, since there is one comparison. It checks the outcomes in this order:
- *improvement*: p < 0.05 and Δ > 0 on **both** balanced accuracy and macro-F1;
- *worse*: the same with Δ < 0;
- *equivalent*: both 95% CIs within ±0.02 (SESOI);
- *inconclusive*: otherwise.

**Secondary (closed list; exploratory, uncorrected; cannot change the verdict or rule D2):**
1. **C2 = M_P9 − M_P5m** (clean): the same arm, so it isolates the P9 pipeline change (518-px features and recipe R4).
2. **The prototype's input setting.** M_P9 and M_P5 with sex or site "unknown" recoded to missing, the prototype's default. The recoding uses the same `recode` function as the P8 addendum (`scripts/run_p8_addendum.py`). Reported: each ensemble's balanced accuracy and macro-F1 with CIs, and the paired difference M_P9 − M_P5.
3. **Per-model descriptive results** (clean):
   - accuracy and macro AUROC;
   - per-class recall with CIs, not interpreted for df or vasc;
   - melanoma recall and the confusion matrix;
   - ensemble ECE and Brier, labelled *ensemble calibration*.
4. **Member level.** For M_P9 and M_P5: the mean ± SD of the 15 members' balanced accuracy and macro-F1. For C1 and C2: the 5 fold-level member differences (same outer fold, averaged over seeds), and how many of the 5 share the sign of the ensemble difference, as in P5 §7.
   - Member-level test values are not compared with any development number.
   - The fixed F5_R4 configuration's own CV score is never quoted.

Anything else is post hoc and labelled as such.

**Expected precision (stated in advance; an expectation, not a measurement).**
- **P5 reference.** The closest P5 reference is family A: clean, same 224-px DINOv2 CLS embedding. Its 95% CI half-widths were ±0.024–0.027 for balanced accuracy and ±0.023–0.026 for macro-F1.
- **Why C1 is likely wider.** C1 also differs in resolution, representation, recipe and arm, so its errors are probably less correlated and its CI wider. Family B (different backbones, ±0.048–0.054) is a loose upper reference.
- **Development analogues** (Stage C procedure, single models, not the fixed F5_R4 ensemble):
  - against P3 attention (the C1 analogue): +0.029 balanced accuracy and +0.037 macro-F1;
  - against P3 attention_maskaug (the C2 analogue, exploratory): +0.030 [−0.036, +0.095] and +0.046 [−0.015, +0.108].
- **Likely outcome.** Differences of this size could easily give "inconclusive", and "equivalent" is out of reach.

## 3. Statistics

- `src/evaluation/final_test.py` is used unchanged: `bootstrap_weights`, `arm_scores`, `paired`.
- B = 5,000 lesion-level resamples with **P5_BOOT_SEED = 20261130**, the same resamples as P5. This lets P10 reproduce P5's results (R1, §5) and makes the C1 decomposition exact.
- **Paired comparisons:** uncentred paired bootstrap, percentile 95% CI, and P5's two-sided p.

## 4. Test features (label-free; extracted only after the approval tag)

- **Code.**
  - `extract_view` in `src/feature_extraction/dinov2_multiview.py` gets a `partitions` argument, defaulting to the two development partitions, and an ETA computation that does not index them. Development behaviour is otherwise unchanged.
  - A separate test-only driver, `scripts/extract_p10_test_features.py`, has its own output folder, log and reference constants. The P9 driver and its "no partition option" guarantee stay unchanged.
- **Label-free reads.**
  - The SHA-256 of `dinov2_test_index.csv` must equal `3ab49d70…` (P5 §1) before it is read. It is then read with `usecols = row_index, image_id, sha256`, where `sha256` is each image's file hash.
  - Every test CSV is read with usecols that exclude dx, dx_type and lesion_id. Nothing reads a test file without usecols, and `image_manifest_test.csv` is never opened.
  - The image file is `image_id + ".jpg"`, and its SHA-256 must equal the index's `sha256` value.
- **Order and settings:** row_index order (the row order of the committed embeddings), batch size 2 and 4 threads, as in P9.
- **Units,** view `orig` only:
  - `s256c224`, CLS + patch mean. **Gate:** its CLS columns must reproduce the committed `dinov2_test_embeddings.npy` (SHA-256 `f7140031…`) row for row.
    - The expected maximum difference is 0.0.
    - Any row above 1e-4 (P9's `GATE_TOL`) stops the extraction.
    - Any recorded value in (0, 1e-4] is disclosed.
  - `s518c518`, CLS + patch mean: M_P9's input.
- **Outputs** go to `data/processed/HAM10000/image_features/p10_test/`, written exclusive-create.
  - Manifests hold the feature and index SHA-256s, `ids_sha256`, the code SHA-256s, the git commit, the gate value and the extraction time.
  - The console log is written inside the same folder and committed with the features. It never goes to `runs/console_logs/`.
- **Cost:** about 1.75 h (2,008 images at about 0.38 + 2.75 s each, the P9 rates).

## 5. Gates

**Environment.**
- The runner is run with `.venv/Scripts/python.exe` and calls `torch.set_num_threads(4)` first.
- It refuses unless python, torch, scikit-learn, numpy and pandas match `runs/p5_test/attempt_1/environment.json` and the environment blocks of both artifact manifests: 3.12.7, 2.15.0+cpu, 1.9.1, 2.5.5 and 3.1.1.
- It records them.

**Before any label is read** (any failure stops the run):
- **G1, P9 ensemble.**
  - The artifact's file hashes are verified on loading, and `manifest.json` must hash to `9a55bb4d71725554…`.
  - Each member's out-of-fold development predictions are recomputed through **the same transform-and-predict path used for test** (`Ensemble.member_inputs` → `predict_proba`).
  - Cast to float32, they must equal `runs/p9_improvement/F5_R4/attention_maskaug/predictions.npz` exactly. Image IDs, seeds and folds must be in the same order.
- **G2, P5 lock.**
  - `sha256(lock_manifest.json)` must equal `231c7046109c79b6…`, the value in the P5 log.
  - Every `.npz` must match `manifest["files"]`, and `test_image_ids.csv` must match `manifest["test_image_ids.csv"]`.
  - Every array P10 reads (`member/clean/f{k}_s{s}` and `ensemble/clean` of `dinov2__attention.npz` and `dinov2__attention_maskaug.npz`) must match `manifest["arrays"]` (`run_test.array_hash`).
  - `results.json` must hash to `85ac8187aae5e3f6…`.
- **G3, the P5 artifact is the model P5 tested.**
  - M_P5's 15 members, loaded from `artifacts/attention_ensemble/` (manifest `c2d6e22ba6093edd…`), are applied to the committed 224-px test embeddings with label-free test metadata.
  - Their probabilities must equal P5's locked `member/clean/f{k}_s{s}` arrays exactly (float64, k = 0–4, s = 0–2).
  - This shows that the saved previous default is the model P5 tested. The secondary analysis (recoding) relies on it.
- **G4, inputs.** The runner:
  - checks that every P10 feature file matches its manifest;
  - recomputes the CLS gate itself (max |`s256c224[:, :768]` − `dinov2_test_embeddings.npy`| ≤ 1e-4, label-free);
  - checks that each manifest's `ids_sha256` equals the hash of the index's image list, its git commit is the `p10-approved` commit, and its code SHA-256s equal the extractor files as committed at that tag (the runner's `FEATURE_TAG`, which changes only if a reviewed fix requires re-extraction);
  - checks that the set of image IDs equals P5's `test_image_ids.csv`.

  Rows are aligned to P5's image order by image_id.

**After the labels are read, before any P9 metric is computed:**
- **R1, P5 reproduction.** M_P5's and M_P5m's balanced accuracy and macro-F1, point estimates and CIs, are recomputed from the locked arrays. They must equal P5's `results.json` exactly.

## 6. Label-free prediction and prediction lock

1. Test metadata is read through `load_test_inputs` (`usecols = image_id, lesion_id, age, sex, localization`; no dx).
2. Written at full precision before any label is read, with a SHA-256 for every array and file:
   - M_P9's member and ensemble probabilities, clean and recoded;
   - M_P5's ensemble probabilities, recoded.

   The lock manifest's SHA-256 is written to the log.
3. Only then does a separate scoring step read dx (`load_test_labels`).
4. **Order of outputs.** R1 runs first. `results.json` is written before any P9 metric is printed or logged, following the order in P5's runner.
5. **Outside the runner.** `tests/test_dataset.py` `TestRealData` reads `test.csv` (including dx), the test index and `clinical_features_test.csv`, to check shapes and fold disjointness, as in P5. It computes no prediction or metric, and no P9 test prediction exists when it runs. From this protocol's commit until the P10 lock, the suite is run with `TestRealData` excluded: unittest discovery with that class filtered out, because pytest is not installed, so the planned `-k "not TestRealData"` is not available (wording corrected 2026-12-01, with the code). Any full-suite run is disclosed with its commit.

## 7. Execution

**Order:**
1. This protocol is committed.
2. The owner approves it, including D2 and D3 (§9).
3. **Code**, reviewed before any dry run:
   - the `extract_view` change and the test-only extraction driver;
   - `scripts/run_p10_test.py`, which takes no command-line options;
   - unit tests on synthetic data only, including one showing that the test path reads only the permitted columns.
4. **Dry runs** (their numbers are in-sample and discarded):
   - **(a) Extraction.**
     - The new test path runs on the first 20 validation images in index order, standing in as the "test" list.
     - Its `s256c224` and `s518c518` outputs must equal the matching rows of P9's committed `dinov2mv_*_orig_validation` features exactly.
     - Its CLS must pass the gate against `dinov2_validation_embeddings.npy`.
   - **(b) Runner.** Every real-test input is substituted:
     - **Data directory:** built as in `scripts/dry_run_test.py` (no file whose name contains "test", no `splits.csv`). The validation files are copied in under the test names, and P9's committed validation features under the `p10_test` names.
     - **Stand-in P5 attempt:** produced on the same validation stand-in by `scripts/dry_run_test.py`, never by `run_test.py`'s `main()`. It writes to a fresh temporary folder outside the repository and takes about 30 min.
       - It runs at the current code only after a check that `git diff p5-approved` is empty for `run_test.py`, `dry_run_test.py`, `final_test.py` and `dataset.py`.
       - It holds the lock, `lock_manifest.json`, `test_image_ids.csv`, `results.json` and the logged manifest hash.
     - **Config fields.** The P5 attempt folder, its expected hashes and the data directory are fields of the runner's Config object, not command-line options. In dry-run mode the runner asserts that none of them resolves under `runs/p5_test/` or to a real test file.
     - G1–G4, the lock, R1, C1, C2, secondary 2 and the crash-rule checks must all run, and the dry run records that they did.
5. **Before the tag.**
   - The working tree must be clean.
   - The commit is tagged `p10-approved`.
   - The owner gives final approval.
6. The test features are extracted (§4) and committed.
7. The runner runs once.
8. **After the run.**
   - Results are committed immediately.
   - The write-up is audited for numbers and claims.
   - The post-results corrections (§8) are made and audited.

**The runner refuses to run unless:**
- `p10-approved`, or the newest `p10-approved-fix<n>` tag, is an ancestor of HEAD (`git merge-base --is-ancestor`);
- every path in `git log --format= --name-only <tag>..HEAD` lies under `data/processed/HAM10000/image_features/p10_test/`;
- `git status --porcelain --untracked-files=all` is empty, except `runs/p10_test/`;
- no `runs/p10_test/attempt_*/COMPLETE` exists, in the working tree or in any commit (no third use);
- the environment check above passes.

**Attempts and the crash rule.**
- Attempt folders are `runs/p10_test/attempt_<n>/`. Each is created without overwriting and holds a teed `log.txt`. They are kept and never deleted.
- Any later attempt must reproduce every locked array and any `results.json` of the earlier attempts exactly (P5 §9).

**Gate failures and fixes.**
- **On failure.** A failure of any G1–G4 or R1 check stops the run.
  - The attempt folder and log are kept and committed, and the failure is reported under the P10 heading.
  - No P9 metric is computed or printed.
- **Fixes.** A code fix is a dated protocol deviation:
  - committed separately, reviewed and approved by the owner;
  - tagged `p10-approved-fix<n>`, with the runner's tag constant updated in that commit (`p10-approved` is never moved).

  Every later attempt must still reproduce every earlier lock exactly.
- **Committing attempt folders.** A failed attempt's folder is committed together with the fix commit, before that commit is tagged, so the new tag's range stays empty. After a crash that needs no code change, the retry runs before the crashed attempt's folder is committed; all attempt folders are then committed with the results.
- **Disclosure.** All attempts and fix diffs are disclosed with the results. If no fix is made, the report states that P10 produced no verdict.

## 8. What will be claimed

**Fixed wording for C1.** Every C1 claim states that C1 includes an arm difference already observed on test.
- **Improvement:** "On the HAM10000 test split (second use, post hoc), M_P9 scored higher than M_P5 by X [CI] balanced accuracy and Y [CI] macro-F1; +0.018 / −0.000 of this was already known from P5 (attention_maskaug − attention)."
  - It is attributed to the P9 pipeline change only as far as C2 points the same way.
- **Inconclusive:** "The test could not show which ensemble is better: X [CI], Y [CI]."
- **Equivalent:** "The two ensembles were equivalent within ±0.02 on both metrics."
- **Worse:** reported as such.

No model is called better from point estimates. P5's verdicts are not revised, and P10 numbers are reported beside P5's, never in place of them.

**The prototype default (rule D2).**
- **If C1 is "worse", the default returns to M_P5.** Every other outcome leaves the default at M_P9, as the owner decided on 2026-12-01. These outcomes include "inconclusive", a significant deficit on one metric only, and a stopped run. The report says which case occurred.
- **This is a status-quo rule, not a test of which model is better.** Keeping M_P9 is not evidence that it is better. At the expected precision, a reversion needs a deficit of roughly 0.025–0.05 on both metrics.
- Melanoma recall and the recoded-input comparison are descriptive only for this rule.
- **Only the ensemble choice follows from P10.** This is a test-based model choice, a declared deviation from README.md's rule.
  - The recoding default, the arm and every other prototype setting stay as they are.
  - Any later change informed by P10 is labelled test-informed and cannot be evaluated on this test split (D3).
  - The test estimate quoted for the resulting default is labelled as coming from the comparison that selected it.

**Post-results corrections** (made after the results commit, then audited). These statements become false after P10 and are corrected:
- README.md: the "test set is spent" statements and the P9 prototype's "no held-out result";
- `scripts/diagnose.py`: the docstring and caveat text about P9 having no test result;
- `p9_caveats` in `src/explain/diagnose.py`, and its test in `tests/test_diagnose.py`;
- synopsis_errata.md: its P9 statements.

The P9 artifact folder, including `manifest.json`, is not edited; `diagnose.py` supersedes its stored caveat.

**Scope limits** carry over from P5 §11:
- frozen features, CPU only;
- lesion-grouped splits;
- a single test split from the same distribution;
- no external validation.

## 9. Decisions for the project owner

- **D1:** a second, pre-registered test use. Chosen 2026-12-01.
- **D2:** the default rule in §8. **Approved 2026-12-01 as written.** The alternative, keeping P9's melanoma-recall guard (revert if M_P9's test melanoma recall is more than 0.02 below M_P5's), was offered and not chosen.
- **D3:** no third use of the test split, enforced by the runner. **Approved 2026-12-01** with the protocol.

## 10. Cost

| Step | Time |
|---|---|
| Test-feature extraction | about 1.75 h |
| Extraction dry run | a few minutes |
| P5 stand-in dry run | about 30 min |
| Runner (no retraining) | a few minutes |

Plus the code review, the write-up and its audit.

## Review and dry-run records (§7 steps 3–4, 2026-12-01; dry-run numbers discarded)

**Code review** (3 lenses with skeptics: protocol conformance, test-data safety, correctness; code `f0b578b`). 17 of 21 findings were confirmed or partly confirmed, and all were applied in `28eb260`.
- **Main fix.** G4 checks the features against `FEATURE_TAG` (`p10-approved`), not against the runner's current approval tag, and hashes the extractor files as committed at that tag. Before the fix, any fix tag would have made G4 fail on every later attempt.
- **Other fixes:**
  - dry runs refuse real test hashes;
  - G1 and G3 record per-member results before stopping, and R1 keeps the recomputed P5 values;
  - secondary p-values are uncorrected (`p_holm` None, as in P5);
  - the recoded block and the descriptive results are limited to §2's closed list;
  - the git guard uses `--no-renames` and a net diff, and refuses if a completed attempt exists anywhere in the history.
- **Verified by hashing, unchanged:** the pinned P5 lock-manifest and `results.json` hashes in the runner equal the files and P5's logged line.

**Dry run (a), extraction** (`28eb260`). The test-extraction path ran on the first 20 validation images, standing in as the "test" list.
- Both units equal P9's committed validation rows exactly (`s256c224` and `s518c518`).
- The `s256c224` CLS gate against `dinov2_validation_embeddings.npy` is 0.0.
- Speed: 0.39 s/image (224 px) and 2.2 s/image (518 px).

**Dry run (b), runner** (`28eb260`).
- **Stand-in P5 attempt.** Built by `scripts/dry_run_test.py` with unchanged P5 code (`git diff p5-approved` empty for the four P5 files). All 180 members passed P5's gate, and it took about 31 min.
- **P10 runner, on the stand-in:**
  - G1: 15 of 15 exact;
  - G2 passed;
  - G3: the saved P5 ensemble reproduced the stand-in lock's 15 member arrays exactly;
  - G4: the CLS gate, recomputed, is 0.0;
  - the prediction lock was written, and R1 reproduced the stand-in P5 results exactly;
  - scoring, `results.json` and the D2 field were all produced.
- **Crash rule.** A second attempt, beside a copy of the first without `COMPLETE`, reproduced `M_P9.npz` (32 arrays), `M_P5_recoded.npz` (16 arrays) and `results.json` exactly.
- Neither dry run opened `runs/p5_test/` or any real test file. Their numbers are in-sample and were discarded.
