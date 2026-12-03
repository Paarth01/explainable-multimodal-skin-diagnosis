# Results log

Every number here comes from a saved run under `runs/`.
- **Which data each phase uses.**
  - P2–P4 and P7 are cross-validation results on the development pool (train + validation, 8,005 images).
  - The held-out test split was used in P5 (tag `p5-approved`, `runs/p5_test/attempt_1/`), the project's pre-registered held-out result, and a second and final time in P10 (tag `p10-approved`, `runs/p10_test/attempt_1/`), a disclosed post-hoc comparison of the two prototype ensembles. It is not used again.
  - P6 explains development data only.
  - P8 analyses development data and the stored P5 results. It reads no test labels and re-evaluates nothing on test.
  - P9 (the improvement study) is development cross-validation only. Its new features were extracted for the 8,005 development images only.
  - P10 evaluated the P9 prototype ensemble on the test split. Its test features were extracted without reading labels.
- **Provenance.** Each cross-validation and P6 `results.json` records the git commit, the environment and the SHA-256 of the fold file. P5 records its environment in `environment.json`, P7 in `sensitivity.json`, P8 in its `results.json`, and P10 in `runs/p10_test/attempt_1/environment.json`.
- **Status sections.** The "Status after …" blocks are snapshots taken at the end of each phase. For the current state, see the summary below, the P5 final status table and the P6–P10 conclusions.
- **Phase-time wording.** Run descriptions such as "no test-set numbers exist yet" or "the test split is untouched" (P2–P4) describe the state when that phase ran. The test set was used later, in P5, and a second time in P10. Likewise, the P6, P7 and P9 plans' statements that the test set was used once (P5) or is spent, the P9 plan's commitment that no P9 model is evaluated on test (P10 departed from it; p10_test_protocol.md §0), and P9's statements that its ensemble has no held-out result all predate P10.

## Summary: synopsis objectives and expected outcomes

Added on 2026-11-29 as an index for the final report. Each row points to the section that reports it in full. Only the rows marked "pre-registered" are confirmatory decisions; the rest are descriptive.

**Headline result: the prototype's model on test (P10).** Accuracy 0.813, balanced accuracy 0.711 [0.665, 0.760], macro-F1 0.694 [0.645, 0.734] (P9 ensemble, 518 px) (accuracy has no CI and is dominated by nv, 67% of test images; the decision metrics are balanced accuracy and macro-F1). It comes from a post-hoc, pre-registered second use of the test split; the same comparison kept this ensemble as the default, and its arm was chosen after the P5 results were known, when it already had the highest clean test balanced accuracy of P5's 12 arms (0.704), so it is not a clean held-out estimate. Against the P5 ensemble (accuracy 0.793, balanced accuracy 0.685), the test could not show which ensemble is better: balanced accuracy +0.026 [−0.008, +0.060], macro-F1 +0.015 [−0.020, +0.049] ("inconclusive"; the accuracy difference, +0.019, is descriptive and was not tested). +0.018 of the balanced-accuracy difference was already seen on this test split in P5 (attention_maskaug − attention). The pre-registered decisions in the table below come from P3–P5, P7 and P9; the test-set verdicts for H1, Objective 6 and H2 come from P5, and P10 tested none of them. Shown first at the project owner's request, decided on 2026-12-01 after the P10 results were known. The P10 protocol planned these numbers under their own heading (§0) and beside P5's, never in place of them (§8); putting them first is a presentation choice it did not foresee. Both are shown, and P5's verdicts are not revised. *(Added 2026-12-01, after commit 0f3ae86.)* The +0.018 arm term is probably mostly specific to this test split. In development CV the two arms differed by −0.001 balanced accuracy (P10, "How the compared ensemble was chosen"). Their single members differed by +0.006 on test (`runs/p5_test/attempt_1/results.json`, `per_arm`, member level: 0.6609 against 0.6553). The headline CI does not account for the arm already having the highest clean ensemble balanced accuracy of P5's 12 arms on this split when it was chosen.

| Synopsis item | Status | Headline | Where |
|---|---|---|---|
| Objective 1: frozen DINOv2 image encoder | Done, at 224 × 224 instead of 518 (errata C1); 518 px only in the P9 ensemble (P9 development CV; P10 test) | The same cached image features in every DINOv2 arm | architecture.md; provenance.md |
| Objective 2: metadata encoder | Done, with one-hot sex and site and separate missing / "unknown" / unseen states instead of label encoding (errata C2) | 26-column vector | clinical_feature_contract.md |
| Objective 3: attention-based fusion | Done: multi-head attention over 4 tokens (image, age, sex, site) | Attention weights are not importance (P6 §1) | P3; architecture.md |
| Objective 4: classifier and metrics | Done: class-weighted MLP head; primary metrics balanced accuracy and macro-F1 | Accuracy, precision, recall, F1 and per-class metrics in P8 | P3; P5; P8 §A, §C |
| Objective 5: explanations | Done, with exact grouped Shapley values in place of SHAP DeepExplainer (errata C4) and occlusion added (errata C5) | Image ≈ 80% of the Shapley attribution; occlusion beats random on deletion and insertion under the same grey-block perturbation (a consistency check, not proof of correctness); EigenCAM not shown to be faithful. These checks used the 224-px P3 model; the default prototype's 518-px explanations were not re-tested (P9 Stage D) | P6; P8 §G |
| H1 (pre-registered): attention fusion vs image-only and concatenation | Not supported: inconclusive in all 3 comparisons, in CV and on test | Test balanced accuracy 0.685 (attention), 0.685 (image-only), 0.701 (concatenation) | P3; P5 family A |
| Objective 6 (pre-registered): vs ResNet-50 and EfficientNet-B0 | Partly supported | CV: improvement over both. Test: improvement over ResNet-50 (+0.072), inconclusive against EfficientNet-B0 (+0.049). The gain comes mainly from the backbone. | P3b; P5 family B |
| H2 (extension, pre-registered): reliability conditioning beyond masking augmentation | Not confirmed: inconclusive in all 3 metadata states | — | P4; P5 family C |
| Expected Outcome 1: operational prototype | Delivered as a research prototype (`scripts/diagnose.py`); not a medical device. Default ensemble since P9: the 518-px P9 ensemble (tested in P10, a post-hoc second use of the test split: balanced accuracy 0.711, from the P10 comparison that kept it as the default, on a test split used for the second time; not a clean held-out estimate; inconclusive against the P5 ensemble, and +0.018 of the +0.026 balanced-accuracy difference was already seen on this test split in P5); the P5 ensemble remains available. The default ensemble's 518-px explanations were not re-tested for faithfulness (P9 Stage D) | Demos in `runs/prototype_demo/` (P5 ensemble) and `runs/prototype_demo_p9/` (P9 ensemble); both predate P10 | README.md "Single-case prototype"; P9 Stage D; P10 |
| Expected Outcome 2: image-only / metadata-only / fused ablation | Done, with the backbone and recipe fixed | Test balanced accuracy: metadata-only 0.338, image-only 0.685. Every image-based model is far above metadata-only; fusion adds no shown gain over image-only. | P3; P5; P8 §B |
| Expected Outcome 3: metrics and significance tests against the CNN baselines | Done: corrected resampled t-test (CV) and lesion-grouped paired bootstrap (test) | Per-class precision / recall / F1 against the baselines in P8 §A and §C | P3b; P5; P8 |
| Expected Outcome 4: case studies | Done | 7 case figures combining image explanations with grouped Shapley values | P8 §G |
| Expected Outcome 5: a definitive yes/no on fusion | The answer is "not shown"; equivalence within ±0.02 was not established either | — | P5 "Final status" |
| Age 0 treated as missing (pre-registered sensitivity analysis) | All 3 H1 decisions unchanged (weak evidence: all were already inconclusive) | — | P7 |
| P9 improvement study (post-hoc, development CV) | Both pre-registered decisions inconclusive; estimated changes of +0.034 to +0.046 (balanced accuracy and macro-F1, attention and concat), mainly from 518-px input (exploratory) | Proposed model: balanced accuracy 0.631 → 0.674, macro-F1 0.602 → 0.648; not held-out tested (P10 tested only the attention_maskaug prototype ensemble) | P9 |
| P10 second test-set evaluation (post-hoc, second use of the test split) | Inconclusive: the test could not show which prototype ensemble is better | P9 − P5 ensemble: balanced accuracy +0.026 [−0.008, +0.060], macro-F1 +0.015 [−0.020, +0.049]; +0.018 of the balanced-accuracy difference was already known from P5 | P10 |
| P11 descriptive analyses (post-hoc, development data) | Done: power of the CV design, subgroups, source probe, single-member calibration | "Equivalent" was out of reach in every pre-registered CV comparison; under 30, the two attention-fusion arms analysed detect fewer melanomas than image-only (0.22 against 0.60 at 224 px; 21 images from 10 lesions; single members; band chosen after the audit's preview), with fewer false alarms; the source is decodable from the image features (balanced accuracy 0.95) | P11 |
| P12 combined frozen backbones (post-hoc, development CV) | Both pre-registered decisions inconclusive | E1, early fusion (one head on concatenated F5 + EfficientNet-B0 features vs F5_R4): +0.007 balanced accuracy [−0.033, +0.047]; E2, late fusion (F5_R4 averaged with the stored EfficientNet-B0 member vs averaged with a second F5_R4 seed): −0.010 [−0.034, +0.015]; no gain shown | P12 |
| The prototype's default recoding of "unknown" (post-hoc) | For the P5 ensemble: removes the "unknown ⇒ nv" lean but also lowers accuracy and bkl recall on the natural development records. On test (P10, 48 affected images) it changed neither prototype ensemble's balanced accuracy or macro-F1 by more than 0.001 | Out-of-fold on development (P8 addendum); descriptive on test (P10, second use of the test split) | P8 addendum; P10 |

## Figures and tables index

**Figures** (all PNG, rendered with Pillow; the forest plot and the P8 figures from committed records, the P6 overlays and the prototype demos from the raw images when those scripts ran):
- `runs/report_figures/forest_preregistered.png`: the 16 pre-registered decisions of P3, P3b, P4 (development CV) and P5 (test), with 95% CIs and the ±0.02 band; values in `forest_preregistered.json`. Each point is the first model minus the second (positive favours the first), and "attention" is the DINOv2 attention-fusion model in every row. The 3 P7 re-decisions (all unchanged) are not plotted.
- `runs/p8_supplementary/figures/`: 20 report figures (P8 §H): confusion matrices, learning curves, Shapley shares by class, P4 degradation curves and the 7 case studies.
- `runs/p6_xai/figures/`: 7 explanation overlays (P6 §3).
- `runs/prototype_demo/*/figure.png`: the 3 prototype demo reports (P5 ensemble, 224 px).
- `runs/prototype_demo_p9/*/figure.png`: the same 3 reports with the P9 prototype ensemble (518 px).
- `runs/p11_dev_analyses/figures/`: melanoma recall by age band, top-label reliability (single members and 3-seed averages) and the source probe (P11; development data).

**Main tables, by section:**

| Topic | Section |
|---|---|
| Baselines (development CV) | P2 |
| 11 fusion arms; H1 decisions; attention diagnostics | P3 |
| Backbone × fusion; Objective 6 decisions; per-class recall | P3b |
| Metadata degradation curves; H2 decisions; per-class recall at 100% | P4 |
| Test: decisions (families A–C), per-arm results, degradation, secondary contrasts | P5 |
| Shapley shares; the "unknown" code; image-explanation checks | P6 §1–3 |
| Age 0 as missing | P7 |
| Accuracy, precision, per-class P/R/F1 (including against the baselines), metadata-only, stored test metrics, per-source results, melanoma sensitivity at fixed specificity, natural records, case studies | P8 §A–G |
| The prototype's recoding on natural records; melanomas imaged in two sources | P8 addendum |
| Improvement study: feature sets, recipes, nested selection, operating points, the P9 prototype | P9 |
| Second test-set evaluation: the P9 vs the P5 prototype ensemble | P10 |
| Power of the CV design; subgroups by age, sex, site and source; source probe; single-member calibration | P11 |
| Combining DINOv2 with EfficientNet-B0 features (early and late fusion) | P12 |

## Protocol (applies to every experiment)

- 5 lesion-grouped, class-stratified folds (`data/processed/HAM10000/cv_folds.csv`).
- For outer fold *k*: train on 3 folds, select on inner fold (*k*+1) mod 5 (hyperparameters and early stopping), evaluate on fold *k*. There is no refit on train + inner.
- The image `StandardScaler` and the clinical preprocessor are refitted on the 3 training folds of each outer fold.
- Seeds 0, 1, 2. Logistic regression is deterministic, so its three seeds are identical.
- Reported as mean ± SD over the 15 (seed, fold) runs. "fold SD" is the SD of the 5 seed-averaged fold scores.
- **Model comparisons** use the Nadeau–Bengio corrected resampled t-test on the 5 fold-level differences, after averaging over seeds (J = 5, df = 4). The correction uses n_test/n_train = 1/3: about 1,601 outer-fold images against about 4,803 images in the 3 training folds. The inner fold, used only for selection (hyperparameters and early stopping; in P9 also the nested candidate choice), is not counted as training data (`src/training/cv.py`, `compare`; `n_train` and `n_outer` in each `results.json`).
- **Pooled out-of-fold (OOF) CIs** are lesion-grouped percentile bootstrap intervals (1,000 resamples) over all 8,005 out-of-fold predictions of seed 0.

## P2 — Baselines (`runs/p2_baselines/`, commit `9df863b`)

| Model | Balanced accuracy | Macro-F1 | Macro AUROC | ECE | Accuracy |
|---|---|---|---|---|---|
| majority (class prior) | 0.143 | 0.115 | 0.500 | 0.000 | 0.670 |
| clinical_logreg (26 metadata features) | 0.320 ± 0.048 (fold SD 0.052) | 0.180 ± 0.009 | 0.750 ± 0.017 | 0.176 | 0.326 |
| image_logreg (DINOv2 CLS, C tuned) | 0.621 ± 0.036 (fold SD 0.039) | 0.580 ± 0.017 | 0.925 ± 0.005 | 0.088 | 0.745 |
| image_mlp (v1 head and recipe) | 0.621 ± 0.026 (fold SD 0.025) | 0.597 ± 0.019 | 0.936 ± 0.005 | 0.128 | 0.767 |

**Pooled OOF, seed 0, with 95% lesion-grouped CI:**

| Model | Balanced accuracy | Macro-F1 |
|---|---|---|
| clinical_logreg | 0.320 [0.294, 0.347] | 0.184 [0.172, 0.196] |
| image_logreg | 0.621 [0.591, 0.648] | 0.581 [0.555, 0.603] |
| image_mlp | 0.621 [0.594, 0.648] | 0.596 [0.571, 0.619] |

**Mean per-class recall:**

| Model | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| clinical_logreg | 0.34 | 0.37 | 0.13 | 0.69 | 0.06 | 0.40 | 0.25 |
| image_logreg | 0.49 | 0.65 | 0.57 | 0.52 | 0.58 | 0.83 | 0.71 |
| image_mlp | 0.49 | 0.69 | 0.60 | 0.45 | 0.57 | 0.86 | 0.70 |

**image_mlp − image_logreg** (`runs/p2_baselines/comparisons.json`):

| Metric | Mean difference | t (df = 4) | p |
|---|---|---|---|
| Balanced accuracy | +0.0003 | 0.01 | 0.99 |
| Macro-F1 | +0.0166 | 1.08 | 0.34 |
| Macro AUROC | +0.0116 | 2.80 | 0.049 (not significant after Holm correction for 3 metrics: 0.15) |

### What these results support

1. **The image features carry most of the signal.** Metadata alone is weak but clearly above chance: balanced accuracy 0.32 vs 0.14, AUROC 0.75. It is almost useless for melanoma (recall 0.06) and relatively informative for df (0.69).
2. **A tuned linear probe matches the MLP on balanced accuracy.** The MLP ranks slightly better (AUROC +0.012), but that evidence is borderline and does not survive correction for testing 3 metrics. Either can serve as the image-only reference; the MLP is used for P3 because the fusion models share its training procedure.
3. **The earlier v1 validation figure (balanced accuracy 0.690) was optimistic.** It used the same validation set for epoch selection and reporting, and trained on 6,400 rather than about 4,800 images. The cross-validated estimate for the same head is about 0.62.
4. **Implication for P3:** the fold SD of balanced accuracy is about 0.025–0.039, and only 5 independent folds are available. Small fusion gains of 1–2 points may therefore not reach significance. P3 should report effect sizes with CIs and per-class changes, not only p-values. This is an inference, to be checked against the actual SD of the paired differences in P3.
5. **Calibration:** class-weighted training leaves the MLP poorly calibrated (ECE 0.13). This is secondary to the research question and is recorded for completeness.

### Caveats

- Development-pool CV only; no test-set numbers exist yet.
- Splits are lesion-disjoint, not patient-disjoint (HAM10000 has no patient IDs).
- Each CV model trains on 3 of 5 folds (about 4,800 images), so absolute scores are slightly pessimistic relative to a model trained on all 8,005.

### Review record

Before these runs were produced, the P1 + P2 code went through an adversarial review: 4 lenses (leakage/protocol, statistics, correctness, reproducibility), each checked by a skeptic. No leakage or protocol bug was found. The confirmed issues were fixed in `9df863b`:

- seed repeats were being counted as independent CV pairs in the t-test;
- probabilities were saved with too few decimals to re-score AUROC and log loss;
- the fold file was not checked against its manifest hash;
- git failures were reported as a clean tree.

**First run (disclosed 2026-11-30).** A first full run with the code before these fixes was made and seen (`runs/console_logs/p2_run.log`). Its 60 per-run scores and its mean differences are identical to the committed re-run (`runs/console_logs/p2_rerun.log`). Only the t-tests differ. With seed repeats counted as independent pairs, image_mlp − image_logreg macro AUROC had t = 3.15, p = 0.007, which would have passed Holm correction for 3 metrics. After the fix it is t = 2.80, p = 0.049, not significant after Holm (table above). The first run also printed 30 scikit-learn warnings that the saved probabilities did not sum to one, the precision issue fixed above; the re-run printed none.

The trainer reproduces the v1 MLP exactly (`python scripts/run_baselines.py --check-v1`).

## P3 — Fusion models: pre-registered plan (written before the full P3 run)

All models are `FusionNet` (`src/models/fusion.py`):
- same image encoder (768 → 128), same per-feature clinical token encoders (age, sex, site), same head (128 → 64 → 7);
- same training recipe as P2 `image_mlp`.

Only the fusion operator and the reliability options differ. Masking augmentation replaces each clinical feature by its `__MISSING__` encoding with p = 0.25. The value of p was fixed a priori and not tuned.

| Name | Fusion | Reliability mask | Masking augmentation | Role |
|---|---|---|---|---|
| fusion_image | image token only | – | – | image-only arm (same network) |
| fusion_clinical | mean of clinical tokens | – | – | metadata-only arm |
| concat | concatenation | – | – | fusion control |
| gated | image + gate · clinical | – | – | fusion control |
| **attention** | image token attends over [image, age, sex, site] | – | – | **proposed model (synopsis Objective 3)** |
| concat_maskaug | concatenation | – | 0.25 | extension control |
| attention_maskaug | attention | – | 0.25 | extension control |
| attention_relmask | attention | key-padding mask | 0.25 | reliability extension |
| gated_relmask | gated | masked mean (exact image-only fallback) | 0.25 | reliability extension |

**Primary comparisons** (synopsis H1, Holm-corrected within each metric; balanced accuracy and macro-F1 are primary):
1. attention − fusion_image
2. attention − concat
3. concat − fusion_image

**Secondary comparisons** (exploratory, uncorrected):
- gated − fusion_image
- fusion_image − image_mlp (P2)
- attention_maskaug − attention
- attention_relmask − attention_maskaug
- concat_maskaug − concat
- gated_relmask − gated

Robustness to missing or unknown metadata is tested in P4. P3 uses clean data.

**Transparency note:** a seed-0 smoke run of `attention`, `attention_relmask` and `fusion_image` (written to a temporary folder, not kept) was seen before this plan was committed. The comparisons above were already fixed in `scripts/run_fusion.py` before that smoke run.

*Correction (added with the P3 results):* "not changed afterwards" no longer holds. The amendment below was written after this smoke run and before the full run. It added the decision rule and two arms, and it replaced one secondary contrast.

### P3 pre-registration amendment (2026-11-28, before the full P3 run)

These changes came from an adversarial review of the P3 code (3 lenses, each checked by a skeptic). No correctness bug was found in the models. Verified:
- the masking reproduces the preprocessor's encoding of a missing value;
- the key-padding polarity is correct;
- the exact image-only fallback holds;
- training is deterministic.

The design gaps below were fixed before any full P3 result existed.

**Disclosure:** this amendment was written after the seed-0 smoke run described in the transparency note above (seed 0: fusion_image 0.635, attention 0.629, attention_relmask 0.630 balanced accuracy). It made these changes:
- added the intersection–union decision rule and the SESOI equivalence criterion (Holm within each metric was already in the original plan);
- added the `gated_maskaug` and `attention_noclin` arms;
- replaced `gated_relmask − gated` with `gated_relmask − gated_maskaug`.

The new decision rule makes an "improvement" verdict harder to reach, not easier.

1. **Decision rule for the primary comparisons (intersection–union).**
   - *improvement*: Holm-adjusted p < 0.05 **and** mean difference > 0 on **both** balanced accuracy and macro-F1. Holm is applied across the 3 primary comparisons within each metric.
   - *worse*: the same, with a negative mean difference.
   - *equivalent*: the 95% CI of the mean difference lies within ±0.02, the smallest effect size of interest (SESOI), on both metrics.
   - *inconclusive*: otherwise.

   Macro AUROC and ECE are descriptive only; AUROC is no longer Holm-labelled.
2. **Confidence intervals.** Every comparison reports a 95% CI: mean ± t(0.975, df = 4) × corrected SE.
3. **`gated_maskaug` added.** The reliability-mask contrast for gated fusion is now `gated_relmask − gated_maskaug`. The old `gated_relmask − gated` changed two factors at once.
4. **`attention_noclin` added.** This is attention with every clinical feature always encoded as missing and excluded by the reliability mask: same architecture, no metadata. Secondary contrasts:
   - `attention − attention_noclin` (metadata effect within the attention architecture);
   - `attention_noclin − fusion_image` (architecture effect without metadata).
5. **Attention weights are not reported as modality importance.** The image also reaches the output through the residual path, and the weights ignore value-vector norms. Runs now also record the residual norm and the per-token contribution norms ‖W_o [a_1j v_1j; …; a_Hj v_Hj]‖. That is, the heads are concatenated and then projected; the output bias is excluded. Both are measured on the pre-LayerNorm sum img + attn_out. Both are descriptive only.
6. **Parameter counts** include only the components a mode actually builds.
7. **Masking-state caveat for P4.** Masking augmentation uses `__MISSING__`, which never occurs naturally for sex or site (natural gaps are `__UNKNOWN__`). Models trained without augmentation have an untrained `__MISSING__` input. P4 must therefore evaluate `__UNKNOWN__` and `__MISSING__` degradation separately.
8. **Reliability-mask caveat.** On clean data the reliability mask discards "unknown" values, which are label-informative here. `attention_relmask − attention_maskaug` on clean data measures that cost. It does not answer the robustness question, which belongs to P4.
9. **Corrected t-test edge case.** An identical difference in every fold now gives p = 0 (or p = 1 when the difference is exactly 0), not NaN.

## P3 — Fusion models: results (`runs/p3_fusion/`, commit `79d4aa3`)

All 165 runs (11 models × 5 folds × 3 seeds) ran at clean commit `79d4aa3`. Development-pool CV only; the test split is untouched.

### Performance (mean ± SD over 15 runs; fold SD in brackets)

| Model | Parameters | Balanced accuracy | Macro-F1 | Macro AUROC | ECE |
|---|---|---|---|---|---|
| fusion_image | 107,143 | 0.624 ± 0.031 [0.032] | 0.590 ± 0.025 | 0.936 | 0.128 |
| image_mlp (P2, reference) | 230,663 | 0.621 ± 0.026 [0.025] | 0.597 ± 0.019 | 0.936 | 0.128 |
| fusion_clinical | 12,167 | 0.301 ± 0.039 [0.020] | 0.218 ± 0.013 | 0.740 | 0.196 |
| concat | 135,175 | 0.645 ± 0.036 [0.037] | 0.614 ± 0.021 | 0.944 | 0.104 |
| gated | 143,495 | 0.631 ± 0.028 [0.028] | 0.600 ± 0.022 | 0.941 | 0.112 |
| **attention** (proposed) | 176,903 | 0.631 ± 0.027 [0.024] | 0.602 ± 0.022 | 0.932 | 0.143 |
| attention_noclin | 176,903 | 0.619 ± 0.028 [0.028] | 0.580 ± 0.019 | 0.923 | 0.142 |
| concat_maskaug | 135,175 | 0.641 ± 0.035 [0.034] | 0.607 ± 0.027 | 0.945 | 0.114 |
| gated_maskaug | 143,495 | 0.636 ± 0.028 [0.026] | 0.609 ± 0.023 | 0.940 | 0.113 |
| attention_maskaug | 176,903 | 0.630 ± 0.025 [0.016] | 0.592 ± 0.021 | 0.932 | 0.136 |
| attention_relmask | 176,903 | 0.635 ± 0.032 [0.031] | 0.599 ± 0.025 | 0.930 | 0.128 |
| gated_relmask | 143,495 | 0.629 ± 0.033 [0.033] | 0.597 ± 0.023 | 0.939 | 0.121 |

The parameter count for image_mlp was computed with `count_parameters(MLP(256))`; P2 did not record it.

### Primary comparisons (pre-registered decision rule)

Each cell is the mean difference with its 95% CI and the Holm-adjusted p. The CIs use the Nadeau–Bengio corrected SE (df = 4) but are **not** adjusted for multiplicity; the decisions use the Holm-adjusted p.

| Comparison | Balanced accuracy | Macro-F1 | **Decision** |
|---|---|---|---|
| attention − fusion_image | +0.007 [−0.025, +0.038], p = 0.67 | +0.012 [−0.029, +0.052], p = 0.78 | **inconclusive** |
| attention − concat | −0.014 [−0.051, +0.022], p = 0.67 | −0.012 [−0.045, +0.022], p = 0.78 | **inconclusive** |
| concat − fusion_image | +0.021 [+0.001, +0.041], p = 0.13 | +0.023 [−0.001, +0.047], p = 0.16 | **inconclusive** |

Macro AUROC is descriptive only and not part of the decision rule:
- attention − fusion_image: −0.004 [−0.014, +0.007]
- attention − concat: −0.012 [−0.020, −0.003]
- concat − fusion_image: +0.008 [+0.002, +0.014]

### What can and cannot be concluded

1. **The proposed attention fusion is not shown to improve on image-only, and it is not shown to be better than plain concatenation.**
   - Against image-only, the CIs span −2.5 to +3.8 points (balanced accuracy) and −2.9 to +5.2 points (macro-F1). The data neither support nor exclude a meaningful gain.
   - Against concatenation, every point estimate favours concatenation: −1.4 balanced accuracy, −1.2 macro-F1, −1.2 AUROC. Four of 5 folds favour concatenation on balanced accuracy. *(Fragile: not reproduced under retraining in P7; see P7 conclusion 4.)* The CI upper limits (+0.022 on both metrics) only just exceed the 0.02 SESOI, so a meaningful advantage for attention is not formally excluded. Under the pre-registered rule this is "inconclusive", not "worse".
   - **Per the synopsis's own commitment, this is a negative or inconclusive result and must be reported as such.**
2. **The most consistent effect is metadata through simple concatenation**, but it does not meet the pre-registered bar.
   - concat − fusion_image is positive in all 5 folds (balanced accuracy +0.013 to +0.037).
   - Balanced accuracy: 95% CI [+0.001, +0.041], unadjusted p = 0.044. The CI uses the corrected SE but no multiplicity adjustment, and it just excludes 0. *(Fragile: not reproduced under retraining in P7; see P7 conclusion 4.)*
   - Macro-F1: CI [−0.001, +0.047], p = 0.053, which just includes 0.
   - Macro AUROC is also higher (descriptive: +0.008 [+0.002, +0.014]).
   - After Holm correction neither primary metric is significant, and the CIs are too wide to show equivalence.
   - Summary: consistent with a small metadata benefit of about 2 points that this design cannot confirm. The likely main reason is that 5 folds give df = 4, and the corrected t-test is deliberately conservative.
   - Later evidence: on the held-out test the member-level lean was only +0.005 balanced accuracy and +0.007 macro-F1 (P5, "What the test shows", item 1), and under the P7 age-0 variant (development CV) it was +0.014 [−0.006, +0.033] balanced accuracy and +0.023 [−0.011, +0.056] macro-F1.
3. **Other secondary contrasts** (exploratory, uncorrected):
   - **Metadata within the attention architecture.** attention − attention_noclin: +0.012 balanced accuracy [−0.014, +0.038] and +0.022 macro-F1 [−0.005, +0.049]; macro-F1 is positive in all 5 folds.
   - **The attention architecture without metadata is no better, and is descriptively worse on ranking.** attention_noclin − fusion_image:
     - −0.005 balanced accuracy [−0.016, +0.006]
     - −0.011 macro-F1 [−0.036, +0.015]
     - −0.013 macro AUROC [−0.017, −0.009], lower in all 5 folds

     So the attention model's lower AUROC relative to image-only comes from the architecture, not from metadata.
   - **Gated fusion.** gated − fusion_image: +0.007 balanced accuracy [−0.018, +0.032], +0.010 macro-F1 [−0.024, +0.043]; not significant.
4. **Masking augmentation costs nothing measurable on clean data.** Every `*_maskaug − *` difference is within ±0.01 balanced accuracy, with CIs including 0.
5. **The reliability mask shows no detectable clean-data effect, but the evidence is weak.**
   - attention_relmask − attention_maskaug: +0.005 balanced accuracy [−0.038, +0.048]. This CI is too wide to be informative.
   - gated_relmask − gated_maskaug: −0.007 balanced accuracy [−0.033, +0.019] and −0.012 macro-F1 [−0.027, +0.003]. Macro-F1 is lower in all 5 folds, but not significantly (uncorrected p = 0.09).
   - The clean-data cost anticipated in amendment item 8 can be neither confirmed nor excluded. Only about 2.5% of development rows (203 of 8,005) have age missing or sex/site recorded "unknown", which bounds any such cost.
   - Whether the mask helps when metadata is missing is the P4 question.
6. **Image arm consistency.** FusionNet's image-only arm shows no detectable difference from the P2 image_mlp: +0.003 balanced accuracy [−0.019, +0.025] and −0.006 macro-F1 [−0.028, +0.015]. Equivalence within ±0.02 is not shown. The check does show that the smaller FusionNet image arm is not visibly handicapped relative to the P2 reference.
7. **Metadata alone** reaches balanced accuracy 0.301 (FusionNet), against 0.320 for P2 logistic regression.
8. **Per-class recall changes** (mean over runs; df and vasc have very few images per fold, so their changes are noisy):

   | Comparison | akiec | bcc | bkl | df | mel | nv | vasc |
   |---|---|---|---|---|---|---|---|
   | attention − fusion_image | +0.008 | −0.014 | +0.018 | +0.037 | −0.001 | +0.014 | −0.015 |
   | attention − concat | −0.045 | −0.011 | +0.006 | −0.011 | −0.009 | −0.007 | −0.024 |
   | concat − fusion_image | +0.053 | −0.003 | +0.011 | +0.048 | +0.008 | +0.021 | +0.009 |

   Melanoma recall is essentially unchanged by either fusion method.
9. **Pooled out-of-fold results, seed 0** (lesion-grouped 95% CI):

   | Model | Balanced accuracy | Macro-F1 |
   |---|---|---|
   | fusion_image | 0.628 [0.601, 0.656] | 0.595 [0.570, 0.617] |
   | fusion_clinical | 0.300 [0.275, 0.326] | 0.224 [0.209, 0.238] |
   | concat | 0.639 [0.609, 0.665] | 0.599 [0.573, 0.622] |
   | gated | 0.635 [0.608, 0.663] | 0.598 [0.572, 0.621] |
   | attention | 0.629 [0.600, 0.657] | 0.597 [0.571, 0.619] |
   | attention_noclin | 0.620 [0.592, 0.647] | 0.584 [0.560, 0.606] |
   | concat_maskaug | 0.636 [0.608, 0.664] | 0.612 [0.585, 0.634] |
   | gated_maskaug | 0.641 [0.614, 0.667] | 0.602 [0.578, 0.623] |
   | attention_maskaug | 0.621 [0.593, 0.647] | 0.581 [0.556, 0.603] |
   | attention_relmask | 0.630 [0.602, 0.659] | 0.588 [0.562, 0.611] |
   | gated_relmask | 0.640 [0.613, 0.668] | 0.602 [0.577, 0.625] |

### Attention diagnostics (descriptive, not importance)

- **Weights and contributions point in different directions.**
  - Mean attention weights of the image query over [image, age, sex, site]: 0.23 / 0.33 / 0.17 / 0.28.
  - Contribution norms tell a different story. The image enters the fused vector through the residual (mean norm 15.9) plus its own attention term (8.7), while age, sex and site add 3.9, 1.1 and 1.7.
  - Reading the weights as "the model relies on age and site more than on the image" would be wrong.
- **Weights by true class** (descriptive): nv attends most to age (0.38), df to site (0.45), vasc to the image token (0.55).
- Mean image-token weight is 0.23 (attention), 0.32 (attention_maskaug) and 0.45 (attention_relmask), all descriptive. Masking augmentation alone already moves weight towards the image token, and the reliability mask moves it further. attention_noclin puts all weight on the image, as designed.

### Status of the synopsis hypothesis H1

Not supported by this experiment.

**Setting:** cached frozen DINOv2 ViT-B/14 CLS features at 224 px; CPU-only training of small heads; lesion-grouped (not patient-grouped) 5-fold CV of the HAM10000 development pool. The test set has not been used.

**What was found:**
- Attention-based fusion showed no confirmed improvement over image-only, and none over concatenation.
- For attention − image-only, the 95% CIs (balanced accuracy −2.5 to +3.8 points; macro-F1 −2.9 to +5.2 points) exclude neither a small loss nor a gain of about 4–5 points.
- The study can neither confirm nor exclude a gain at or above the 2-point SESOI.

**Still to run:** the ResNet50 / EfficientNet-B0 backbone comparison (synopsis Objective 6) and the missing-metadata robustness experiment (P4).

### Run note

The console log of the run (`runs/console_logs/p3_run.log`; not stored under `runs/p3_fusion/`) contained one PyTorch `UserWarning` from `attention_contributions`: the output-projection bias norm was converted to a float while still requiring grad. It does not affect any value. It was fixed after these results in commit `3a7eff9`.

## P3b — CNN backbones: pre-registered plan (written before any CNN result)

**Goal:** synopsis Objective 6 (ResNet-50 and EfficientNet-B0 baselines under identical settings) and the Problem Statement's request to separate the backbone effect from the fusion effect.

**Features.** Frozen ImageNet weights, loaded through the installed `transformers` package:
- `microsoft/resnet-50@34c2154` → 2,048-d pooled features;
- `google/efficientnet-b0@3d8d75d` → 1,280-d pooled features.

Every backbone sees the same pixels as the cached DINOv2 features: DINOv2's processor without normalisation (short edge 256, bicubic, centre crop 224). Only each model's native normalisation differs. A test confirms this geometry reproduces the DINOv2 preprocessing exactly. Feature manifests record weight and embedding SHA-256 hashes.

**Arms.** `fusion_image`, `concat` and `attention` per CNN backbone. Code, recipe, folds and seeds are identical to P3, via `src/training/fusion_experiments.py`. That refactor of `run_fusion.py` was verified to reproduce P3's `comparisons.json` exactly and one retrained P3 run bit-for-bit. The DINOv2 arms are reused from `runs/p3_fusion`.

**Primary** (Objective 6 literal; same decision rule as P3; Holm across these 2 comparisons within each metric):
1. dinov2/attention − resnet50/fusion_image
2. dinov2/attention − efficientnet_b0/fusion_image

These mix backbone and fusion effects by design.

**Secondary** (decomposition, exploratory, uncorrected):
- Backbone effect, image-only:
  - dinov2 − resnet50
  - dinov2 − efficientnet_b0
  - resnet50 − efficientnet_b0
- Within each CNN backbone:
  - attention − fusion_image
  - concat − fusion_image
  - attention − concat

### P3b pre-registration amendment (before any CNN result)

An adversarial review of the P3b code (3 lenses, each checked by a skeptic) found one real bug, fixed before any EfficientNet feature was saved.

1. **EfficientNet-B0 normalisation bug (high).**
   - **The cause.** The Hugging Face `EfficientNetImageProcessor` has `include_top=True` and divides by `image_std` (≈ 0.479) twice. Its effective normalisation is therefore (x − mean) / std², which is standard ImageNet normalisation (std 0.229 / 0.224 / 0.225). The first extractor divided only once, so EfficientNet would have received inputs at about 0.47× the expected scale.
   - **What happened to the run.** The extraction was stopped at 1,616 of 6,400 training images. No EfficientNet file was ever written.
   - **The fix.** Normalisation now runs through each model's own processor, with resize, crop and rescale disabled. A test checks that every backbone's effective normalisation is ImageNet's.
   - **ResNet-50** features (extracted at `285180e`) were verified identical to ResNet-50's native normalisation and are kept.
   - The earlier statement that each model got "its native normalisation, because the weights expect std ≈ 0.479" was wrong. Every backbone now gets the same pixels **and** effectively the same ImageNet normalisation.
2. **Scope.**
   - The CNN baselines are frozen-feature probes, trained with the identical FusionNet head and recipe. Conclusions do not extend to fine-tuned CNNs, which were not run because the project is CPU-only.
   - A primary "improvement" is a system-level result. Attributing it to backbone or to fusion comes only from the exploratory decomposition, and P3b does not change the status of H1.
3. **Capacity.** The head width (d = 128) and the recipe are identical across backbones, but the image encoder's input layer scales with the embedding dimension. Parameter counts (fusion_image / concat / attention):

   | Backbone | fusion_image | concat | attention |
   |---|---|---|---|
   | DINOv2 (768) | 107,143 | 135,175 | 176,903 |
   | EfficientNet-B0 (1,280) | 172,679 | 200,711 | 242,439 |
   | ResNet-50 (2,048) | 270,983 | 299,015 | 340,743 |

   The extra capacity goes to the CNN baselines.
4. **Added secondary contrasts:**
   - dinov2/attention − dinov2/fusion_image, which completes the decomposition of each primary contrast into a fusion term plus a backbone term;
   - like-for-like comparisons for each CNN *b*: dinov2/attention − *b*/attention and dinov2/concat − *b*/concat.

   A formal backbone × fusion interaction test is not run: with df = 4 it would be uninformative. The within-backbone fusion effects are reported side by side instead.
5. **Provenance safeguards.**
   - `compare()` now refuses to pair results produced with different fold files, and records the fold hash.
   - The runner verifies each backbone's embeddings against their manifest SHA-256 before training, and records model revision, weight hash and extraction commit in every `results.json`.


## P3b — CNN backbones: results (`runs/p3b_backbones/`, commit `c33ee96`)

All 90 CNN runs (2 backbones × 3 arms × 5 folds × 3 seeds) ran at clean commit `c33ee96`, with no warnings (console log: `runs/console_logs/p3b_run.log`). The DINOv2 arms are the P3 runs (commit `79d4aa3`). Every comparison checks that both sides used the same fold file. Development-pool CV only; the test split is untouched.

**Scope:** all backbones are frozen feature extractors with the identical FusionNet head and recipe. These are not fine-tuned CNNs.

### Performance (mean ± SD over 15 runs; fold SD in brackets)

| Backbone / arm | Parameters | Balanced accuracy | Macro-F1 | Macro AUROC | ECE |
|---|---|---|---|---|---|
| dinov2/fusion_image | 107,143 | 0.624 ± 0.031 [0.032] | 0.590 ± 0.025 | 0.936 | 0.128 |
| dinov2/concat | 135,175 | 0.645 ± 0.036 [0.037] | 0.614 ± 0.021 | 0.944 | 0.104 |
| dinov2/attention | 176,903 | 0.631 ± 0.027 [0.024] | 0.602 ± 0.022 | 0.932 | 0.143 |
| resnet50/fusion_image | 270,983 | 0.530 ± 0.035 [0.034] | 0.503 ± 0.024 | 0.887 | 0.144 |
| resnet50/concat | 299,015 | 0.543 ± 0.043 [0.042] | 0.528 ± 0.027 | 0.907 | 0.132 |
| resnet50/attention | 340,743 | 0.521 ± 0.034 [0.029] | 0.498 ± 0.020 | 0.896 | 0.176 |
| efficientnet_b0/fusion_image | 172,679 | 0.540 ± 0.031 [0.030] | 0.517 ± 0.026 | 0.908 | 0.144 |
| efficientnet_b0/concat | 200,711 | 0.565 ± 0.048 [0.047] | 0.543 ± 0.037 | 0.922 | 0.138 |
| efficientnet_b0/attention | 242,439 | 0.562 ± 0.044 [0.046] | 0.535 ± 0.032 | 0.913 | 0.156 |

### Primary comparisons (pre-registered: synopsis Objective 6; Holm across the 2 comparisons within each metric)

Each cell is the mean difference with its 95% CI (corrected SE, df = 4, not adjusted for multiplicity) and the Holm-adjusted p.

| Primary comparison | Balanced accuracy | Macro-F1 | Decision |
|---|---|---|---|
| dinov2/attention − resnet50/fusion_image | +0.100 [+0.043, +0.158], Holm p = 0.008 | +0.099 [+0.041, +0.157], Holm p = 0.010 | **improvement** |
| dinov2/attention − efficientnet_b0/fusion_image | +0.090 [+0.062, +0.118], Holm p = 0.002 | +0.085 [+0.043, +0.127], Holm p = 0.010 | **improvement** |

AUROC (descriptive): dinov2/attention − resnet50/fusion_image: +0.045 [+0.028, +0.063], p = 0.002; dinov2/attention − efficientnet_b0/fusion_image: +0.024 [-0.000, +0.049], p = 0.051.

Mean per-class recall change for the primary comparisons:

| Primary comparison | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| dinov2/attention − resnet50/fusion_image | +0.038 | +0.154 | +0.098 | +0.207 | +0.096 | +0.021 | +0.088 |
| dinov2/attention − efficientnet_b0/fusion_image | -0.009 | +0.149 | +0.047 | +0.259 | +0.067 | +0.012 | +0.106 |

### Decomposition and cross-backbone consistency (secondary, exploratory, uncorrected)

Each cell is the mean difference with its 95% CI and unadjusted p. The last column counts the folds (of 5) in which the difference is positive.

| Secondary contrast | Balanced accuracy | Macro-F1 | Macro AUROC | Folds > 0 (bal / F1 / AUROC) |
|---|---|---|---|---|
| dinov2/fusion_image − resnet50/fusion_image | +0.094 [+0.061, +0.127], p = 0.001 | +0.087 [+0.063, +0.112], p = 0.001 | +0.049 [+0.030, +0.067], p = 0.002 | 5 / 5 / 5 |
| dinov2/fusion_image − efficientnet_b0/fusion_image | +0.084 [+0.049, +0.118], p = 0.003 | +0.073 [+0.042, +0.105], p = 0.003 | +0.028 [+0.003, +0.053], p = 0.034 | 5 / 5 / 5 |
| resnet50/fusion_image − efficientnet_b0/fusion_image | -0.010 [-0.061, +0.041], p = 0.617 | -0.014 [-0.052, +0.023], p = 0.354 | -0.021 [-0.033, -0.009], p = 0.009 | 3 / 2 / 0 |
| dinov2/attention − dinov2/fusion_image | +0.007 [-0.025, +0.038], p = 0.598 | +0.012 [-0.029, +0.052], p = 0.477 | -0.004 [-0.014, +0.007], p = 0.416 | 3 / 4 / 1 |
| resnet50/attention − resnet50/fusion_image | -0.010 [-0.048, +0.029], p = 0.531 | -0.005 [-0.033, +0.024], p = 0.673 | +0.009 [-0.008, +0.027], p = 0.214 | 1 / 1 / 4 |
| resnet50/concat − resnet50/fusion_image | +0.012 [-0.030, +0.054], p = 0.467 | +0.025 [-0.012, +0.061], p = 0.133 | +0.020 [+0.013, +0.027], p = 0.001 | 4 / 4 / 5 |
| resnet50/attention − resnet50/concat | -0.022 [-0.058, +0.015], p = 0.174 | -0.029 [-0.055, -0.004], p = 0.033 | -0.011 [-0.026, +0.005], p = 0.126 | 1 / 0 / 0 |
| efficientnet_b0/attention − efficientnet_b0/fusion_image | +0.022 [-0.014, +0.058], p = 0.169 | +0.017 [-0.007, +0.042], p = 0.123 | +0.006 [-0.010, +0.021], p = 0.364 | 5 / 5 / 4 |
| efficientnet_b0/concat − efficientnet_b0/fusion_image | +0.025 [-0.015, +0.065], p = 0.162 | +0.026 [-0.001, +0.053], p = 0.055 | +0.014 [+0.009, +0.019], p = 0.001 | 5 / 5 / 5 |
| efficientnet_b0/attention − efficientnet_b0/concat | -0.003 [-0.033, +0.028], p = 0.817 | -0.008 [-0.035, +0.018], p = 0.430 | -0.008 [-0.019, +0.002], p = 0.083 | 2 / 2 / 0 |
| dinov2/attention − resnet50/attention | +0.110 [+0.072, +0.148], p = 0.001 | +0.104 [+0.058, +0.149], p = 0.003 | +0.036 [+0.026, +0.046], p < 0.001 | 5 / 5 / 5 |
| dinov2/concat − resnet50/concat | +0.102 [+0.042, +0.163], p = 0.009 | +0.086 [+0.043, +0.128], p = 0.005 | +0.037 [+0.022, +0.051], p = 0.002 | 5 / 5 / 5 |
| dinov2/attention − efficientnet_b0/attention | +0.068 [+0.007, +0.129], p = 0.036 | +0.067 [+0.007, +0.128], p = 0.036 | +0.019 [-0.004, +0.041], p = 0.079 | 5 / 5 / 5 |
| dinov2/concat − efficientnet_b0/concat | +0.080 [+0.026, +0.134], p = 0.014 | +0.070 [+0.007, +0.133], p = 0.036 | +0.022 [-0.002, +0.046], p = 0.061 | 5 / 5 / 5 |

Pooled out-of-fold results, seed 0, with lesion-grouped 95% CI:

| Model (pooled OOF, seed 0) | Balanced accuracy | Macro-F1 |
|---|---|---|
| dinov2/fusion_image | 0.628 [0.601, 0.656] | 0.595 [0.570, 0.617] |
| dinov2/concat | 0.639 [0.609, 0.665] | 0.599 [0.573, 0.622] |
| dinov2/attention | 0.629 [0.600, 0.657] | 0.597 [0.571, 0.619] |
| resnet50/fusion_image | 0.520 [0.493, 0.545] | 0.499 [0.473, 0.520] |
| resnet50/concat | 0.558 [0.530, 0.586] | 0.534 [0.508, 0.556] |
| resnet50/attention | 0.512 [0.486, 0.538] | 0.504 [0.479, 0.528] |
| efficientnet_b0/fusion_image | 0.538 [0.513, 0.563] | 0.517 [0.494, 0.539] |
| efficientnet_b0/concat | 0.565 [0.537, 0.591] | 0.539 [0.514, 0.563] |
| efficientnet_b0/attention | 0.568 [0.543, 0.595] | 0.534 [0.511, 0.557] |

### What can and cannot be concluded

1. **Objective 6 is met on development-pool CV, and both pre-registered primary comparisons are "improvement".**
   - The proposed system (frozen DINOv2 + metadata + attention fusion) beats the frozen ImageNet ResNet-50 and EfficientNet-B0 image-only baselines, trained with the identical head and recipe.
   - The gains are +0.100 and +0.090 balanced accuracy, and +0.099 and +0.085 macro-F1, in all 5 folds.
   - The largest per-class gains are for df and bcc in both comparisons. Third is bkl against ResNet-50 (+0.098, closely followed by mel +0.096 and vasc +0.088) and vasc against EfficientNet-B0 (+0.106). df (18 images per fold) and vasc (22–23) are small classes, so their changes are noisy.
   - Melanoma recall improves by +0.096 and +0.067. akiec changes by +0.038 and −0.009, and nv changes least (+0.021 and +0.012).
2. **That improvement is mainly a backbone effect, not an attention-fusion effect.** At fold level each primary difference splits exactly into a backbone term and a fusion term:
   - The backbone term, DINOv2 image-only minus CNN image-only, is +0.094 (vs ResNet-50) and +0.084 (vs EfficientNet-B0) balanced accuracy, in all 5 folds. That is about 93% of each primary point estimate.
   - The fusion term, DINOv2 attention minus DINOv2 image-only, is +0.007 [−0.025, +0.038], as reported in P3. It cannot be distinguished from 0, but a modest fusion contribution is not excluded either.
   - Splitting the other way, like-for-like (DINOv2 attention minus CNN attention), the backbone term is about 110% (ResNet-50) and 76% (EfficientNet-B0) of the primary estimate. The attribution therefore depends on the reference path, but the backbone dominates in every version.
   - **The P3b "improvement" therefore does not support H1.** As pre-registered, it is a system-level result.
3. **The backbone advantage is a frozen-feature observation.**
   - DINOv2 ViT-B/14 (86.6 M backbone parameters, self-supervised on LVD-142M) gives clearly better frozen features for this task than ResNet-50 (23.5 M) or EfficientNet-B0 (4.0 M) trained on ImageNet-1k: +0.07 to +0.11 balanced accuracy for every fusion arm, like-for-like.
   - Backbone size and pretraining data differ, so this compares off-the-shelf frozen backbones; it does not isolate any single design factor.
   - Fine-tuned CNNs were not run (CPU-only) and are commonly much stronger than frozen probes.
   - ResNet-50 and EfficientNet-B0 show no detectable difference in balanced accuracy (−0.010 [−0.061, +0.041], 3/5 folds). The CI is far too wide to show equivalence. EfficientNet-B0 ranks better (AUROC +0.021 [+0.009, +0.033], higher in all 5 folds; exploratory, uncorrected).
4. **The P3 fusion pattern is directionally consistent across the three frozen backbones, except for attention versus image-only.**
   - These are exploratory checks: 42 uncorrected tests in the P3b secondary family. The DINOv2 row is P3 itself, and all backbones share the same images, labels, folds, seeds and metadata. So this shows robustness to the choice of frozen feature extractor; it is not an independent replication of an effect P3 did not confirm.
   - *Concatenation versus image-only.*
     - Balanced accuracy: +0.021 (DINOv2), +0.012 (ResNet-50), +0.025 (EfficientNet-B0), positive in 5, 4 and 5 of 5 folds. Only DINOv2's CI (not adjusted for multiplicity) just excludes 0 *(Fragile: not reproduced under retraining in P7; see P7 conclusion 4.)*: [+0.001, +0.041], p = 0.044, not significant after Holm in P3 (p = 0.13). The ResNet-50 [−0.030, +0.054] and EfficientNet-B0 [−0.015, +0.065] CIs include 0.
     - Macro AUROC improves on every backbone with the CI excluding 0: +0.008, +0.020 and +0.014, each positive in all 5 folds.
     - The direction is consistent with a small metadata benefit through simple concatenation. On test, where only the DINOv2 concat arm was evaluated, the member-level lean was smaller (P5, "What the test shows", item 1).
   - *Attention versus image-only.* Inconsistent across backbones:
     - DINOv2: +0.007 (3/5 folds).
     - ResNet-50: −0.010 (1/5).
     - EfficientNet-B0: +0.022 [−0.014, +0.058], positive in 5/5 folds on both balanced accuracy and macro-F1 (macro-F1 +0.017 [−0.007, +0.042]). This point estimate exceeds the 0.02 SESOI, but it is exploratory, uncorrected and not significant (p = 0.17).
   - *Attention versus concatenation.* Never ahead on balanced accuracy: −0.014 (DINOv2), −0.022 (ResNet-50), −0.003 (EfficientNet-B0). On macro-F1 it is −0.012, −0.029 [−0.055, −0.004] and −0.008.
   - **The proposed attention fusion is not shown to add anything over concatenation on any backbone.**
5. **Calibration** (descriptive): the attention arm has the highest ECE on every backbone (0.143 / 0.176 / 0.156), against 0.104 / 0.132 / 0.138 for concatenation.

### Status after P3b

- **H1:** still not supported.
  - The pre-registered test (DINOv2, P3) was inconclusive.
  - Exploratory, uncorrected checks on the two CNN backbones are mixed: ResNet-50 −0.010; EfficientNet-B0 +0.022 [−0.014, +0.058], 5/5 folds.
  - The evidence does not exclude a gain at or above the 2-point SESOI.
- **Objective 6** (CNN baselines under identical settings): completed with frozen-feature probes. The proposed system beats them on development-pool CV, and the gain comes mainly from the DINOv2 backbone.
- **Still to run:** the missing-metadata robustness experiment (P4) and the final, single test-set evaluation.

## P4 — Robustness to missing, unknown and unseen metadata: pre-registered plan (written before the full P4 run)

**Question.** This tests the reliability extension; it is not part of the synopsis. P3 found no clean-data effect of masking augmentation or of the reliability mask. P4 asks whether they matter when metadata is degraded at inference time.

**Models.** The 8 metadata-using P3 DINOv2 arms:
- concat, gated, attention;
- concat_maskaug, gated_maskaug, attention_maskaug;
- attention_relmask, gated_relmask.

Each is retrained with identical code and seeds. Its configuration is read from `runs/p3_fusion/<arm>/results.json`, so the clean predictions must reproduce P3 exactly; this is checked and reported. The image-only reference is P3 `fusion_image`, which metadata cannot affect.

**Degradation** (`src/evaluation/degradation.py`, evaluation only, never used in training):
- **Method.** The evaluation fold's *raw* metadata is modified and re-encoded with that fold's own fitted clinical preprocessor, exactly as real inference input would be.
- **States.** The three states stay separate, as the P3 amendment requires:
  - *missing*: value absent (NaN). Encoded as the training median for age and `__MISSING__` for sex and site.
  - *unknown*: recorded as "unknown" (`__UNKNOWN__`). Age has no unknown state, so age is set missing.
  - *unseen*: a category never seen in training (`__UNSEEN__`); age is set missing.

  In every state the reliability flag is 0.
- **Conditions.** Joint MCAR degradation of age, sex and site at 25 / 50 / 75 / 100% in each state, plus single-feature 100% conditions (age; sex × 3 states; site × 3 states). That is 19 conditions.
- **Pairing.** The mask seed depends only on (fold, condition, draw), so every model and training seed sees identical degraded inputs. Partial rates average 5 mask draws.

**Primary** (H2: does reliability conditioning help beyond masking augmentation? Same rule as P3: intersection–union on balanced accuracy and macro-F1, Holm across the 3 comparisons within each metric, SESOI 0.02, AUROC descriptive):
1. attention_relmask − attention_maskaug at 100% joint degradation, state *missing*
2. the same, state *unknown*
3. the same, state *unseen*

**Secondary** (exploratory, uncorrected):
- gated_relmask − gated_maskaug at 100% joint degradation, for each state.
- Every arm at 100% joint degradation minus fusion_image on clean data (H3, graceful degradation). Labelled descriptively as "non-inferior" when the 95% CI lower bound is above −0.02.

**Descriptive:** degradation curves for every arm, rate and state, and the single-feature conditions.

**Expectations, stated before the run:**
- With every flag 0, gated_relmask equals its own image path, so its 100% results must be identical across states. attention_relmask must also be state-invariant at 100%.
- Models that never saw a state in training may degrade more in that state. The `__MISSING__` and `__UNSEEN__` one-hot columns never occur in clean training data unless masking augmentation is used, and `__UNSEEN__` never occurs even with it.

**Transparency note:** a seed-0 smoke run of `gated_relmask` alone (temporary folder, not kept) was seen before this plan was committed. The comparisons above were fixed in `scripts/run_robustness.py` before that smoke run and are not changed here.

### P4 pre-registration amendment (before the full P4 run)

These changes come from an adversarial review of the P4 code (3 lenses, each checked by a skeptic). No must-fix defect was found. The review verified that:
- degradation produces exactly the intended encodings on real fold data;
- masks are paired across models and seeds;
- the evaluation hook cannot change the clean predictions (a retrained arm reproduced P3 with maximum difference 0.0).

The primary family is **not** changed.

1. **Common random numbers.** For each (fold, draw) one uniform matrix *u* is drawn, and a feature group is degraded where *u* < rate. Masks are therefore nested across rates, identical across states at the same rate, and identical for every model and seed. Partial-rate curves are smooth, and state contrasts at the same rate are paired. The per-draw SD is recorded.
2. **Added secondary contrasts (exploratory):** attention_relmask − attention_maskaug at 50% joint degradation, in each state. At 100% every flag is 0, so the reliability mask has nothing to condition on and the primary contrasts test its *fallback*. At 50%, conditioning on which features are available actually matters.
3. **"Non-inferior to image-only"** labels apply only to balanced accuracy and macro-F1. They are descriptive and have low power (df = 4).
4. **Decisions** are issued only for the pre-registered seed set {0, 1, 2}. The P3 reproduction check also works for seed-subset runs.
5. **Interpretation caveats, recorded before the results:**
   - **The "unknown" state measures more than lost information.** Naturally unknown records in the development pool are almost all benign:
     - sex = "unknown": 39 nv, 8 bkl;
     - site = "unknown": 157 nv, 18 bkl, 6 mel, 5 bcc.

     Models trained without the reliability mask can learn "unknown ⇒ benign". So degrading to "unknown" also tests a learned label shortcut. Per-class recall shifts (especially mel and nv) are reported to separate the two.
   - **The "unseen" state feeds a never-trained input.** For non-reliability-masked models, the `__UNSEEN__` one-hot columns never occur in training (not even with augmentation), so their weights stay at initialisation. A relmask win under "unseen" is a valid statement about the deployed pipeline. However, a hand-coded rule mapping unseen to missing might give similar protection; this was not tested.
   - **At 100% degradation** the primary contrasts compare reliability *fallback* behaviour, not conditioning. That is what the partial-rate contrasts (item 2) are for.
6. **Disclosure.** Before this amendment I saw two kinds of preliminary output:
   - The reviewers retrained arms on seed 0 to check correctness. Their reports included fold-0 and seed-0 estimates for attention_maskaug and attention_relmask, e.g. attention_maskaug balanced accuracy at 100%: missing 0.593, unknown 0.525, unseen 0.588.
   - A seed-0 smoke run of `concat`.

   The primary comparisons and decision rule were already fixed in `7a67f5e`. This amendment changes only documentation, mask seeding (common random numbers) and the added exploratory contrasts, none of which alter the primary contrasts' definitions.


## P4 — Robustness: results (`runs/p4_robustness/`, commit `06e53c1`)

All 120 runs (8 arms × 5 folds × 3 seeds) ran at clean commit `06e53c1`, with no warnings (console log: `runs/console_logs/p4_run.log`). **Every arm reproduces its P3 clean predictions exactly** (maximum probability difference 0.0 for all 8 arms). Each run was evaluated on 19 degradation conditions. Development-pool CV only; the test split is untouched. The image-only reference is P3 `fusion_image`: clean balanced accuracy 0.624, macro-F1 0.590.

### Primary comparisons (H2; pre-registered rule; Holm across the 3 states within each metric)

Each cell is the mean difference with its 95% CI (corrected SE, df = 4, not adjusted for multiplicity) and the Holm-adjusted p.

| Comparison at 100% joint degradation | Balanced accuracy | Macro-F1 | Decision |
|---|---|---|---|
| attention_relmask − attention_maskaug, missing | -0.004 [-0.069, +0.060], Holm p = 1.00 | +0.005 [-0.040, +0.049], Holm p = 1.00 | **inconclusive** |
| attention_relmask − attention_maskaug, unknown | +0.034 [-0.044, +0.112], Holm p = 0.87 | +0.008 [-0.054, +0.070], Holm p = 1.00 | **inconclusive** |
| attention_relmask − attention_maskaug, unseen | -0.007 [-0.069, +0.055], Holm p = 1.00 | +0.004 [-0.037, +0.045], Holm p = 1.00 | **inconclusive** |

### Degradation curves: balanced accuracy (mean over 15 runs; joint MCAR degradation of age, sex and site)

| Arm | Clean | missing 25 / 50 / 75 / 100% | unknown 25 / 50 / 75 / 100% | unseen 25 / 50 / 75 / 100% |
|---|---|---|---|---|
| concat | 0.645 | 0.635 / 0.625 / 0.615 / 0.604 | 0.613 / 0.583 / 0.548 / 0.508 | 0.635 / 0.626 / 0.616 / 0.606 |
| gated | 0.631 | 0.627 / 0.623 / 0.620 / 0.614 | 0.620 / 0.608 / 0.594 / 0.576 | 0.626 / 0.622 / 0.619 / 0.613 |
| attention | 0.631 | 0.624 / 0.618 / 0.616 / 0.611 | 0.608 / 0.586 / 0.563 / 0.537 | 0.626 / 0.622 / 0.620 / 0.616 |
| concat_maskaug | 0.641 | 0.637 / 0.632 / 0.631 / 0.625 | 0.620 / 0.603 / 0.584 / 0.562 | 0.636 / 0.630 / 0.628 / 0.624 |
| gated_maskaug | 0.636 | 0.631 / 0.628 / 0.626 / 0.626 | 0.624 / 0.613 / 0.603 / 0.593 | 0.631 / 0.628 / 0.625 / 0.624 |
| attention_maskaug | 0.630 | 0.626 / 0.624 / 0.622 / 0.619 | 0.618 / 0.606 / 0.594 / 0.581 | 0.628 / 0.625 / 0.624 / 0.622 |
| attention_relmask | 0.635 | 0.633 / 0.629 / 0.624 / 0.615 | 0.633 / 0.629 / 0.624 / 0.615 | 0.633 / 0.629 / 0.624 / 0.615 |
| gated_relmask | 0.629 | 0.629 / 0.626 / 0.624 / 0.621 | 0.629 / 0.626 / 0.624 / 0.621 | 0.629 / 0.626 / 0.624 / 0.621 |

Macro-F1 at 100% joint degradation:

| Arm | Clean | missing 100% | unknown 100% | unseen 100% |
|---|---|---|---|---|
| concat | 0.614 | 0.576 | 0.528 | 0.575 |
| gated | 0.600 | 0.579 | 0.576 | 0.577 |
| attention | 0.602 | 0.564 | 0.538 | 0.563 |
| concat_maskaug | 0.607 | 0.582 | 0.575 | 0.584 |
| gated_maskaug | 0.609 | 0.590 | 0.587 | 0.589 |
| attention_maskaug | 0.592 | 0.570 | 0.567 | 0.571 |
| attention_relmask | 0.599 | 0.575 | 0.575 | 0.575 |
| gated_relmask | 0.597 | 0.585 | 0.585 | 0.585 |

### Graceful degradation: each arm at 100% minus image-only (clean), balanced accuracy

Each cell is the mean difference with its 95% CI. "NI" means non-inferior on both balanced accuracy and macro-F1 (CI lower bound > −0.02); "NI bal only" means balanced accuracy only. These labels are descriptive and low-power.

| Arm at 100% minus fusion_image (clean) | missing | unknown | unseen |
|---|---|---|---|
| concat | -0.020 [-0.037, -0.003] | -0.116 [-0.193, -0.040] | -0.018 [-0.033, -0.002] |
| gated | -0.010 [-0.041, +0.021] | -0.048 [-0.087, -0.009] | -0.012 [-0.044, +0.021] |
| attention | -0.013 [-0.052, +0.025] | -0.087 [-0.190, +0.016] | -0.009 [-0.048, +0.030] |
| concat_maskaug | +0.001 [-0.018, +0.020] NI bal only | -0.062 [-0.110, -0.014] | -0.000 [-0.019, +0.018] NI bal only |
| gated_maskaug | +0.002 [-0.017, +0.021] NI | -0.032 [-0.074, +0.011] | -0.000 [-0.017, +0.016] NI |
| attention_maskaug | -0.005 [-0.058, +0.048] | -0.043 [-0.118, +0.031] | -0.002 [-0.049, +0.045] |
| attention_relmask | -0.009 [-0.045, +0.027] | -0.009 [-0.045, +0.027] | -0.009 [-0.045, +0.027] |
| gated_relmask | -0.003 [-0.012, +0.007] NI | -0.003 [-0.012, +0.007] NI | -0.003 [-0.012, +0.007] NI |

### Per-class recall at 100% joint degradation (mean over 15 runs)

| Arm | mel recall: clean / missing / unknown / unseen | nv recall: clean / missing / unknown / unseen | akiec recall: clean / missing / unknown / unseen |
|---|---|---|---|
| concat | 0.58 / 0.55 / 0.23 / 0.56 | 0.85 / 0.84 / 0.94 / 0.83 | 0.53 / 0.45 / 0.26 / 0.46 |
| gated | 0.56 / 0.56 / 0.38 / 0.55 | 0.86 / 0.84 / 0.91 / 0.84 | 0.50 / 0.44 / 0.35 / 0.43 |
| attention | 0.57 / 0.58 / 0.31 / 0.58 | 0.85 / 0.80 / 0.90 / 0.79 | 0.49 / 0.45 / 0.31 / 0.49 |
| concat_maskaug | 0.57 / 0.57 / 0.30 / 0.57 | 0.86 / 0.82 / 0.92 / 0.83 | 0.52 / 0.50 / 0.32 / 0.51 |
| gated_maskaug | 0.60 / 0.59 / 0.44 / 0.57 | 0.85 / 0.83 / 0.89 / 0.83 | 0.51 / 0.48 / 0.39 / 0.47 |
| attention_maskaug | 0.59 / 0.58 / 0.39 / 0.59 | 0.83 / 0.79 / 0.87 / 0.79 | 0.51 / 0.52 / 0.39 / 0.52 |
| attention_relmask | 0.55 / 0.50 / 0.50 / 0.50 | 0.84 / 0.84 / 0.84 / 0.84 | 0.53 / 0.51 / 0.51 / 0.51 |
| gated_relmask | 0.58 / 0.55 / 0.55 / 0.55 | 0.85 / 0.84 / 0.84 / 0.84 | 0.51 / 0.48 / 0.48 / 0.48 |

### Single-feature degradation at 100% (balanced accuracy)

| Arm | age 100% | sex 100%: missing / unknown / unseen | site 100%: missing / unknown / unseen |
|---|---|---|---|
| concat | 0.632 | 0.645 / 0.633 / 0.646 | 0.617 / 0.559 / 0.619 |
| gated | 0.621 | 0.630 / 0.620 / 0.627 | 0.626 / 0.615 / 0.628 |
| attention | 0.620 | 0.632 / 0.616 / 0.633 | 0.613 / 0.572 / 0.620 |
| concat_maskaug | 0.635 | 0.643 / 0.628 / 0.643 | 0.633 / 0.589 / 0.627 |
| gated_maskaug | 0.631 | 0.631 / 0.621 / 0.631 | 0.628 / 0.612 / 0.630 |
| attention_maskaug | 0.627 | 0.629 / 0.616 / 0.632 | 0.624 / 0.604 / 0.624 |
| attention_relmask | 0.632 | 0.634 / 0.634 / 0.634 | 0.630 / 0.630 / 0.630 |
| gated_relmask | 0.628 | 0.633 / 0.633 / 0.633 | 0.627 / 0.627 / 0.627 |

### Other secondary contrasts (exploratory, uncorrected)

| Contrast | Balanced accuracy | Macro-F1 | Folds > 0 (bal / F1) |
|---|---|---|---|
| gated_relmask@joint100_missing − gated_maskaug@joint100_missing | -0.004 [-0.018, +0.009], p = 0.40 | -0.005 [-0.016, +0.006], p = 0.28 | 1 / 1 |
| gated_relmask@joint100_unknown − gated_maskaug@joint100_unknown | +0.029 [-0.012, +0.070], p = 0.12 | -0.002 [-0.029, +0.025], p = 0.85 | 5 / 1 |
| gated_relmask@joint100_unseen − gated_maskaug@joint100_unseen | -0.002 [-0.015, +0.011], p = 0.65 | -0.004 [-0.018, +0.010], p = 0.45 | 2 / 1 |
| attention_relmask@joint50_missing − attention_maskaug@joint50_missing | +0.005 [-0.043, +0.053], p = 0.77 | +0.008 [-0.031, +0.046], p = 0.60 | 3 / 3 |
| attention_relmask@joint50_unknown − attention_maskaug@joint50_unknown | +0.023 [-0.036, +0.083], p = 0.34 | +0.008 [-0.043, +0.058], p = 0.70 | 3 / 3 |
| attention_relmask@joint50_unseen − attention_maskaug@joint50_unseen | +0.004 [-0.042, +0.050], p = 0.83 | +0.008 [-0.027, +0.043], p = 0.57 | 3 / 3 |

### What can and cannot be concluded

1. **H2 (reliability conditioning helps beyond masking augmentation) is not confirmed.** All three pre-registered primary comparisons are "inconclusive". At 100% degradation every flag is 0, so these contrasts test the reliability mask's *fallback*, not conditioning (amendment items 2 and 5). Conditioning was probed only by the exploratory 50% contrasts.
   - The point estimates are −0.004 (missing), +0.034 (unknown) and −0.007 (unseen) balanced accuracy.
   - The CIs are very wide, about ±0.06 to ±0.08, because the attention arms vary a lot across folds once metadata is degraded. Even large differences can be neither confirmed nor excluded.
   - The exploratory 50% attention contrasts are also inconclusive.
   - The exploratory gated pair is more precise. Under missing and unseen, its 95% CIs lie within ±0.02 on both balanced accuracy and macro-F1, i.e. descriptively "equivalent" by the P3 rule (uncorrected). Under unknown it is inconclusive (+0.029 [−0.012, +0.070]).
2. **The main robustness finding is a failure mode, not an accuracy gain** (descriptive and exploratory).
   - **The failure.** Every model that does not exclude unreliable inputs degrades most when metadata arrives as **"unknown"**. For the three arms trained without augmentation (concat, gated, attention), at 100%:
     - Balanced accuracy falls by 5.5 (gated) to 13.7 (concat) points below clean.
     - **Melanoma recall drops** from 0.56–0.58 to 0.23–0.38, while nv recall rises to 0.90–0.94.
     - This is consistent with the amendment's caveat. That caveat was written before the full run, but after the seed-0 preliminary estimates disclosed in amendment item 6, which already showed an "unknown" drop.
     - Naturally "unknown" records in the development pool are almost all nv or bkl (sex: 47 of 47; site: 175 of 186).
     - Relative to "missing", the "unknown" state raises nv and bkl recall and lowers mel, akiec, bcc and df recall in all six non-relmask arms; vasc is mixed.
     - This fits a learned "unknown ⇒ nv/bkl" association, though the mechanism was not tested directly.
     - For concat and attention, localisation carries most of the effect (concat: site "unknown" 0.559 against site "missing" 0.617).
     - For gated, no single feature dominates: site "unknown" alone costs 1.6 of its 5.5-point joint drop, sex "unknown" 1.1 and age 1.0.
   - **Masking augmentation only softens it.** It trains only on `__MISSING__`. At 100% "unknown", the maskaug arms reach 0.562–0.593 (4.4 to 7.9 points below clean) with melanoma recall 0.30–0.44.
   - **Reliability masking removes the state-specific drop by construction.** Unknown, missing and unseen are all flag 0 and excluded, so each relmask arm behaves identically in every state.
   - **It does not avoid the melanoma-recall cost of losing metadata.** At 100%:
     - attention_relmask's melanoma recall is 0.50 (clean 0.55; image-only 0.58). That is the lowest of any arm under missing or unseen; the other arms are at 0.55–0.59.
     - gated_relmask's melanoma recall is 0.55 (clean 0.58).
   - **The pre-registered test does not confirm a difference in this state.**
     - The pre-registered attention contrast gives +0.034 [−0.044, +0.112] (Holm p = 0.87), positive in 4 of 5 folds.
     - The exploratory gated pair gives +0.029 [−0.012, +0.070] (uncorrected p = 0.12), positive in 5 of 5 folds.
     - Neither shows the advantage on macro-F1: attention +0.008 [−0.054, +0.070]; gated −0.002 [−0.029, +0.025].
   - **Practical implication** (exploratory): if this kind of fusion model were deployed and an intake system recorded "unknown" instead of leaving a field blank, melanoma sensitivity could fall sharply. That is the clinically worst direction. Unreliable metadata should be excluded (reliability masking) or recoded as missing before inference.
3. **Graceful degradation (H3)** (descriptive and exploratory):
   - **gated_relmask** stays within about 0.3 points of the image-only model at 100% degradation in every state: −0.003 [−0.012, +0.007], labelled non-inferior on both metrics. This is expected from its exact image-only fallback.
   - **gated_maskaug** is non-inferior for missing and unseen, but not for unknown.
   - **attention_relmask** loses 0.009 [−0.045, +0.027], with a CI too wide to label.
   - **Without augmentation, concat with all metadata missing scored below image-only in all 5 folds:**
     - balanced accuracy −0.020 [−0.037, −0.003] (uncorrected p = 0.03; exploratory);
     - macro-F1 −0.015 [−0.031, +0.002].

     A fusion model trained without masking augmentation, whose `__MISSING__` sex and site inputs are therefore untrained, can do slightly worse than image-only when metadata is absent.
4. **Missing and unseen states cause mild, similar degradation for every model**, about 0.8 to 4.1 points below clean at 100%.
   - Unseen behaves like missing even for models whose `__UNSEEN__` input was never trained.
   - No detectable advantage of reliability masking over masking augmentation in these states.
5. **Age and sex matter little individually.** Degrading either alone changes balanced accuracy by at most about 1.5 points.

### Caveats

- The degradation is synthetic MCAR. Real-world missingness may depend on the patient or the site (missing not at random).
- Injecting "unknown" into every class is a worst-case stress test of a dataset-specific shortcut, not an estimate of real-world frequency.
- Everything except the three primary comparisons is exploratory and uncorrected, with many tests.
- Development-pool CV only; lesion-grouped, not patient-grouped.

### Status after P4

- **H2:** not confirmed; inconclusive in all three pre-registered states. At 100% degradation these contrasts test the fallback, not conditioning, and the exploratory 50% conditioning contrasts are also inconclusive.
- **Robustness:** reliability masking gives predictable, state-invariant behaviour and prevents the "unknown"-state collapse seen in every other model. That comes at the cost of lower melanoma recall for attention_relmask (0.50, against 0.58 for image-only). gated_relmask degrades to image-only performance at 100% missing metadata. These are descriptive findings, not confirmatory tests.
- **Still to run:** the single, final test-set evaluation (P5).


## P5 — Final held-out test results (`runs/p5_test/attempt_1/`)

### Run record

- **Single execution.** `python scripts/run_test.py` ran once (2026-11-29, 08:33–09:14) at commit `fd6c3e9`, tagged `p5-approved`, following `docs/p5_test_protocol.md`. `attempt_1` is the only attempt. The raw record was committed unchanged (`b5ec96d`) before this write-up.
- **Before any test file was parsed:**
  - All **180/180** cross-validation members passed the integrity gate. Each reproduced its development predictions bit for bit, and the degraded arms reproduced their P4 metrics.
  - All 7 test-file hashes were verified.
- **Prediction lock.** Test predictions were made without labels and locked: 12 files, 696 arrays, manifest SHA-256 `231c7046…`. Only then were the labels read for scoring.
- **Scoring:** 2,008 images, 1,494 lesions, lesion-grouped paired bootstrap with B = 5,000.
- **Final models:** cross-validation ensembles, each the average of the 15 development members (5 folds × 3 seeds).

### Pre-registered decisions (families A, B and C; Holm within family per primary metric; intersection–union rule; SESOI 0.02)

Each cell is the paired difference between ensembles, with its 95% percentile CI and Holm-adjusted p. The fold-level column counts how many of the 5 seed-averaged fold-level differences between individual members have the same sign as the ensemble difference.

| Family | Comparison (ensembles) | Balanced accuracy | Macro-F1 | Fold-level member differences with the same sign (bal / F1) | **Decision** |
|---|---|---|---|---|---|
| A | dinov2/attention - dinov2/fusion_image | -0.000 [-0.024, +0.023], Holm p = 0.957 | +0.022 [-0.004, +0.048], Holm p = 0.180 | 2/5 / 3/5 | **inconclusive** |
| A | dinov2/attention - dinov2/concat | -0.016 [-0.043, +0.009], Holm p = 0.681 | +0.001 [-0.023, +0.025], Holm p = 0.938 | 3/5 / 1/5 | **inconclusive** |
| A | dinov2/concat - dinov2/fusion_image | +0.016 [-0.009, +0.045], Holm p = 0.681 | +0.021 [-0.001, +0.045], Holm p = 0.180 | 4/5 / 5/5 | **inconclusive** |
| B | dinov2/attention - resnet50/fusion_image | +0.072 [+0.020, +0.124], Holm p = 0.013 | +0.075 [+0.027, +0.123], Holm p = 0.005 | 5/5 / 5/5 | **improvement** |
| B | dinov2/attention - efficientnet_b0/fusion_image | +0.049 [-0.004, +0.105], Holm p = 0.067 | +0.065 [+0.015, +0.117], Holm p = 0.014 | 5/5 / 5/5 | **inconclusive** |
| C | dinov2/attention_relmask@joint100_missing - dinov2/attention_maskaug@joint100_missing | -0.010 [-0.026, +0.004], Holm p = 0.374 | +0.005 [-0.012, +0.023], Holm p = 1.000 | 4/5 / 2/5 | **inconclusive** |
| C | dinov2/attention_relmask@joint100_unknown - dinov2/attention_maskaug@joint100_unknown | +0.029 [+0.009, +0.051], Holm p = 0.013 | -0.009 [-0.033, +0.018], Holm p = 1.000 | 4/5 / 4/5 | **inconclusive** |
| C | dinov2/attention_relmask@joint100_unseen - dinov2/attention_maskaug@joint100_unseen | -0.010 [-0.026, +0.005], Holm p = 0.374 | +0.009 [-0.008, +0.029], Holm p = 0.891 | 4/5 / 3/5 | **inconclusive** |

### Per-arm test results (clean metadata)

- **Ensemble values are the test result.** Development scored individual members, so per the protocol only **member-level** values are compared with development.
- **Ensemble ECE** is labelled *ensemble calibration*. Averaging lowers confidence, so it is not comparable with development ECE.

| Arm | Ensemble balanced accuracy [95% CI] | Ensemble macro-F1 [95% CI] | Ensemble macro AUROC | Ensemble calibration (ECE) | Member-level test balanced accuracy (mean ± SD) | Member-level development CV balanced accuracy (mean ± SD) |
|---|---|---|---|---|---|---|
| dinov2/fusion_image | 0.685 [0.634, 0.736] | 0.656 [0.607, 0.699] | 0.958 | 0.040 | 0.660 ± 0.017 | 0.624 ± 0.031 |
| dinov2/fusion_clinical | 0.338 [0.288, 0.387] | 0.220 [0.196, 0.244] | 0.740 | 0.169 | 0.293 ± 0.049 | 0.301 ± 0.039 |
| dinov2/concat | 0.701 [0.655, 0.750] | 0.677 [0.630, 0.719] | 0.958 | 0.033 | 0.664 ± 0.019 | 0.645 ± 0.036 |
| dinov2/gated | 0.701 [0.655, 0.750] | 0.678 [0.631, 0.720] | 0.958 | 0.043 | 0.667 ± 0.023 | 0.631 ± 0.028 |
| dinov2/attention | 0.685 [0.637, 0.736] | 0.678 [0.630, 0.721] | 0.959 | 0.048 | 0.655 ± 0.015 | 0.631 ± 0.027 |
| dinov2/concat_maskaug | 0.691 [0.645, 0.740] | 0.669 [0.622, 0.712] | 0.959 | 0.032 | 0.668 ± 0.013 | 0.641 ± 0.035 |
| dinov2/gated_maskaug | 0.703 [0.657, 0.751] | 0.682 [0.636, 0.723] | 0.959 | 0.035 | 0.664 ± 0.018 | 0.636 ± 0.028 |
| dinov2/attention_maskaug | 0.704 [0.657, 0.752] | 0.678 [0.630, 0.720] | 0.958 | 0.035 | 0.661 ± 0.018 | 0.630 ± 0.025 |
| dinov2/attention_relmask | 0.701 [0.654, 0.750] | 0.677 [0.630, 0.717] | 0.956 | 0.030 | 0.661 ± 0.022 | 0.635 ± 0.032 |
| dinov2/gated_relmask | 0.692 [0.645, 0.741] | 0.663 [0.614, 0.705] | 0.958 | 0.045 | 0.665 ± 0.021 | 0.629 ± 0.033 |
| resnet50/fusion_image | 0.614 [0.566, 0.660] | 0.604 [0.555, 0.644] | 0.923 | 0.040 | 0.573 ± 0.024 | 0.530 ± 0.035 |
| efficientnet_b0/fusion_image | 0.636 [0.587, 0.680] | 0.613 [0.564, 0.653] | 0.941 | 0.045 | 0.588 ± 0.026 | 0.540 ± 0.031 |

Per-class recall of the clean ensembles:

| Arm (clean ensemble) | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| dinov2/fusion_image | 0.56 | 0.69 | 0.70 | 0.52 | 0.60 | 0.85 | 0.87 |
| dinov2/concat | 0.61 | 0.67 | 0.69 | 0.52 | 0.62 | 0.86 | 0.94 |
| dinov2/attention | 0.52 | 0.70 | 0.74 | 0.48 | 0.63 | 0.85 | 0.87 |
| resnet50/fusion_image | 0.59 | 0.60 | 0.61 | 0.32 | 0.56 | 0.84 | 0.77 |
| efficientnet_b0/fusion_image | 0.58 | 0.68 | 0.64 | 0.44 | 0.52 | 0.85 | 0.74 |

df (25 images) and vasc (31 images) are too small for per-class interpretation.

### Metadata degradation on test (ensembles; balanced accuracy and per-class recall)

| Arm (ensemble) | Clean bal / mel | 100% missing bal / mel | 100% unknown bal / mel / nv | 100% unseen bal / mel | 50% bal: missing / unknown / unseen |
|---|---|---|---|---|---|
| dinov2/concat | 0.701 / 0.62 | 0.662 / 0.60 | 0.598 / 0.27 / 0.96 | 0.658 / 0.61 | 0.681 / 0.653 / 0.681 |
| dinov2/gated | 0.701 / 0.61 | 0.671 / 0.64 | 0.641 / 0.43 / 0.93 | 0.673 / 0.64 | 0.689 / 0.674 / 0.689 |
| dinov2/attention | 0.685 / 0.63 | 0.685 / 0.65 | 0.634 / 0.30 / 0.93 | 0.693 / 0.65 | 0.683 / 0.668 / 0.687 |
| dinov2/concat_maskaug | 0.691 / 0.60 | 0.677 / 0.58 | 0.640 / 0.32 / 0.95 | 0.677 / 0.58 | 0.685 / 0.671 / 0.688 |
| dinov2/gated_maskaug | 0.703 / 0.60 | 0.686 / 0.59 | 0.658 / 0.45 / 0.92 | 0.679 / 0.59 | 0.696 / 0.682 / 0.695 |
| dinov2/attention_maskaug | 0.704 / 0.66 | 0.695 / 0.64 | 0.656 / 0.41 / 0.91 | 0.695 / 0.64 | 0.699 / 0.682 / 0.701 |
| dinov2/attention_relmask | 0.701 / 0.61 | 0.685 / 0.55 | 0.685 / 0.55 / 0.86 | 0.685 / 0.55 | 0.692 / 0.692 / 0.692 |
| dinov2/gated_relmask | 0.692 / 0.63 | 0.669 / 0.59 | 0.669 / 0.59 / 0.86 | 0.669 / 0.59 | 0.687 / 0.687 / 0.687 |

### Secondary contrasts (closed list; exploratory, uncorrected)

| Secondary contrast (exploratory, uncorrected) | Balanced accuracy | Macro-F1 | Non-inferior to image-only? |
|---|---|---|---|
| dinov2/fusion_image − resnet50/fusion_image | +0.072 [+0.024, +0.122], p = 0.003 | +0.053 [+0.006, +0.100], p = 0.026 |  |
| dinov2/fusion_image − efficientnet_b0/fusion_image | +0.049 [-0.001, +0.104], p = 0.055 | +0.043 [-0.003, +0.093], p = 0.073 |  |
| resnet50/fusion_image − efficientnet_b0/fusion_image | -0.022 [-0.072, +0.032], p = 0.426 | -0.009 [-0.058, +0.040], p = 0.712 |  |
| dinov2/gated_relmask@joint100_missing − dinov2/gated_maskaug@joint100_missing | -0.017 [-0.037, -0.001], p = 0.036 | -0.013 [-0.032, +0.003], p = 0.101 |  |
| dinov2/gated_relmask@joint100_unknown − dinov2/gated_maskaug@joint100_unknown | +0.011 [-0.004, +0.027], p = 0.180 | -0.025 [-0.047, -0.004], p = 0.022 |  |
| dinov2/gated_relmask@joint100_unseen − dinov2/gated_maskaug@joint100_unseen | -0.010 [-0.029, +0.007], p = 0.266 | -0.007 [-0.025, +0.009], p = 0.394 |  |
| dinov2/attention_relmask@joint50_missing − dinov2/attention_maskaug@joint50_missing | -0.008 [-0.021, +0.004], p = 0.214 | -0.003 [-0.017, +0.011], p = 0.669 |  |
| dinov2/attention_relmask@joint50_unknown − dinov2/attention_maskaug@joint50_unknown | +0.010 [-0.003, +0.024], p = 0.150 | -0.013 [-0.028, +0.003], p = 0.126 |  |
| dinov2/attention_relmask@joint50_unseen − dinov2/attention_maskaug@joint50_unseen | -0.009 [-0.022, +0.004], p = 0.170 | -0.002 [-0.017, +0.012], p = 0.717 |  |
| dinov2/concat@joint100_missing − dinov2/fusion_image | -0.024 [-0.044, -0.004], p = 0.020 | -0.009 [-0.032, +0.014], p = 0.456 | no |
| dinov2/concat@joint100_unknown − dinov2/fusion_image | -0.087 [-0.115, -0.062], p < 0.001 | -0.013 [-0.048, +0.020], p = 0.402 | no |
| dinov2/concat@joint100_unseen − dinov2/fusion_image | -0.027 [-0.048, -0.007], p = 0.005 | -0.018 [-0.041, +0.005], p = 0.125 | no |
| dinov2/gated@joint100_missing − dinov2/fusion_image | -0.014 [-0.027, -0.002], p = 0.027 | -0.009 [-0.025, +0.007], p = 0.274 | no |
| dinov2/gated@joint100_unknown − dinov2/fusion_image | -0.044 [-0.065, -0.025], p < 0.001 | -0.002 [-0.026, +0.022], p = 0.897 | no |
| dinov2/gated@joint100_unseen − dinov2/fusion_image | -0.013 [-0.026, +0.000], p = 0.052 | -0.008 [-0.025, +0.009], p = 0.380 | no |
| dinov2/attention@joint100_missing − dinov2/fusion_image | +0.000 [-0.032, +0.035], p = 0.965 | -0.008 [-0.035, +0.021], p = 0.559 | no |
| dinov2/attention@joint100_unknown − dinov2/fusion_image | -0.051 [-0.079, -0.021], p = 0.002 | +0.006 [-0.025, +0.038], p = 0.725 | no |
| dinov2/attention@joint100_unseen − dinov2/fusion_image | +0.008 [-0.021, +0.040], p = 0.700 | -0.007 [-0.032, +0.022], p = 0.619 | no |
| dinov2/concat_maskaug@joint100_missing − dinov2/fusion_image | -0.008 [-0.021, +0.006], p = 0.252 | -0.009 [-0.024, +0.007], p = 0.258 | no |
| dinov2/concat_maskaug@joint100_unknown − dinov2/fusion_image | -0.046 [-0.069, -0.024], p < 0.001 | +0.016 [-0.013, +0.046], p = 0.277 | macro-F1 only |
| dinov2/concat_maskaug@joint100_unseen − dinov2/fusion_image | -0.008 [-0.021, +0.007], p = 0.290 | -0.007 [-0.022, +0.010], p = 0.410 | no |
| dinov2/gated_maskaug@joint100_missing − dinov2/fusion_image | +0.001 [-0.014, +0.017], p = 0.933 | -0.000 [-0.016, +0.017], p = 0.979 | yes (both) |
| dinov2/gated_maskaug@joint100_unknown − dinov2/fusion_image | -0.027 [-0.047, -0.010], p = 0.001 | +0.012 [-0.012, +0.034], p = 0.327 | macro-F1 only |
| dinov2/gated_maskaug@joint100_unseen − dinov2/fusion_image | -0.007 [-0.021, +0.009], p = 0.395 | -0.006 [-0.022, +0.010], p = 0.464 | no |
| dinov2/attention_maskaug@joint100_missing − dinov2/fusion_image | +0.009 [-0.007, +0.027], p = 0.258 | -0.002 [-0.016, +0.014], p = 0.826 | yes (both) |
| dinov2/attention_maskaug@joint100_unknown − dinov2/fusion_image | -0.029 [-0.049, -0.012], p = 0.002 | +0.012 [-0.012, +0.033], p = 0.311 | macro-F1 only |
| dinov2/attention_maskaug@joint100_unseen − dinov2/fusion_image | +0.009 [-0.007, +0.027], p = 0.264 | -0.006 [-0.023, +0.010], p = 0.456 | balanced accuracy only |
| dinov2/attention_relmask@joint100_missing − dinov2/fusion_image | -0.001 [-0.014, +0.014], p = 0.927 | +0.003 [-0.014, +0.021], p = 0.743 | yes (both) |
| dinov2/attention_relmask@joint100_unknown − dinov2/fusion_image | -0.001 [-0.014, +0.014], p = 0.927 | +0.003 [-0.014, +0.021], p = 0.743 | yes (both) |
| dinov2/attention_relmask@joint100_unseen − dinov2/fusion_image | -0.001 [-0.014, +0.014], p = 0.927 | +0.003 [-0.014, +0.021], p = 0.743 | yes (both) |
| dinov2/gated_relmask@joint100_missing − dinov2/fusion_image | -0.016 [-0.034, -0.000], p = 0.049 | -0.014 [-0.033, +0.005], p = 0.155 | no |
| dinov2/gated_relmask@joint100_unknown − dinov2/fusion_image | -0.016 [-0.034, -0.000], p = 0.049 | -0.014 [-0.033, +0.005], p = 0.155 | no |
| dinov2/gated_relmask@joint100_unseen − dinov2/fusion_image | -0.016 [-0.034, -0.000], p = 0.049 | -0.014 [-0.033, +0.005], p = 0.155 | no |

### What the test shows

Test-versus-development statements below use **member-level** values (§3 of the protocol): the mean of the 5 seed-averaged fold-level differences between individual members. Ensemble values are the test result, but ensembling helps arms unevenly (+2.3 to +4.8 points of balanced accuracy), so they are not compared with development.

1. **H1 (attention fusion improves over image-only and over concatenation): not supported on the held-out test, consistent with development.**
   - All three family-A decisions are "inconclusive".
   - attention − image-only (ensembles): balanced accuracy −0.000 [−0.024, +0.023]; macro-F1 +0.022 [−0.004, +0.048].
   - At member level the difference is essentially zero on both metrics (−0.005 and +0.000). The ensemble macro-F1 lean comes from ensembling, not from attention.
   - attention − concat: −0.016 [−0.043, +0.009] balanced accuracy and +0.001 macro-F1 (ensembles); −0.009 and −0.007 at member level.
   - **Concatenation versus image-only.** Concat again points above image-only, but at member level the lean is small: +0.005 balanced accuracy (4 of 5 fold-level differences positive) and +0.007 macro-F1 (5 of 5), against +0.021 and +0.023 in development. The ensemble differences (+0.016 and +0.021, not significant after correction) are larger because concat gains more from ensembling (+3.7 against +2.6 points).
2. **Objective 6 (the proposed system against the CNN baselines): partly replicated.**
   - **Against ResNet-50: "improvement",** as in development. Ensembles: +0.072 [+0.020, +0.124] balanced accuracy and +0.075 [+0.027, +0.123] macro-F1, Holm p ≤ 0.013. Member level: +0.082 and +0.085, with all 5 fold-level differences positive.
   - **Against EfficientNet-B0: "inconclusive" on test, where development said "improvement".**
     - Macro-F1 is significant: +0.065 [+0.015, +0.117], Holm p = 0.014.
     - Balanced accuracy is not: +0.049 [−0.004, +0.105], Holm p = 0.067. The rule requires both, even though all 5 fold-level member differences are positive on both metrics.
     - *Diagnosis (§10).* At member level the gap is +0.068 balanced accuracy and +0.076 macro-F1 on test, against +0.090 and +0.085 in development. So the gap is smaller on this test sample, and the CNN members gain more from test than attention does (§6 below). Ensembling narrows the balanced-accuracy gap further (EfficientNet-B0 gains +4.8 points from ensembling, attention +3.0).
     - Both verdicts are reported. Neither should be dropped.
   - As in development, the gain is mainly the backbone (secondary):
     - DINOv2 image-only − ResNet-50 image-only: +0.072 [+0.024, +0.122];
     - DINOv2 image-only − EfficientNet-B0 image-only: +0.049 [−0.001, +0.104];
     - attention − image-only on DINOv2 (the fusion term): essentially zero (see item 1).
3. **H2 (reliability conditioning beyond masking augmentation): not confirmed; all three family-C decisions are "inconclusive".**
   - Under *unknown*, balanced accuracy favours the reliability mask: +0.029 [+0.009, +0.051], Holm p = 0.013. Macro-F1 does not agree (−0.009 [−0.033, +0.018], Holm p = 1.000), so under the intersection–union rule the decision is "inconclusive".
   - In development neither metric was significant (balanced accuracy +0.034, Holm p = 0.87; macro-F1 +0.008).
   - Under missing and unseen the differences are about −0.010, with CIs including 0.
4. **The "unknown ⇒ nv/bkl" failure mode found in P4 replicates on held-out data** (descriptive; synthetic 100% stress test).
   - With every field set to "unknown", plain concatenation falls from 0.701 to 0.598 balanced accuracy. **Melanoma recall falls from 0.62 to 0.27**, while nv recall rises to 0.96.
   - Attention falls from 0.685 to 0.634, with melanoma recall 0.63 → 0.30.
   - Masking augmentation only softens it: melanoma recall 0.32–0.45.
   - **The reliability-masked models avoid the state-specific drop by construction.** Both are state-invariant. attention_relmask stays at 0.685 in every state and is descriptively non-inferior to image-only on both metrics at 100% degradation (ensembles: −0.001 [−0.014, +0.014]).
   - **But reliability masking does not avoid the melanoma cost of losing metadata.** As in P4, attention_relmask has the lowest melanoma recall of any arm under missing or unseen: 0.55 [0.47, 0.63], against 0.58–0.65 for the other arms and 0.60 for image-only on clean data. The CIs overlap.
5. **Non-inferiority labels change between development and test in both directions,** but the labels are not like-for-like. The test labels come from ensemble bootstrap CIs; the development labels came from cross-validation CIs.
   - **gated_relmask:** non-inferior in development; not on test (ensembles −0.016 [−0.034, −0.000]).
   - **attention_relmask:** too wide to label in development; non-inferior on test.
   - **Masking-augmented arms:** several labels also change, e.g. gated_maskaug at 100% unseen (non-inferior on both → not) and attention_maskaug at 100% missing (not → non-inferior on both).
   - **At member level, the like-for-like comparison, both relmask arms behave as in development:**
     - gated_relmask − image-only: −0.002 balanced accuracy and −0.006 macro-F1 (development −0.003 and −0.006);
     - attention_relmask − image-only: −0.013 and −0.018 (development −0.009 and −0.016).

     Per §10, the label changes reflect the ensembles, which gain unequally from averaging, not a change in member behaviour.
   - **Replicated:** plain concatenation with all metadata missing is below image-only again (ensembles −0.024 [−0.044, −0.004]).
6. **Absolute level.**
   - Individual members of every image-based arm score higher balanced accuracy on test than in development CV, from +1.9 points (concat) to +4.7 (EfficientNet-B0). The metadata-only arm is slightly lower (−0.8).
   - The shift is not specific to the proposed model, but it is largest for the CNN baselines (ResNet-50 +4.3, EfficientNet-B0 +4.7) and smaller for attention (+2.5). That narrows the family-B member-level gaps (attention − EfficientNet-B0: +0.090 → +0.068; attention − ResNet-50: +0.100 → +0.082). Its cause is not established.
   - Ensembling adds a further 2.3–4.8 points.
   - The best clean ensembles reach about 0.70 balanced accuracy and 0.68 macro-F1 (macro AUROC about 0.96).

### Final status of the research questions

| Question | Development (5-fold CV) | Held-out test | Overall |
|---|---|---|---|
| H1: attention fusion beats image-only and concatenation (DINOv2 fixed) | inconclusive (all 3) | inconclusive (all 3) | **Not supported.** At member level, attention − image-only is essentially zero on test. |
| Objective 6: proposed system vs ResNet-50 / EfficientNet-B0 (frozen) | improvement / improvement | improvement / inconclusive | **Partly supported.** The gain comes mainly from the DINOv2 backbone. The EfficientNet-B0 gap is smaller on test (member level +0.068 against +0.090). |
| H2: reliability conditioning beyond masking augmentation | inconclusive (all 3) | inconclusive (all 3) | **Not confirmed.** |
| Robustness to "unknown" metadata (descriptive, exploratory; synthetic 100% stress test) | shortcut found | shortcut replicated | Every fusion model without reliability masking, including the masking-augmented ones, loses melanoma recall under "unknown" (0.27–0.45, against 0.60–0.66 clean). Reliability masking avoids this state-specific drop by construction, but at a melanoma-recall cost (attention_relmask 0.55 against image-only 0.60). If such a model were used, "unknown" fields should be excluded or recoded as missing before inference. |

### Scope

- Frozen feature extractors, CPU only.
- Lesion-grouped, not patient-grouped, splits.
- A single held-out test split from HAM10000 (same distribution; not external validation).
- Synthetic MCAR metadata degradation.
- Test verdicts describe these fixed ensembles, not the training procedure in general.

## P6 — Explainability: pre-registered plan (written before the full P6 run)

**Question.** Synopsis Objective 5: explain the proposed model's predictions, and check whether the explanations are faithful to the model. Everything in P6 is descriptive; no hypothesis decision depends on it.

**Data.** Development pool only (8,005 images). The test set was used once in P5 and is not read here. Every explanation is out-of-fold: an image is explained by a member that neither trained nor selected on the image's fold.

**Model.** The proposed model, DINOv2 attention fusion (`runs/p3_fusion/attention`). Its 15 members (5 folds × seeds 0, 1, 2) are retrained with the P3 code and configuration (`scripts/run_xai.py`). Each must reproduce its saved P3 out-of-fold probabilities bit for bit (maximum absolute difference 0.0), or the run stops.

**1. Exact grouped Shapley values** (`src/explain/xai.py`)
- **Players** (4):
  - image: the whole scaled DINOv2 CLS embedding;
  - age: age_scaled + age_reliable;
  - sex: the sex one-hots + sex_reliable;
  - site: the localization one-hots + localization_reliable.
- **Value function (interventional).** For a coalition S, the features of players in S come from the explained image and the rest from each of 50 background rows. The class probabilities are averaged over the background.
  - All 16 coalitions are evaluated, so the values are exact, not sampled. They are the quantity KernelSHAP estimates with the same background.
  - Efficiency holds: the 4 values sum to f(x) minus the mean background prediction (unit-tested in `tests/test_xai.py`).
- **Background.** 50 rows drawn without replacement from the member's training folds (seed (101, fold)). A second, independent background (seed (202, fold)) is used for the seed-0 members only, to measure background sensitivity.
- **Explained outputs:**
  - *Summary:* the probability of the class the member predicts. Reported as mean |φ| and share of total |φ| per player, overall and by true class, for each seed.
  - *Stability:* the probability of the true class. Per image, the Spearman correlation of the 4 |φ| values and agreement of the top player. Compared between seeds (0–1, 0–2, 1–2) and between the two backgrounds (seed 0).
  - *Shortcut probe* (follows up the P4 finding): φ_site and φ_sex for the nv probability, for records whose site (or sex) is recorded "unknown" against known. Lesion-grouped bootstrap 95% CIs.
- **Attention weights.** The P3 mean attention weights are reported next to the Shapley shares. P3 already showed that attention weights are not importance.

**2. Images: EigenCAM, occlusion and faithfulness**
- **Sample.** 49 development images, 7 per true class, drawn with seed 2026 (49 different lesions). Each is explained by the seed-0 member of its fold, for the class that member predicts (the *target*).
- **Pipeline.** Pixels → DINOv2 (frozen, pinned revision) → the member's scaler → FusionNet, with the image's own metadata. Checked against the stored values: the recomputed CLS against the cached embedding, and the recomputed probabilities against the saved P3 probabilities. Maximum differences are reported.
- **EigenCAM.** The first principal component of the 256 last-layer patch tokens (16 × 16 map). Its sign is fixed so it correlates positively with token norm, and it is min–max scaled.
  - It never uses the trained head. It is therefore **class-agnostic and backbone-level**: the same map for every class and every member.
  - It is reported because the synopsis lists it, not as an explanation of the diagnosis.
- **Occlusion (class-specific).** Each block of an 8 × 8 grid (28 × 28 px = 2 × 2 DINOv2 patches) is set to 0 in normalised space (the ImageNet mean colour), one at a time. Attribution = the drop in the target probability.
- **Faithfulness: deletion and insertion curves** (Petsiuk et al., RISE, 2018).
  - Blocks are removed (deletion, starting from the full image) or revealed (insertion, starting from the fully occluded image) in the order given by a map.
  - 8 blocks per step give 9 points. The area under the target-probability curve is computed with the trapezoid rule.
  - Orderings: occlusion; EigenCAM (block means); and one seeded random permutation per image.
  - Lower deletion AUC and higher insertion AUC are better.
  - **Labels (descriptive).** Each method is compared with random on each curve, using the lesion-grouped bootstrap 95% CI of the mean paired difference:
    - "better than random" when the CI excludes 0 in the favourable direction;
    - "worse than random" when it excludes 0 in the other direction;
    - "not distinguishable from random" otherwise.
- **Randomisation sanity check** (Adebayo et al., 2018).
  - The occlusion map is recomputed with an untrained FusionNet head of the same architecture (torch seed 12345), for the same target class. The backbone, scaler and inputs are unchanged.
  - The trained-head and random-head maps are compared per image with the Spearman correlation.
  - Pre-set label: occlusion "passes" if the 95% CI upper bound of the mean correlation is below 0.5. This threshold is a judgement set before the run, not a standard.
  - EigenCAM cannot pass this check: it does not depend on the head, so its map is unchanged by construction. This is why it is labelled backbone-level.
- **Agreement.** The per-image Spearman correlation between the EigenCAM (block means) and occlusion maps, with a CI.
- **Figures.** For the first sampled image of each class: the 224 crop, the EigenCAM overlay and the positive-occlusion overlay.

**Interpretation caveats, recorded before the results:**
- **Circularity.** Occlusion attributions and the deletion/insertion curves use the same perturbation (block → mean colour). Occlusion therefore starts with an advantage on these curves.
  - Beating random shows that the map is consistent with the model under this perturbation. It does not show that the map is "correct".
  - EigenCAM has no such advantage.
- **Off-distribution inputs.** The model never saw grey blocks, nor an image paired with another patient's metadata (as in the Shapley evaluations).
  - Interventional Shapley values describe the model, not the data-generating process.
  - Correlated players (e.g. image and site) are separated artificially.
- **Choices.** Shapley values depend on the player grouping and the background. Both are fixed above, and background sensitivity is measured.
- **Sample size.** 49 images are enough to compare methods on average, not to characterise every class. Per-class image results are anecdotal, and the 7 figures are illustrations, not evidence.
- **Not clinical validation.** No dermatologist assessed the maps. Whether they highlight clinically relevant regions is not evaluated.

**Expectations, stated before the run** (based on P3, P4 and the smoke run below):
- the integrity gate passes;
- the image player dominates the Shapley values;
- site "unknown" pushes the nv probability up;
- EigenCAM is close to random on the faithfulness curves.

**Outputs.** `runs/p6_xai/`: results.json, shapley_values.npz, image_explanations.csv, image_maps.npz and figures/. The runner refuses to overwrite. The raw outputs are committed before the write-up.

**Transparency note.** A smoke run of this code was seen before this plan was written: seeds 0 and 1, 1 image per class, temporary folder, not kept.
- The Shapley computation is deterministic, so the full run will reproduce the smoke values for seeds 0 and 1 exactly. Only seed 2 is new.
- 1 of the 7 smoke images (vasc ISIC_0025321) is also in the 49-image sample.
- The smoke results were:
  - integrity gate 10/10 PASS (maximum difference 0.0); recomputed CLS equal to the cache (maximum difference 0.0);
  - Shapley share of total |φ|, seed 0: image 0.808, age 0.117, sex 0.015, site 0.060;
  - stability: seeds 0 vs 1, Spearman 0.80 and top-player agreement 0.87; backgrounds A vs B, 0.87 and 0.95;
  - probe, seed 0: φ_site for nv +0.068 [0.059, 0.077] when site is "unknown" (186 images), against −0.0004 when known; sex "unknown" +0.022 (47 images);
  - 7 images:
    - deletion AUC: occlusion 0.22, EigenCAM 0.47, random 0.46;
    - insertion AUC: occlusion 0.62, EigenCAM 0.40, random 0.45;
    - Spearman EigenCAM vs occlusion −0.07; trained vs random-head occlusion −0.10.

The runner code was written before the smoke run. The labels and the 0.5 threshold above were written after it. The expectations are therefore not independent predictions.

### P6 pre-registration amendment (before the full P6 run)

These changes come from an adversarial review of the P6 code: 4 lenses (methods, runner, design, adversarial execution), each checked by a skeptic. No must-fix defect was found in the computations. The review verified that:
- the pinned DINOv2 processor outputs 3 × 224 × 224, and occluding block (r, c) changes exactly patch tokens (2r..2r+1, 2c..2c+1), in the row-major order used by `to_blocks` and EigenCAM;
- the recomputed CLS equals the cached embedding (difference 0.0), and a retrained member reproduces P3 bit for bit;
- the exact Shapley values satisfy efficiency on real data (to about 1e-15), and the full coalition reproduces the model's probabilities;
- `coalition_value` pairs explained and background rows correctly (checked against a brute-force loop).

The definitions of the Shapley values, occlusion, the curves, the per-curve labels and the randomisation threshold are **not** changed. The changes are:

1. **EigenCAM orientation.** The sign rule (positive correlation with token norm) is weakly determined, because DINOv2's last_hidden_state is post-LayerNorm and its token norms vary little.
   - Flipping the sign reverses the block ordering. With 64 blocks in 8 steps, insertion with an ordering O is the deletion path of the reversed ordering traversed backwards. So the flip swaps an image's deletion and insertion AUCs exactly (now unit-tested).
   - The per-image signed correlation is recorded (`eigencam_sign_r`).
   - The reversed orientation is reported next to the rule's (`eigencam_reversed`). Its deletion AUC is the rule's insertion AUC and vice versa, and its agreement with occlusion is the negated Spearman.
   - The rule's orientation stays primary. Neither orientation is chosen after seeing the results.
2. **Faithfulness summary.** Because insertion(O) = deletion(reversed O), the two curves are most-relevant-first and least-relevant-first deletion on the same grey substrate. This is adapted from RISE: grey substrate for both curves, block level, 9 points. RISE itself starts insertion from a blurred image, so here insertion is not a second kind of perturbation.
   - **Overall label per ordering, computed in the runner:**
     - "faithful ordering" only if better than random on **both** curves;
     - "mixed" if better on one and worse on the other. Any spatially coherent ordering can produce this against scattered random blocks, so it is read as a coherence effect, not as attribution;
     - "not shown to be faithful" otherwise.
   - **Added:** `ins_minus_del` (insertion AUC − deletion AUC) per ordering, with a CI and the same label rule (higher is better). Reversing an ordering negates it, and its expected value for a random ordering is 0.
   - All labels are now computed by the runner from the CIs, as the plan states them.
3. **Background sensitivity.** The background-A CIs are conditional on the background draw, so the difference between backgrounds A and B is the measure of background uncertainty. For the seed-0 members, the runner now also reports for background B:
   - shares and mean |φ|;
   - the probe;
   - per player, mean |φ_A − φ_B| next to mean |φ_A|.
4. **Stability reference.** The 4-player Spearman has a high floor. If the image player ranks first in both explanations and the 3 metadata players are in random order, its expected value is 0.6. Added:
   - the metadata-only Spearman (expected 0 under random order);
   - the share of images where the image player ranks first in both;
   - the per-player Spearman of φ across images;
   - NaN counts.
5. **Probe by category.** Interventional φ averaged over the population the background comes from is close to 0 by construction, so the pooled "known" group is close to 0 mechanically and can hide per-site effects of similar size. Added:
   - φ_site and φ_sex for the nv probability by individual category;
   - the unknown-site records by true class.

   The write-up will say "the model raises the nv probability when the site is recorded as unknown". This is a learned dataset association (P4), not proof of a spurious shortcut.
6. **Randomisation check.** The Spearman of the absolute maps is also reported, since Adebayo et al. (2018) report rank correlations with and without absolute values. A method computed through the head almost always passes, so a pass means only that the map depends on the trained head. It is weak evidence of faithfulness.
7. **Engineering** (no effect on any value):
   - Thread count: the torch thread count is set from P3's record (4) before retraining.
   - Preflight and gate record: DINOv2 is loaded and the 49 image files are checked before training. `integrity_gate.json` is written whether the gate passes or fails.
   - In-run checks:
     - per Shapley chunk, value(all players) = f(x) (atol 1e-6) and efficiency (atol 1e-9);
     - per image, CLS against the cache ≤ 1e-3 and probabilities against P3 ≤ 1e-4;
     - non-finite values stop the bootstrap.
   - Output labels: results.json states which output each section explains, and the images record member seed 0. The share of |φ| by true class is now emitted (the plan listed it).
   - Tests now cover asymmetric block geometry, path order, the deletion/insertion identity, and multi-row coalition pairing against brute force. 83 tests pass.

**Disclosure.** The reviewers' reports contained preliminary numbers. Some come from replica members trained at other thread counts, which are not bit-identical to P3. They were:
- EigenCAM sign rule on the 49 sampled images: median |r| 0.19 (37 below 0.3, 17 below 0.1);
- fold-3 replica, 15 sampled images, EigenCAM minus random:
  - deletion −0.023 (rule) and −0.086 (reversed);
  - insertion −0.129 and −0.066;
- single-fold replicas (fold 0 where stated in the reports):
  - site-unknown probe: background A +0.064, background B +0.087 (fold 0, 44 records);
  - recorded sites: foot +0.090, face −0.059;
  - within unknown-site records: bkl +0.072, nv +0.065;
  - stability: 4-player Spearman 0.81, metadata-only 0.63, permutation null about 0.5.

Items 2–5 were added after these previews, so they are not blind. A structure-only smoke run of the amended runner (seed 0, 1 image per class, temporary folder) was used to check that it completes and writes every output. Its values were not inspected.

## P6 — Explainability: results (`runs/p6_xai/`, code `7af57a1`)

### Run record

- **Run.** `scripts/run_xai.py` at `7af57a1`, with a clean working tree (recorded in `results.json`). It ran from 11:44 to 12:38 (about 55 min) on CPU with 4 torch threads. The raw outputs were committed (`1dcdf8e`) before this write-up.
- **Data.** Development data only; the test set was not read.
- **Integrity gate.** All 15 members reproduced their P3 out-of-fold probabilities bit for bit (maximum difference 0.0).
- **Image path.** For all 49 images, the CLS recomputed from pixels equals the cached embedding (maximum difference 0.0), and the probabilities equal the saved P3 values (0.0).
- **In-run checks.** All of them passed: for every Shapley chunk, all players present = f(x), and the values sum to f(x) − E_background f.
- **Determinism.** Every smoke-run integrity and Shapley value recorded in the plan (seeds 0 and 1) is reproduced at the precision recorded there. The smoke outputs themselves were not kept; their console logs were added later, on 2026-11-30 (`runs/console_logs/p6_smoke.log` and `p6_smoke2.log`). The plan's 7-image smoke values are not comparable, because they come from a different image sample.
- **Post-hoc numbers.** Values marked *post-hoc* were requested by the write-up audit. They are not pre-registered. They come from `scripts/p6_posthoc.py`, which reads the committed P6 outputs, the P3 saved predictions (for each image's predicted class) and the development data (no test data). They are stored in `runs/p6_posthoc/results.json`.

### 1. What drives the prediction: exact grouped Shapley values

Share of total |φ| for the probability of the predicted class, pooled over the 8,005 out-of-fold development images:

| Player | Seed 0 | Seed 1 | Seed 2 | Seed 0, background B | P3 mean attention weight |
|---|---|---|---|---|---|
| image | 0.808 | 0.814 | 0.799 | 0.805 | 0.230 |
| age | 0.117 | 0.120 | 0.121 | 0.116 | 0.327 |
| sex | 0.015 | 0.018 | 0.021 | 0.016 | 0.167 |
| site | 0.060 | 0.048 | 0.058 | 0.063 | 0.276 |

These shares depend on the fixed grouping (one 768-d image player against three metadata players) as well as on the background. A different grouping would give different shares.

- **The image dominates.** It carries about 80% of the attribution.
  - Its mean |φ| is 0.44–0.45 in probability units.
  - For comparison, the mean absolute departure of the predicted-class probability from the background average is 0.51 (seed 0; post-hoc).
- **Metadata carry about 20%, mostly age.** Site carries 5–6% and sex about 2%.
- **Attention weights are not importance.** The attention weights put 77% on the three metadata tokens, while the Shapley values give them about 20%.
  - This is consistent with the P3 diagnosis, based on contribution norms, that the image dominates the fused representation mainly through the residual path.
  - The Shapley values measure the image's total effect and cannot separate the residual path from the attention path.
- **By true class** (share of |φ|):
  - site is largest for df (0.14 for seed 0; 0.08 for seeds 1 and 2) and akiec (0.07–0.09);
  - age is largest for nv (0.14) and mel (0.11), seed 0;
  - vasc is explained almost entirely by the image (0.94, seed 0).

  These rankings hold in every seed and background. The by-class magnitudes vary more across seeds than the pooled shares in the table, which move by at most 0.015.

**Stability** (true-class probability; per-image comparisons over 8,005 images; no undefined correlations, 0 NaN in every comparison):

| Comparison | 4-player Spearman | Metadata-only Spearman | Top-player agreement | Image top in both | Per-player Spearman across images (image / age / sex / site) |
|---|---|---|---|---|---|
| seed 0 vs 1 | 0.80 (shuffle 0.67) | 0.65 (shuffle 0.41) | 0.87 (shuffle 0.79) | 0.82 | 0.82 / 0.86 / 0.69 / 0.73 |
| seed 0 vs 2 | 0.81 (0.65) | 0.67 (0.39) | 0.87 (0.78) | 0.82 | 0.84 / 0.86 / 0.67 / 0.74 |
| seed 1 vs 2 | 0.79 (0.64) | 0.64 (0.35) | 0.86 (0.78) | 0.81 | 0.84 / 0.87 / 0.77 / 0.74 |
| background A vs B (seed 0) | 0.87 (0.67) | 0.74 (0.43) | 0.95 (0.79) | 0.86 | 0.90 / 0.91 / 0.95 / 0.94 |

There are two kinds of reference.
- **The amendment's references:** 0.6 for the 4-player Spearman and 0 for the metadata-only Spearman. They assume the metadata players are in random order within each image.
- **The shuffle reference** (post-hoc, in brackets): each image paired with a random other image, mean of 5 permutations. It is higher, because one ordering dominates the population: age > site > sex in 51% of images and site > age > sex in 23% (seed 0).

**Interpretation:**
- **Above the shuffle reference, but by less than the references suggest.** Between seeds, per-image agreement beats the shuffle reference by 0.24–0.29 for the metadata-only ranking and by 0.13–0.15 for the 4-player ranking (post-hoc, computed from unrounded values).
- **The training seed matters more than the background draw.**
- **Per-image metadata attributions are only approximate.**
  - Between the two backgrounds, the mean absolute change in a player's value is 18% of its mean absolute value for the image (0.070 against 0.378), and 27–32% for age, sex and site.
  - Per image, the median relative change is about 17% for the image and 35–45% for the metadata players (post-hoc).

### 2. The "unknown" metadata code

φ_site for the **nv probability**, by recorded site (seed 0, background A; mean [95% lesion-grouped bootstrap CI], n records):

| Site | φ_site (nv) | n | | Site | φ_site (nv) | n |
|---|---|---|---|---|---|---|
| unknown | +0.068 [+0.059, +0.077] | 186 | | chest | −0.002 [−0.005, +0.001] | 319 |
| foot | +0.048 [+0.041, +0.057] | 262 | | neck | −0.003 [−0.007, +0.001] | 138 |
| ear | +0.044 [+0.027, +0.065] | 45 | | lower extremity | −0.011 [−0.013, −0.010] | 1,643 |
| genital | +0.042 [+0.029, +0.056] | 35 | | scalp | −0.016 [−0.023, −0.010] | 98 |
| trunk | +0.037 [+0.034, +0.039] | 1,156 | | hand | −0.019 [−0.026, −0.012] | 60 |
| acral | +0.019 [+0.006, +0.049] | 7 | | upper extremity | −0.026 [−0.029, −0.024] | 890 |
| abdomen | +0.016 [+0.014, +0.017] | 807 | | face | −0.054 [−0.059, −0.049] | 622 |
| back | +0.003 [+0.001, +0.004] | 1,737 | | | | |

**The CIs reflect lesion sampling only,** for one member set (seed 0) and one background draw (amendment item 3). Between seeds, the estimates can move by more than these CI widths.
- Unknown is +0.049 in seed 1, outside the seed-0 CI.
- Back and chest change sign between seeds.
- Hand and scalp are close to 0 in seed 2.
- The direction is the same in all three seeds and both backgrounds for the 13 sites other than back and chest (post-hoc).

**Findings:**
- **"Unknown" raises the nv probability.** Compared with the background mix of recorded sites, recording the site as "unknown" raises it by +0.068 for seed 0, +0.049 for seed 1, +0.068 for seed 2, and +0.071 under background B.
- **It is the largest positive site effect, but not unique.** It is largest in every seed and both backgrounds, but in seed 1 only narrowly (+0.049 against ear +0.043 and foot +0.042).
  - Foot, ear, genital and trunk come next in every seed and background (+0.027 to +0.052), and face pushes away (−0.053 to −0.061).
  - The pooled "known" group is close to 0 (−0.0004 to −0.0024) by construction (amendment item 5). So the plan's headline contrast, "unknown +0.068 against known −0.0004", overstates how special "unknown" is.
- **It applies to non-nv lesions too.** Among the 186 unknown-site records, the push towards nv appears in each of the four true classes present (seed 0; lesion counts post-hoc):
  - nv +0.071 (157 records, 141 lesions);
  - mel +0.080 [+0.038, +0.120] (6 records, 4 lesions);
  - bcc +0.061 [+0.020, +0.105] (5 records, 3 lesions);
  - bkl +0.035 (18 records, 14 lesions).

  CIs that rest on 3–4 lesions are only indicative. Across seeds and backgrounds:
  - mel ranges from +0.056 to +0.088;
  - bcc ranges from +0.043 to +0.061, positive throughout, although its seed-1 CI includes 0.

  For these few melanomas the site code moves the model towards the benign class. This is consistent with the melanoma-recall loss under "unknown" metadata seen in P4 and P5.
- **Sex "unknown"** (47 records) raises the nv probability by +0.022 (seeds 0 and 1), +0.054 (seed 2) and +0.024 (background B). Male is +0.004 and female −0.006 (seed 0).
- **This is a learned association, not proof of a spurious shortcut.** 157 of the 186 unknown-site records (84%) are nv, against 67% of the development pool (post-hoc). The model has learned this association from the data. Whether it is a spurious shortcut cannot be decided from these values. It matters for the few non-nv lesions with an unknown site.

### 3. Image explanations (49 images, 7 per true class, the seed-0 member of each image's fold)

The member predicted 30 of the 49 images correctly (0.61; class-balanced sample). Each map explains the predicted class, so for the 19 misclassified images it explains the wrong prediction.

How firm these labels are:
- **Not blind.** The labels and the 0.5 threshold were fixed before the full run, but after the 7-image smoke run. The overall label was fixed after the reviewers' previews (see the plan and the amendment). These are descriptive checks, not blind predictions.
- **Expectations.** Three of the four pre-stated expectations held. The fourth did not quite: EigenCAM (sign rule) was not merely close to random but worse than random on insertion and on the combined summary.

**Faithfulness** (mean AUC; differences from random with lesion-grouped bootstrap 95% CIs; 49 images from 49 lesions):

| Ordering | Deletion AUC (lower is better) | Minus random | Insertion AUC (higher is better) | Minus random | (Insertion − deletion) minus random | Overall label |
|---|---|---|---|---|---|---|
| occlusion | 0.336 | −0.197 [−0.260, −0.129], better | 0.750 | +0.194 [+0.132, +0.256], better | +0.391 [+0.285, +0.495], better | **faithful ordering** |
| EigenCAM (sign rule) | 0.569 | +0.036 [−0.040, +0.109], not distinguishable | 0.471 | −0.085 [−0.149, −0.023], **worse** | −0.121 [−0.233, −0.006], **worse** | not shown to be faithful |
| EigenCAM reversed | 0.471 | −0.062 [−0.121, −0.001], better | 0.569 | +0.013 [−0.056, +0.081], not distinguishable | +0.075 [−0.025, +0.175], not distinguishable | not shown to be faithful |
| random | 0.533 | | 0.556 | | (insertion − deletion = +0.023 [−0.042, +0.088]) | |

- **Occlusion is a faithful ordering by the pre-set rule.** It beats random on both curves on average, and on both curves for 38 of the 49 images individually (post-hoc).
  - Occlusion and the curves use the same perturbation (grey blocks), so this shows that the maps are consistent with the model under that perturbation. It does not show that they are "correct" (circularity caveat).
- **Neither EigenCAM orientation is shown to be faithful** (pre-set label).
  - The sign-rule orientation is worse than random on insertion and on the combined summary.
  - The reversed orientation is better than random only on deletion, by a margin that barely excludes 0 (upper CI bound −0.001). It is not distinguishable from random on the other two.
  - The sign rule is weakly determined: the median |r| is 0.19, with 37 of 49 images below 0.3 and 17 below 0.1.
  - The pattern seen in the reviewers' replica (both orientations better on deletion and worse on insertion) did not appear in the full sample.
- **On average, EigenCAM's block ranking does not agree with occlusion's** in either orientation: −0.051 [−0.124, +0.021] for the sign rule, and +0.051 reversed.
  - Under the grey-block perturbation, the regions EigenCAM ranks highest do not systematically coincide with those occlusion marks as class evidence.
  - The weak sign does not rule out agreement or anti-agreement in single images (per-image ρ from −0.76 to +0.38; post-hoc).
- **Randomisation check.** The trained-head and random-head occlusion maps correlate +0.030 [−0.039, +0.097], so occlusion **passes** the pre-set rule (upper bound below 0.5). On absolute maps the correlation is +0.084 [+0.032, +0.139].
  - A pass shows only that the occlusion maps depend on the trained head.
  - EigenCAM does not depend on the head at all, so it is unchanged by construction.
- **Off-distribution inputs** (plan caveat). The model never saw grey blocks, nor an image paired with another patient's metadata.
  - The grey substrate is not neutral (post-hoc). The fully grey image with the patient's metadata scores on average 0.58 for nv targets (7 images) and 0.51 for bkl targets (12). It scores 0.10 for mel. The class means are at most 0.003 for akiec, bcc, df and vasc.
  - In 4 of the 49 images no single block lowers the target probability (post-hoc).
  - Interventional Shapley values likewise separate correlated players (e.g. image and site) artificially.
- **Figures** (`runs/p6_xai/figures/`, the first sampled image of each class) are illustrations, not evidence. Each overlay is scaled to that image's own maximum. Two of the seven explain misclassifications: bcc → nv and mel → akiec. Only the mel and nv figures have informative occlusion panels (largest single-block drop 0.49 and 0.27; post-hoc).
  - **bcc** (ISIC_0026395, predicted nv): the occlusion panel is empty, because no single block lowers p(nv).
  - **akiec, bkl, df and vasc:** the largest single-block drop is below 0.001, as it is in 13 of the 49 images (post-hoc). The per-image scaling magnifies these tiny differences. The block ordering can still be informative: for vasc ISIC_0029404 the occlusion deletion AUC is 0.088.
  - **vasc** (ISIC_0029404): EigenCAM highlights the surrounding skin rather than the lesion, although its sign rule is comparatively well determined there (r = 0.63). The brightest occlusion block lies on a separate red structure at the top edge, not on the main lesion.

### What can and cannot be concluded

1. **The image drives the proposed model's predictions.** It carries about 80% of the Shapley attribution, and metadata about 20%, mostly age.
   - This is consistent with P3 and P5, where attention fusion was not shown to improve on image-only (inconclusive in both; on test the member-level difference was essentially zero).
   - The metadata still shift the predicted-class probability without a detectable accuracy gain.
2. **The attention weights should not be presented as an explanation.** They put 77% of the weight on metadata that carry about 20% of the attribution.
3. **The "unknown" site and sex codes raise the nv probability.** This includes the 6 melanomas (4 lesions) recorded with an unknown site, and the 5 BCCs (3 lesions) point the same way.
   - For the attention model, this is direct model-level evidence of the "unknown ⇒ nv" association that P4 inferred but did not test. It is consistent with the P4 and P5 robustness finding, and supports its recommendation: exclude "unknown" fields or recode them as missing before inference.
   - Most other sites also push consistently towards or away from nv, some by similar amounts, so the model uses site generally, not only the "unknown" code.
4. **For class-specific visual explanations, use occlusion** (of the methods tested).
   - It passes the faithfulness checks, subject to the circularity caveat and to the non-neutral grey substrate.
   - The randomisation pass shows only that the maps depend on the trained head.
   - Single-block maps are nearly flat (every block within ±0.011) for 14 of the 49 images, all predicted with p ≥ 0.988. That is 14 of the 22 predictions with p ≥ 0.98. Their block ordering can still be informative. (Corrected after commit `b217057`, which said 11 of 49 and "half of the 22"; see the correction note below.)
   - In 2 more images (both predicted nv), every block raises p(nv), by 0.07–0.25 (post-hoc).
5. **EigenCAM can be shown only as a backbone-level visualisation.** It is class-agnostic, it has an ambiguous sign, it is not shown to be faithful to the classifier (the sign-rule orientation is worse than random on insertion) and it shows no agreement with occlusion on average. It must not be described as showing why the model made a diagnosis.
6. **Not shown:**
   - clinical relevance of any map (no dermatologist assessment);
   - per-class conclusions about images (7 per class);
   - explanations on the test set (not run, because the test set is used);
   - causal effects of the features (interventional Shapley values describe the model on partly off-distribution inputs, not the patients);
   - explanations of the other arms (e.g. attention_relmask, which would remove the unknown-code effect by construction).

**Correction (2026-11-29, after commit `b217057`).** Conclusion 4 originally said that single-block occlusion maps are nearly flat for "11 of the 49 images", "half of the 22 predictions with p ≥ 0.98". By the stated definition (every block within ±0.011), the committed maps in `runs/p6_xai/image_maps.npz` give **14 of 49** images, all with p ≥ 0.988, i.e. 14 of the 22 predictions with p ≥ 0.98. The earlier count used only the 13 maps whose largest drop is below 0.001 (11 flat + 2 in which every block raises the target probability) and missed 3 flat maps whose largest drop lies between 0.001 and 0.004. Found by the documentation audit; no other number or conclusion changes.

### Status of synopsis Objective 5

| Component | Status |
|---|---|
| EigenCAM | Delivered, labelled class-agnostic and backbone-level. Not shown to be faithful to the classifier (sign rule worse than random on insertion); no agreement with occlusion on average. |
| Faithful class-specific method | Occlusion: passes the deletion and insertion checks (circularity caveat; non-neutral grey substrate). The randomisation pass shows only that the maps depend on the trained head. |
| SHAP | Exact grouped Shapley values (all 16 coalitions; the quantity KernelSHAP estimates). Seed and background agreement is above a shuffle reference. The image dominates. The unknown-code effect is quantified. |
| Case studies (Expected Outcome 4) | Delivered later, in P8 §G: 7 case figures that combine the image explanations with that image's grouped Shapley values and metadata. |
| Comparing image and metadata explanations | The synopsis's Problem Statement notes that a pixel region and a metadata feature are not directly comparable. Here they are compared only through grouped Shapley values, which put the whole image and each metadata variable on one probability scale (a result that depends on the grouping and the background). Pixel maps are never ranked against metadata. |

## P7 — Sensitivity: age 0 treated as missing: pre-registered plan (written before the run)

**Question.** On 2026-11-28 it was decided to keep an age of 0 as recorded, and to run one sensitivity analysis treating it as missing. This is that analysis.
- **The images.** 35 development images have age 0: 28 nv, 5 bkl and 2 vasc, from 19 lesions, spread over all 5 folds. The next-smallest recorded age is 5.
- **Why it matters.** The data cannot tell whether 0 is a real age (e.g. an infant) or a placeholder for an age that was not recorded.
- **What is tested.** Whether any H1 conclusion depends on this coding choice.

**Data.** Development pool only. The test set was used once in P5 and is not read, so the P5 test results cannot be re-examined under this variant.

**Variant** (`scripts/run_age0_sensitivity.py`). Age 0 is recoded as missing in the raw metadata, before each fold's clinical encoder is fitted.
- **Effects.**
  - These rows get the training-fold median age and `age_reliable` = 0.
  - The age mean and SD used for standardisation exclude them, so every `age_scaled` value shifts slightly.
  - Nothing else changes.
- **Check during the run.** `age_reliable` must flip for exactly 35 out-of-fold rows, or the run stops.

**Arms.** fusion_clinical, concat and attention, with their P3 configurations, the same code and recipe, the same folds and seeds 0, 1, 2. fusion_image ignores metadata, so its P3 run is reused.

**Integrity gate.** Before any variant is trained, the original members (age as recorded) are rebuilt. Each must reproduce its P3 out-of-fold predictions bit for bit, or the run stops.

**Primary (pre-registered).** The three P3 H1 comparisons, recomputed with the variant arms and the P3 fusion_image arm:
- attention − fusion_image;
- attention − concat;
- concat − fusion_image.

They use the P3 decision rule: Holm within each metric, intersection–union on balanced accuracy and macro-F1, SESOI 0.02. For each comparison the P3 decision and the variant decision are reported side by side. The H1 conclusions are called **robust to the age-0 coding** if all three decisions are unchanged; any change is reported as a sensitivity.

**Descriptive** (no decision rule):
- **Per arm, variant − original** for balanced accuracy, macro-F1 and macro AUROC: corrected resampled t-test on the 5 fold-level differences, with 95% CIs.
- **Prediction changes**, reported separately for two groups. For each group: changes in the predicted class, the mean absolute change in the true-class probability, and accuracy before and after.
  - the 35 age-0 images (105 predictions over 3 seeds);
  - the other 7,970 images (23,910 predictions).

**Expectations, stated before the run:**
- No H1 decision changes, because only 35 of 8,005 images (0.4%) change their age coding.
- Aggregate metric changes are small (|Δ| < 0.01).
- Changes may be relatively larger for fusion_clinical (metadata only), where age carries more weight.

**Caveats, recorded before the run:**
- 35 images from 19 lesions are too few for conclusions about the age-0 images themselves; those results are descriptive.
- Whether 0 is a placeholder cannot be settled from the data.
- Only clean development data. P4 and P5 are not re-run under the variant.

**Outputs.** `runs/p7_age0/`: integrity_gate.json, `<arm>/results.json` and `predictions.csv`, comparisons.json, sensitivity.json. The runner refuses to overwrite.

**Disclosure.** No smoke run with real values was made before this plan was written. Only the data description above (counts by class, lesion and fold) was seen.

### P7 pre-registration amendment (before the run)

These changes come from an adversarial review of the P7 code and plan: 2 lenses, each checked by a skeptic. No correctness defect was found. The review verified that:
- the recode changes only `age`, in every partition, before the encoder is fitted;
- exactly the 35 age-0 rows flip `age_reliable`;
- rebuilt original members reproduce P3 bit for bit at 4 threads;
- fusion_image ignores metadata, so its predictions are bit-identical even with random `x_clin`;
- `comparisons()` on the P3 arms reproduces the P3 primary decisions and estimates exactly;
- nothing reads test data.

The arms, the variant and the primary comparisons are **not** changed. The changes are:

1. **Every row's input changes, not only 35.** Excluding the zeros changes the age mean and SD used for standardisation. So every `age_scaled` value shifts: by 0.016–0.021 SD on average, and by at most about 0.07 SD. The 35 age-0 rows move from about −3.06 to the median fill (about −0.12). Training is very sensitive to any input change: multiplying `age_scaled` by 1.000001 changed about 180 of 1,602 predicted classes for one concat or attention member. So variant − original mixes the effect of the age-0 coding with retraining noise. The plan's reasoning that "only 35 of 8,005 images change" was incomplete.
2. **Retraining-noise yardstick** (computed from P3 alone, no training; stored in `sensitivity.json`).
   - For each arm and metric, `approx_null_sd_of_mean_difference` = within-fold seed SD × √(2/15). This is the SD of the 5-fold mean of variant − original if the variant behaved like an independent reseed. It is an approximation that ignores correlation between folds.
   - **Rule (descriptive).** A difference is "within retraining noise" if |mean Δ| < 2 × that SD. Otherwise it is "beyond retraining noise".
   - **Values, balanced accuracy / macro-F1 / macro AUROC:**
     - fusion_clinical: 0.0134 / 0.0051 / 0.0054;
     - concat: 0.0039 / 0.0066 / 0.0009;
     - attention: 0.0060 / 0.0049 / 0.0025.
   - **Prediction-change reference.** Between pairs of P3 seeds, the predicted class changes for:
     - fusion_clinical: 15–32% of the other images and 4–7 of the 35 age-0 images;
     - concat: 12–13% and 1–3;
     - attention: 14–15% and 2.

     The variant's prediction changes are read against these.
   - **This replaces the expectation "|Δ| < 0.01".** The new expectation: the arm-level differences are within retraining noise, and prediction changes are no larger than between seeds.
3. **Scope of "robust".**
   - **Labels only.** "Robust to the age-0 coding" refers only to the three decision labels. All three are "inconclusive" in P3, and with df = 4 and Holm correction that label is hard to leave, so an unchanged label is weak evidence.
   - **Estimates side by side.** `h1_decisions` now holds the P3 and P7 estimates side by side (mean difference, CI, p, Holm p) for both primary metrics.
   - **Reading the P7 estimates.** P3 remains the primary result. A changed decision would be reported as fragility of that comparison, not as a replacement. A shift in a CI or in fold signs within the noise band (for example, concat − fusion_image's lower CI bound of +0.001 in P3) is not evidence about the age-0 coding.
   - **Narrowed question.** The plan's question "whether any H1 conclusion depends on this coding" is narrowed to "whether any of the three pre-registered H1 decisions changes".
4. **Guards and labels.**
   - The runner checks, before training, that the current code reproduces the P3 decisions.
   - It stops if the P7 primary family is incomplete (any comparison skipped, or not exactly the three decisions).
   - It records `robust_decision_labels`.
   - The variant − original rows are labelled with their direction.
5. **The age-0 images.**
   - **Source.** All 35 come from one acquisition source (`vidir_modern`). So do 41 of the 44 development rows whose age is already missing, with a similar nv/bkl-dominated class mix.
   - **Under the variant**, the age-0 rows join that missing-age group (44 → 79 rows). In the original coding they were isolated as an extreme value.
   - **Caveat.** Both codings make these rows identifiable. So a change in accuracy on the 35 images shows which association the model uses, not which coding is correct.

**Disclosure.** To test finding 1, the reviewers trained models on the **original** coding with small perturbations. No model was trained on the variant (age 0 as missing) by anyone before this amendment. They saw:
- **Single members** (seed 0, fold 0). `age_scaled` × (1 + 10⁻⁶) changed 178–202 of 1,602 predicted classes. Concat on 1 thread changed 130.
- **A full "null" run**: original coding with `age_scaled` × 1.01, 3 arms × 5 folds × 3 seeds, compared with P3.
  - fusion_clinical balanced accuracy +0.013 [−0.011, +0.037].
  - concat − fusion_image balanced accuracy +0.016 [−0.018, +0.049] (p = 0.265), against +0.021 [+0.001, +0.041] in P3.
  - All three H1 decisions stayed "inconclusive".

These null results motivated items 1–3. They are not P7 results.

## P7 — Sensitivity: age 0 treated as missing: results (`runs/p7_age0/`, code `eee975c`)

### Run record

- **Run.** `scripts/run_age0_sensitivity.py` at `eee975c`, with a clean working tree and 4 torch threads (recorded in `sensitivity.json`). It ran from 14:43 to 15:03 (about 20 min). The raw record was committed (`b602f26`) before this write-up.
- **Data.** Development data only; the test set was not read.
- **Checks:**
  - Before training, the current code reproduced the three P3 H1 decisions.
  - **Integrity gate:** all 45 original members (3 arms × 5 folds × 3 seeds) reproduced their P3 out-of-fold predictions bit for bit.
  - **Encoding check:**
    - `age_reliable` flipped for exactly 35 out-of-fold rows (9 / 8 / 5 / 9 / 4 per fold). Within each fold it also flipped for the age-0 rows in the training (18–22) and inner (4–9) partitions.
    - The standardised value of the median fill moved from −0.084…−0.114 to −0.100…−0.131 across folds, because the age mean and SD now exclude the zeros.
  - The P7 primary family was complete; no comparison was skipped.

### Primary: the three H1 decisions (pre-registered rule; P3 = age as recorded, P7 = age 0 as missing)

| Comparison | Balanced accuracy: P3 | Balanced accuracy: P7 | Macro-F1: P3 | Macro-F1: P7 | Decision P3 → P7 |
|---|---|---|---|---|---|
| attention − fusion_image | +0.007 [−0.025, +0.038], Holm p = 0.67 | +0.015 [−0.018, +0.047], Holm p = 0.55 | +0.012 [−0.029, +0.052], Holm p = 0.78 | +0.013 [−0.007, +0.034], Holm p = 0.41 | inconclusive → **inconclusive** |
| attention − concat | −0.014 [−0.051, +0.022], Holm p = 0.67 | +0.001 [−0.021, +0.024], Holm p = 0.88 | −0.012 [−0.045, +0.022], Holm p = 0.78 | −0.009 [−0.024, +0.006], Holm p = 0.41 | inconclusive → **inconclusive** |
| concat − fusion_image | +0.021 [+0.001, +0.041], Holm p = 0.13 | +0.014 [−0.006, +0.033], Holm p = 0.36 | +0.023 [−0.001, +0.047], Holm p = 0.16 | +0.023 [−0.011, +0.056], Holm p = 0.41 | inconclusive → **inconclusive** |

- **All three decisions are unchanged.** The pre-registered verdict is that the H1 decision labels are **robust to the age-0 coding** (`robust_decision_labels` = true).
  - As the amendment noted, this is weak evidence: with df = 4 and Holm correction, "inconclusive" is hard to leave.
  - P3 remains the primary result.
- **How far the estimates move** (descriptive, extending the amendment's rule). Each comparison's shift (P7 − P3) is compared with an approximate noise band: 2 × the null SDs of the retrained arms, combined in quadrature. fusion_image is reused, so it adds no noise.
  - **Five of the six shifts are within the band.** The notable one is concat − fusion_image on balanced accuracy: −0.007, or 1.9 null SDs. Its CI no longer excludes 0: the lower bound moved from +0.001 to −0.006, and the unadjusted p from 0.044 to 0.12.
    - Under amendment item 3, this is not evidence about the age-0 coding. The reviewers' null run, with no age-0 change at all, moved the same CI to [−0.018, +0.049].
    - All 5 folds still favour concat on both metrics, as in P3.
  - **One shift is just outside the band.** attention − concat changes sign on balanced accuracy (−0.014 → +0.001).
    - Its two arms moved in opposite directions (attention +0.008, concat −0.007), so the comparison shifted by +0.016, about 2.2 null SDs. This is borderline.
    - The decision label is unchanged, and on macro-F1 every fold still favours concat (−0.009).

### Descriptive: each arm, variant − original (5-fold mean, 95% CI; noise rule from the amendment)

| Arm | Metric | P3 → P7 (mean of 15 runs) | Variant − original [95% CI] | 2 × null SD | Label |
|---|---|---|---|---|---|
| fusion_clinical | Balanced accuracy | 0.301 → 0.293 | −0.008 [−0.035, +0.019] | 0.027 | within noise |
| fusion_clinical | Macro-F1 | 0.218 → 0.214 | −0.005 [−0.022, +0.013] | 0.010 | within noise |
| fusion_clinical | Macro AUROC | 0.740 → 0.736 | −0.004 [−0.025, +0.017] | 0.011 | within noise |
| concat | Balanced accuracy | 0.645 → 0.638 | −0.007 [−0.024, +0.009] | 0.008 | within noise |
| concat | Macro-F1 | 0.614 → 0.613 | −0.001 [−0.024, +0.023] | 0.013 | within noise |
| concat | Macro AUROC | 0.944 → 0.945 | +0.001 [−0.001, +0.002] | 0.002 | within noise |
| attention | Balanced accuracy | 0.631 → 0.639 | +0.008 [−0.010, +0.026] | 0.012 | within noise |
| attention | Macro-F1 | 0.602 → 0.604 | +0.002 [−0.027, +0.031] | 0.010 | within noise |
| attention | Macro AUROC | 0.932 → 0.936 | +0.004 [−0.005, +0.012] | 0.005 | within noise |

All 9 arm-level differences are within retraining noise, and every CI includes 0. So the arm-level part of the amended expectation holds.

Concat's balanced-accuracy difference (−0.0075) is close to its noise limit (0.0079). The noise SD is an approximation: it ignores correlation between folds and is estimated from 3 seeds per fold. So a label this close to the limit is not firm.

### Prediction changes (variant vs original, 3 seeds; reference = between pairs of P3 seeds)

| Arm | Age-0 images (105 predictions): changed | Seed reference (of 35) | Mean \|Δ p(true class)\| (seed ref.) | Accuracy on age-0 images, P3 → P7 | Other 7,970 images (23,910 predictions): changed | Seed reference |
|---|---|---|---|---|---|---|
| fusion_clinical | 60 (57%) | 4–7 (11–20%) | 0.20 (0.05–0.08) | 0.505 → 0.514 | 9.9% | 15–32% |
| concat | 11 (10%) | 1–3 (3–9%) | 0.16 (0.02–0.05) | 0.829 → 0.876 | 9.4% | 11.5–12.5% |
| attention | 23 (22%) | 2 (6%) | 0.27 (0.03–0.05) | 0.867 → 0.762 | 13.8% | 14–15% |

- **The other 7,970 images.** Predictions changed no more than between two P3 seeds. This part of the amended expectation (prediction changes no larger than between seeds) holds.
- **The 35 age-0 images.** Their predictions changed beyond the seed reference: more changed classes, and true-class probability changes of 0.16–0.27 against 0.02–0.08 between seeds. This is the direct effect of the recode, because these rows' own age input changed most (from about −3.06 to the median fill, with the flag set to 0). This part of the expectation does not hold.
- **Accuracy on these images moved in different directions:** attention down, concat up, metadata-only about the same.
  - It is based on 35 images from 19 lesions, all from one acquisition source.
  - As the amendment's caveat says, it shows that the models treat these rows differently under the two codings, not which coding is correct.
- **The plan's third expectation (larger changes for fusion_clinical) holds only partly.**
  - **For:** fusion_clinical changed the most predicted classes on the age-0 images (57%, against 10% and 22%).
  - **Against:**
    - Its seed reference is also the widest (11–20%).
    - Its arm-level differences are the smallest relative to noise (0.6–0.9 null SDs, against up to 1.9 for concat and 1.5 for attention).
    - Its true-class probability change on the age-0 images (0.20) is below attention's (0.27).
    - On the other images it changed fewer predictions than between its own seeds (9.9% against 15–32%).
- **Footnote.** The amendment gave concat's seed reference for the other images as 12–13%. The stored values are 11.5%, 12.1% and 12.5% (`sensitivity.json`). No conclusion changes.

### What can and cannot be concluded

1. **None of the three pre-registered H1 decisions changed when age 0 was treated as missing.** All stay "inconclusive" (`robust_decision_labels` = true). This is weak evidence of robustness, because with df = 4 and Holm correction that label is hard to leave.
2. **At arm level, treating age 0 as missing changes balanced accuracy, macro-F1 and AUROC by amounts within an approximate retraining-noise band.** Balanced accuracy changes by at most 0.008, and every CI includes 0.
3. **Of the two groups examined, only the 35 age-0 images changed beyond the between-seed reference.**
   - In true-class probability this is clear for all three arms.
   - In predicted class it is clear for fusion_clinical and attention, and marginal for concat.

   Their predictions change in different directions for different models. With 19 lesions from one source, this cannot show which coding is better.
4. **Two P3 details are fragile.**
   - P3's observation that the concat − fusion_image balanced-accuracy CI "just excludes 0" did not survive retraining, here or in the reviewers' null run.
   - P3's balanced-accuracy point estimate and fold count for attention − concat were not reproduced: −0.014 with 4 of 5 folds favouring concat in P3, against +0.001 with 2 of 5 here.

   Two consistency details did survive: concat − fusion_image is positive in all 5 folds on both metrics, and attention − concat favours concat in every fold on macro-F1. P3 remains the primary result, but its two fragile details should not be emphasised.
5. **Not covered:**
   - the P4 robustness results and the P5 test results under this variant (the test set is used);
   - whether age 0 is a placeholder for an unrecorded age.

**Status.** The 2026-11-28 decision to keep age 0 as recorded stands, and the planned sensitivity analysis is done.

## P8 — Supplementary descriptive analyses: plan (written before the run; post-hoc)

**Why.** A completeness check on 2026-11-29 found two gaps:
- outputs promised by the synopsis or the P5 protocol that were computed but never reported (precision, per-class F1, accuracy, confusion matrices);
- secondary analyses from the original plan that never ran (per-source performance, melanoma sensitivity at fixed specificity, the naturally-missing subgroup, case studies, report figures).

All of P8 is **post-hoc and descriptive**. No decision depends on it, and nothing here changes a pre-registered conclusion.

**Data.** Committed run records and development data only. P8 trains nothing. The test set is not read: section C reuses the P5 results already stored in `runs/p5_test/attempt_1/results.json`, without test labels or lock files.

**Analyses** (fixed before running; `scripts/run_p8_supplementary.py`):
- **A. CV metrics not yet reported.** For DINOv2 fusion_image, fusion_clinical, concat, attention and attention_relmask, and ResNet-50 and EfficientNet-B0 image-only:
  - accuracy, macro precision/recall/F1, weighted F1, AUROC, ECE, Brier and log loss (mean ± SD over 15 runs);
  - per-class precision/recall/F1;
  - confusion matrices pooled over the 15 runs.

  Also the t-statistics of the pre-registered P3 and P3b comparisons.
- **B. Fused vs metadata-only.** attention, concat and fusion_image − fusion_clinical, on balanced accuracy and macro-F1. Corrected resampled t-test, uncorrected.
- **C. Stored P5 test metrics.** For the same arms:
  - ensemble accuracy, AUROC, ECE, Brier and log loss;
  - per-class precision/recall/F1 derived arithmetically from the stored confusion matrices;
  - the stored per-class recall CIs and member-level mean ± SD;
  - the stored joint-50% draw SD.
- **D. Per-source performance** (audit E10). Out-of-fold predictions of fusion_image, concat, attention and attention_relmask, per acquisition source: recall for classes with at least 10 images in that source, balanced accuracy over those classes, and accuracy. Each is a mean over the 3 seeds.
- **E. Melanoma sensitivity at specificity 0.80 and 0.90** (audit secondary metric). One-vs-rest melanoma probability, operating point from each (seed, fold)'s ROC. Arms: fusion_image, concat, attention, and ResNet-50 and EfficientNet-B0 image-only. Exploratory corrected resampled t-tests:
  - attention − fusion_image;
  - attention − concat;
  - concat − fusion_image;
  - attention − ResNet-50;
  - attention − EfficientNet-B0.
- **F. Naturally-missing subgroup** (audit E8). Development images with age missing or sex/site recorded "unknown", against the rest. Same metrics and arms as D.
- **G. Case studies.** The 7 P6 figure images, each in one figure combining the P6 image panels with that image's grouped Shapley values for the predicted class (seed-0 member, background A), its metadata and top-3 probabilities. Also the Shapley values of the unknown-site melanomas towards nv and mel.
- **H. Report figures:**
  - confusion matrices (CV pooled, and the stored test ensemble) for attention and the three image-only models;
  - inner-fold macro-F1 learning curves;
  - Shapley share by class (P6);
  - P4 degradation curves against the image-only line.
- **I. Data-card statistics.**
  - acquisition source × class and dx_type × class;
  - missing/unknown counts by source and age coding;
  - clinical columns never active, and the reliability-flag redundancy;
  - a near-duplicate proxy: DINOv2 cosine similarity between images in different CV folds.

**Caveats, recorded before the run:**
- **Post-hoc.** Many quantities, with no multiplicity correction. CIs and p-values are descriptive.
- **Small subgroups.** Per-source and subgroup estimates have small per-class counts, and the sources differ in class mix: vidir_molemax is almost all nv.
- **Sensitivity at fixed specificity** uses an operating point set on the evaluated fold itself. It summarises ranking quality, not a deployable threshold.
- **Case studies.** Per-image values are approximate, and EigenCAM is class-agnostic.
- **Section C** reports already-computed test results. Nothing in P8 is a new test evaluation.

**Outputs.** `runs/p8_supplementary/`: results.json, case_studies.csv and figures/. The runner refuses to overwrite.

**Disclosure.** No P8 number had been computed before this plan. Seen earlier:
- the completeness check's description of what the run records contain;
- the 2026-11-28 audit's data facts;
- during the accidental regeneration recorded in provenance.md, the class counts of a split that is not the project's.

## P8 — Supplementary descriptive analyses: results (`runs/p8_supplementary/`, code `9ecb5d4`)

### Run record

- **Run.** `scripts/run_p8_supplementary.py` at `9ecb5d4`, with a clean tree (recorded in `results.json`). It trained nothing and took about 12 seconds. The raw outputs were committed (`c0534d3`) before this write-up.
- **Data.** Development data, plus the P5 results already stored in `runs/p5_test/attempt_1/results.json`. No test label or lock file was read.
- **Status.** Everything here is **post-hoc and descriptive**, and no pre-registered conclusion changes.
- **Prototype.** The saved attention ensemble (`artifacts/attention_ensemble/`) and the prototype demos are described in README.md, "Single-case prototype".

### A. Metrics not reported before (development CV, mean over 15 runs; SDs in `results.json`)

| Arm | Accuracy | Macro precision | Macro-F1 | Weighted F1 | Brier | Log loss |
|---|---|---|---|---|---|---|
| DINOv2 image-only | 0.754 | 0.572 | 0.590 | 0.766 | 0.368 | 0.853 |
| DINOv2 metadata-only | 0.484 | 0.250 | 0.218 | 0.538 | 0.730 | 1.587 |
| DINOv2 concat | 0.772 | 0.598 | 0.614 | 0.783 | 0.339 | 0.767 |
| DINOv2 attention (proposed) | 0.764 | 0.590 | 0.602 | 0.777 | 0.370 | 0.914 |
| DINOv2 attention_relmask | 0.759 | 0.581 | 0.599 | 0.772 | 0.370 | 0.872 |
| ResNet-50 image-only | 0.716 | 0.488 | 0.503 | 0.729 | 0.427 | 1.085 |
| EfficientNet-B0 image-only | 0.732 | 0.507 | 0.517 | 0.743 | 0.408 | 1.012 |

**Per-class precision / recall / F1 of the proposed model** (development CV, mean over 15 runs):

| | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| Precision | 0.44 | 0.60 | 0.56 | 0.53 | 0.42 | 0.94 | 0.64 |
| Recall | 0.49 | 0.66 | 0.61 | 0.53 | 0.57 | 0.85 | 0.70 |
| F1 | 0.45 | 0.63 | 0.58 | 0.52 | 0.48 | 0.89 | 0.66 |

**Per-class precision / recall / F1 against the image-only baselines** (development CV, mean over 15 runs; each cell is precision / recall / F1). These values were read from `results.json` during the 2026-11-29 documentation pass; nothing was recomputed.

| Arm | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| DINOv2 attention (proposed) | 0.44 / 0.49 / 0.45 | 0.60 / 0.66 / 0.63 | 0.56 / 0.61 / 0.58 | 0.53 / 0.53 / 0.52 | 0.42 / 0.57 / 0.48 | 0.94 / 0.85 / 0.89 | 0.64 / 0.70 / 0.66 |
| DINOv2 image-only | 0.43 / 0.48 / 0.44 | 0.59 / 0.68 / 0.63 | 0.55 / 0.60 / 0.57 | 0.45 / 0.49 / 0.46 | 0.42 / 0.58 / 0.48 | 0.93 / 0.83 / 0.88 | 0.64 / 0.71 / 0.67 |
| ResNet-50 image-only | 0.36 / 0.45 / 0.39 | 0.45 / 0.51 / 0.48 | 0.49 / 0.52 / 0.50 | 0.28 / 0.32 / 0.29 | 0.37 / 0.48 / 0.42 | 0.91 / 0.83 / 0.86 | 0.55 / 0.61 / 0.57 |
| EfficientNet-B0 image-only | 0.41 / 0.50 / 0.45 | 0.48 / 0.51 / 0.49 | 0.51 / 0.57 / 0.54 | 0.30 / 0.27 / 0.28 | 0.40 / 0.51 / 0.45 | 0.91 / 0.83 / 0.87 | 0.53 / 0.59 / 0.55 |

- The proposed model is close to DINOv2 image-only in every class except df (F1 0.52 against 0.46; 90 development images).
- On akiec, EfficientNet-B0 (F1 0.45) is level with the proposed model (0.45) and slightly above DINOv2 image-only (0.44). In every other class, both DINOv2 models have higher F1 than both CNN baselines; the gaps are largest for bcc, df and vasc.

**t-statistics** of the pre-registered comparisons (corrected resampled t-test, df = 4; the p-values are those already reported):
- **P3**, balanced accuracy / macro-F1:
  - attention − fusion_image: t = 0.57 / 0.78;
  - attention − concat: −1.09 / −0.97;
  - concat − fusion_image: 2.89 / 2.71.
- **P3b**, balanced accuracy / macro-F1:
  - attention − ResNet-50: 4.84 / 4.75;
  - attention − EfficientNet-B0: 8.91 / 5.58.

**Confusion matrices.** `figures/cm_cv_*.png` show them pooled over the 15 runs and normalised by row.

### B. Fused models against metadata-only (post-hoc, uncorrected; development CV)

| Comparison | Balanced accuracy | Macro-F1 |
|---|---|---|
| attention − metadata-only | +0.329 [+0.306, +0.353], t = 39.0 | +0.384 [+0.350, +0.417], t = 31.8 |
| concat − metadata-only | +0.344 [+0.309, +0.379], t = 27.6 | +0.395 [+0.375, +0.416], t = 53.5 |
| image-only − metadata-only | +0.323 [+0.297, +0.349], t = 34.2 | +0.372 [+0.333, +0.412], t = 26.1 |

All p < 0.0001 (df = 4). Every DINOv2 image-based model tested is far above metadata-only. This completes the image-only / metadata-only / fused ablation named in synopsis Objective 6. The CNN image-only models were not tested against metadata-only. Their mean gap is about +0.23 to +0.24 in balanced accuracy, and +0.28 to +0.30 in macro-F1.

### C. Stored P5 test metrics (15-member ensembles; computed in P5, nothing re-evaluated)

| Arm | Accuracy | Brier | Log loss | mel precision / recall / F1 | Member-level ECE (mean ± SD) |
|---|---|---|---|---|---|
| DINOv2 image-only | 0.786 | 0.292 | 0.556 | 0.44 / 0.60 / 0.51 | 0.123 ± 0.014 |
| DINOv2 metadata-only | 0.463 | 0.733 | 1.610 | 0.21 / 0.16 / 0.18 | 0.179 ± 0.070 |
| DINOv2 concat | 0.795 | 0.286 | 0.552 | 0.44 / 0.62 / 0.52 | 0.109 ± 0.028 |
| DINOv2 attention (proposed) | 0.793 | 0.287 | 0.560 | 0.44 / 0.63 / 0.52 | 0.145 ± 0.015 |
| DINOv2 attention_relmask | 0.790 | 0.290 | 0.559 | 0.44 / 0.61 / 0.51 | 0.130 ± 0.020 |
| ResNet-50 image-only | 0.757 | 0.331 | 0.671 | 0.41 / 0.56 / 0.47 | 0.134 ± 0.037 |
| EfficientNet-B0 image-only | 0.765 | 0.322 | 0.636 | 0.40 / 0.52 / 0.46 | 0.143 ± 0.022 |

**Per-class test precision / recall / F1 of the proposed ensemble** (from the stored confusion matrix; `figures/cm_test_dinov2_attention.png`):

| | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| Precision | 0.52 | 0.71 | 0.60 | 0.63 | 0.44 | 0.95 | 0.93 |
| Recall | 0.52 | 0.70 | 0.74 | 0.48 | 0.63 | 0.85 | 0.87 |
| F1 | 0.52 | 0.70 | 0.67 | 0.55 | 0.52 | 0.90 | 0.90 |
| n | 71 | 115 | 213 | 25 | 210 | 1,343 | 31 |
| Recall 95% CI (stored, lesion-grouped bootstrap) | [0.37, 0.67] | [0.59, 0.80] | [0.67, 0.81] | [0.24, 0.75] | [0.55, 0.72] | [0.83, 0.88] | [0.74, 0.97] |

**Per-class test precision / recall / F1 against the image-only baseline ensembles** (from the stored confusion matrices; each cell is precision / recall / F1). Read from `results.json` during the 2026-11-29 documentation pass. These are descriptive: no per-class significance test was run, and df (25 images) and vasc (31) are too small for per-class interpretation.

| Arm | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| DINOv2 attention (proposed) | 0.52 / 0.52 / 0.52 | 0.71 / 0.70 / 0.70 | 0.60 / 0.74 / 0.67 | 0.63 / 0.48 / 0.55 | 0.44 / 0.63 / 0.52 | 0.95 / 0.85 / 0.90 | 0.93 / 0.87 / 0.90 |
| DINOv2 image-only | 0.51 / 0.56 / 0.53 | 0.65 / 0.69 / 0.67 | 0.61 / 0.70 / 0.65 | 0.52 / 0.52 / 0.52 | 0.44 / 0.60 / 0.51 | 0.94 / 0.85 / 0.89 | 0.77 / 0.87 / 0.82 |
| ResNet-50 image-only | 0.50 / 0.59 / 0.54 | 0.56 / 0.60 / 0.58 | 0.58 / 0.61 / 0.59 | 0.42 / 0.32 / 0.36 | 0.41 / 0.56 / 0.47 | 0.91 / 0.84 / 0.88 | 0.83 / 0.77 / 0.80 |
| EfficientNet-B0 image-only | 0.47 / 0.58 / 0.52 | 0.68 / 0.68 / 0.68 | 0.56 / 0.64 / 0.60 | 0.46 / 0.44 / 0.45 | 0.40 / 0.52 / 0.46 | 0.92 / 0.85 / 0.88 | 0.68 / 0.74 / 0.71 |

**Macro-F1 and accuracy with all metadata missing** (stored P5 ensembles; `runs/p5_test/attempt_1/results.json`, `per_arm/<arm>/joint100_missing`). The P5 degradation table reports only balanced accuracy and per-class recall. These values were read during the 2026-11-29 documentation pass; nothing was re-evaluated.

| Arm (ensemble) | Macro-F1: clean → 100% missing | Accuracy: clean → 100% missing |
|---|---|---|
| dinov2/concat | 0.677 → 0.648 | 0.795 → 0.785 |
| dinov2/gated | 0.678 → 0.648 | 0.799 → 0.782 |
| dinov2/attention (proposed) | 0.678 → 0.648 | 0.793 → 0.764 |
| dinov2/concat_maskaug | 0.669 → 0.647 | 0.799 → 0.778 |
| dinov2/gated_maskaug | 0.682 → 0.656 | 0.796 → 0.778 |
| dinov2/attention_maskaug | 0.678 → 0.655 | 0.787 → 0.759 |
| dinov2/attention_relmask | 0.677 → 0.659 | 0.790 → 0.789 |
| dinov2/gated_relmask | 0.663 → 0.643 | 0.796 → 0.782 |

DINOv2 image-only (no metadata) scores 0.656 macro-F1 and 0.786 accuracy. With all metadata missing, the proposed ensemble keeps its balanced accuracy (0.685 in both conditions) but loses about 0.03 in both macro-F1 and accuracy. Its macro-F1 is then 0.008 below DINOv2 image-only, which is not significant and was not shown to be non-inferior (P5 secondary contrast: −0.008 [−0.035, +0.021], uncorrected p = 0.56). Its accuracy is about 0.02 below (0.0214 from unrounded values; descriptive, not tested).

**Reading these.**
- Melanoma precision is low for every image-based model (0.40–0.44 on test; metadata-only 0.21). Between 56% and 60% of the images they predict as melanoma are not melanoma, mostly nv and bkl.
- For the metadata arms at 50% joint degradation, the stored SD across the 5 mask draws is at most 0.011 in balanced accuracy (concat, "unknown"), so a single draw would have given the same picture.

### D. Performance by acquisition source (development out-of-fold, mean over seeds)

The table shows balanced accuracy over the classes with at least 10 images in that source; those classes differ between sources, so the values are not comparable across rows.

| Source (images) | Image-only: accuracy / balanced accuracy | Attention: accuracy / balanced accuracy | mel recall (image-only / attention) | n mel |
|---|---|---|---|---|
| rosendahl (1,760) | 0.519 / 0.490 | 0.527 / 0.496 | 0.54 / 0.52 | 287 |
| vidir_modern (2,687) | 0.669 / 0.600 | 0.684 / 0.605 | 0.60 / 0.61 | 548 |
| vidir_molemax (3,203) | 0.964 / 0.675 | 0.970 / 0.698 | **0.11 / 0.12** | 19 |
| vienna_dias (355) | 0.654 / 0.666 | 0.695 / 0.668 | 0.67 / 0.61 | 49 |

- **rosendahl is the hardest source for every model.** It holds most akiec and many bcc images. nv, bkl and df recall are lowest there. For image-only, nv recall is 0.49 against 0.67–0.98 elsewhere, bkl recall 0.50 against 0.66–0.75, and df recall 0.25 against 0.56–0.70. (mel and akiec are worse in other sources: mel in vidir_molemax, akiec in vidir_modern.) (Balanced accuracy is not compared across rows, because the listed classes differ.)
- **vidir_molemax melanomas are almost all missed** by every model: recall 0.11–0.14 across image-only, concat, attention and attention_relmask, on 19 images. The source is 94% nv, and the models apparently label its images nv.

  The models label these melanomas nv: image-only predicts nv for 48 of the 57 seed-level predictions (19 images × 3 seeds; from the P3 predictions). Image-only fails in the same way, so metadata handling does not cause this, and none of the metadata arms tested removes it.

  A source shortcut (acquisition differences visible in the images) is one possible explanation; these melanomas may also simply look like nevi. P8 tests neither cause.

### E. Melanoma sensitivity at fixed specificity (development CV, per (seed, fold) ROC)

| Arm | Sensitivity at specificity 0.80 (mean ± SD) | at 0.90 |
|---|---|---|
| DINOv2 image-only | 0.739 ± 0.028 | 0.572 ± 0.023 |
| DINOv2 concat | 0.759 ± 0.037 | 0.591 ± 0.046 |
| DINOv2 attention | 0.735 ± 0.029 | 0.566 ± 0.036 |
| ResNet-50 image-only | 0.655 ± 0.040 | 0.476 ± 0.048 |
| EfficientNet-B0 image-only | 0.690 ± 0.050 | 0.526 ± 0.051 |

Exploratory comparisons (uncorrected; folds favouring the first model, out of 5):

| Comparison | at specificity 0.80 | at specificity 0.90 |
|---|---|---|
| attention − image-only | −0.004 [−0.050, +0.042], p = 0.82 (2/5) | −0.006 [−0.064, +0.052], p = 0.79 (2/5) |
| attention − concat | −0.024 [−0.044, −0.004], p = 0.027 (0/5) | −0.024 [−0.066, +0.017], p = 0.18 (1/5) |
| concat − image-only | +0.020 [−0.018, +0.058], p = 0.22 (4/5) | +0.018 [−0.064, +0.101], p = 0.57 (3/5) |
| attention − ResNet-50 | +0.080 [+0.038, +0.122], p = 0.006 (5/5) | +0.090 [+0.043, +0.137], p = 0.006 (5/5) |
| attention − EfficientNet-B0 | +0.045 [−0.037, +0.128], p = 0.20 (5/5) | +0.040 [−0.067, +0.147], p = 0.36 (3/5) |

The operating point is set on the evaluated fold itself. These values describe how well each model ranks melanoma, not a threshold that could be deployed.

### F. Naturally incomplete records (development out-of-fold, mean over seeds)

203 images have age missing or sex/site recorded "unknown": 172 nv, 18 bkl, 8 mel (too few to report recall) and 5 bcc.

| Arm | Accuracy (subgroup / complete) | Balanced accuracy over nv and bkl (subgroup) | nv recall (subgroup) | bkl recall (subgroup) |
|---|---|---|---|---|
| image-only | 0.772 / 0.753 | 0.731 | 0.79 | 0.67 |
| concat | 0.851 / 0.770 | 0.746 | 0.92 | 0.57 |
| attention | 0.842 / 0.762 | 0.781 | 0.90 | 0.67 |
| attention_relmask | 0.798 / 0.758 | 0.714 | 0.84 | 0.59 |

On these records, concat and attention call nv much more often than image-only does: nv recall 0.92 and 0.90, against 0.79. That is the learned "unknown ⇒ nv" association at work on natural data. Here it happens to raise accuracy, because the subgroup is 85% nv. P4 and P5 showed its cost for melanomas.

### G. Case studies (development data; `figures/case_*.png`, `case_studies.csv`)

**The P6 figure images.** For each of the 7, one figure now shows:
- the 224 crop, EigenCAM and the occlusion map;
- that image's exact grouped Shapley values for the predicted class (seed-0 out-of-fold member, background A);
- its metadata and top-3 probabilities.

Examples:
- **ISIC_0026963 (melanoma).** Predicted akiec (0.51).
  - The image contributes +0.33 and site "face" adds +0.13 towards akiec. In the development pool the face is the most common akiec site, 81 of 256 (computed from the development metadata).
  - The metadata does not cause the miss. This member gives mel only 0.05, with bkl 0.44 as runner-up, and the image-only model predicts bkl in all 3 seeds.
  - The seed-1 attention member predicts mel (0.47).
- **ISIC_0026395 (bcc).** Predicted nv (0.80). The image contributes only +0.16, and age adds +0.08.
- **The confident cases** (akiec, df, vasc and bkl, p ≥ 0.999). The image carries most of the attribution: 0.94–1.00 for akiec, df and vasc, and 0.78 for bkl, whose "unknown" site and sex add +0.04 towards bkl (site +0.03, sex +0.01).

**Unknown-site melanomas** (all 6 in the development pool; seed-0 out-of-fold member, background A):
- **Effect of the site code.** The site's Shapley value pushes *away* from melanoma in all 6 (−0.039 to −0.399) and towards nv in all 6 (+0.015 to +0.149).
- **Predictions.** The member predicts melanoma for 2 of them and misclassifies 4: one as nv and three as bkl.
- **The largest case.** For ISIC_0026622, the site code removes 0.40 from p(mel), and the image is predicted bkl.

These are single-case illustrations of the P4–P6 finding, not new evidence about its size.

**Caveats**, also printed on the figures:
- The Shapley values come from one member (seed 0) and one background. P6 found a median 35–45% change in metadata values between backgrounds.
- EigenCAM is class-agnostic.
- 5 of the 7 occlusion panels are uninformative: the predictions are saturated, or no single block lowers the target probability (P6 §3).
- The 6 unknown-site melanomas come from 4 lesions.

### H. Figures for the report (`runs/p8_supplementary/figures/`)

- **Confusion matrices.** For the proposed model and the three image-only models, both pooled from development CV (`cm_cv_*`) and from the stored test ensembles (`cm_test_*`).
- **Learning curves.** Inner-fold macro-F1 by epoch for image-only, concat and attention (`learning_curves_select_macro_f1.png`).
- **Shapley shares.** Share of total |Shapley| by true class (`shapley_share_by_class.png`).
- **P4 degradation curves.** One per state, against the image-only line (`p4_degradation_{missing,unknown,unseen}.png`).
- **Case studies.** The 7 figures described in G.

### I. Data-card statistics

Summarised in [data_card.md](data_card.md) and [clinical_feature_contract.md](clinical_feature_contract.md):
- source and diagnosis-type cross-tables (data card);
- unknown/missing counts by source (data card);
- the never-active and redundant clinical columns (contract);
- the near-duplicate proxy across folds: 0 pairs ≥ 0.99, 1 pair ≥ 0.97 and 325 pairs ≥ 0.95.

### What can and cannot be concluded

1. **The extra metrics tell the same story as the primary ones.** In development CV, concat and attention differ from image-only by at most 0.03 in accuracy, macro precision, macro-F1, weighted F1 and Brier score. DINOv2 is clearly ahead of both CNNs.
   - Melanoma precision is low for every image-based model: 0.37–0.43 in CV and 0.40–0.44 on test, against 0.42 and 0.44 for the proposed model.
   - Metadata-only is far below every DINOv2 image model (post-hoc, +0.32 to +0.34 balanced accuracy).
2. **Performance varies strongly by acquisition source**, far more than between the DINOv2 fusion arms. For example, melanoma recall is 0.11–0.14 in vidir_molemax, against 0.51–0.67 in the other sources (19 vidir_molemax melanomas).
   - This is a generalisation risk of the dataset, not of the fusion method. It is possibly a source shortcut; the cause is not shown.
   - The CNNs were not analysed by source.
3. **Melanoma sensitivity at 0.80 specificity is 0.735–0.759 for the DINOv2 models**, against 0.655–0.690 for the CNNs.
   - attention − ResNet-50 is +0.08 (exploratory, p = 0.006, 5/5 folds).
   - No fusion arm beats image-only.
   - attention − concat is −0.024 at 0.80 specificity (uncorrected p = 0.027; concat ahead in all 5 folds). This is exploratory and unadjusted:
     - It is one of 10 exploratory tests in section E.
     - At 0.90 specificity the same contrast is not significant (p = 0.18; concat ahead in 4 of 5 folds).
     - It uses the P3 runs, whose balanced-accuracy attention − concat estimate was not reproduced under retraining (P7).
4. **On naturally incomplete records, concat and attention lean on "unknown ⇒ nv".** attention_relmask, which ignores "unknown", shifts less: nv recall 0.84, against 0.79 for image-only. Single unknown-site melanomas show the site code pushing them away from melanoma.
5. **Not shown:**
   - any per-source or subgroup effect on the test set (not computed; the test set is used);
   - causes of the source effect;
   - clinical relevance of the case-study maps.

### Planned items that were not run (register)

| Planned or open item (2026-11-28 audit plan unless marked) | Status |
|---|---|
| Integrated Gradients | Not run. Occlusion was used as the class-specific method (P6). |
| SHAP DeepExplainer | Replaced by exact grouped Shapley values (P6). All 16 coalitions are enumerated, so there is no coalition-sampling error, but the values still depend on the 50-row background sample (P6 §1). |
| Gate fixed at 1 / reliability-mask variants beyond P3 | Covered by the maskaug and relmask arms; no separate fixed-gate arm. |
| Per-run checkpoints and `configs/` folder | Configurations are stored inside each `results.json`. Models were rebuilt by bit-exact retraining; the proposed ensemble is saved (`artifacts/attention_ensemble/`, 2026-11-29), and since P9 also the prototype-arm ensemble (`artifacts/attention_maskaug_ensemble_p9/`, 2026-12-01). |
| `torch.use_deterministic_algorithms` | Not used. Determinism was shown empirically: every rebuild reproduced the saved predictions bit for bit. |
| `docs/experiment_protocol.md` | Not written as a separate file. The pre-registrations are inline in this document, and the P5 protocol is in `p5_test_protocol.md`. |
| Fine-tuning, 518 px input | Fine-tuning not run (CPU only); see synopsis_errata.md C1 and C6. 518-px frozen DINOv2 features were run in P9, in development CV only; P10 (a post-hoc second use of the test split) extracted 518-px test features and evaluated the P9 prototype ensemble on test. |
| Matched-capacity fusion arms | Partly. attention_noclin is a same-capacity, no-metadata control for attention (P3); there is none for concat or gated. Listed as a limitation in README.md. |
| Visual inspection of near-duplicate pairs | Not done; it is a team action. |
| Per-feature degradation at 25 / 50 / 75% (E7) | Partly. P4 degraded age, sex and site jointly at 25 / 50 / 75 / 100% (12 conditions), and one field at a time only at 100% (7 conditions; 19 in all). |
| The prototype's default recoding of "unknown" as missing (not in the audit plan; open item) | Evaluated out-of-fold on the naturally incomplete development records in the P8 addendum (added 2026-11-30), for the P5 ensemble only; not evaluated on test in P5. P10 evaluated it on test for both prototype ensembles (exploratory; a second use of the test split; 48 affected images). |

## P8 addendum: plan (written 2026-11-30, before the run; post-hoc and descriptive)

**Why.** Two questions left open after P8:
1. **The prototype's default recoding.** `scripts/diagnose.py` recodes sex or site recorded as "unknown" to missing by default (README.md, "Single-case prototype"). This was evaluated neither on test nor on the naturally incomplete development records. The proposed model was trained without masking augmentation, so its `__MISSING__` columns were never active in training (clinical_feature_contract.md). What the recoding does to its predictions is therefore an empirical question.
2. **Source, within the same lesion.** Melanomas from vidir_molemax are almost all missed (P8 §D). While checking the data card, 6 development melanoma lesions were found with images from both vidir_modern and vidir_molemax. They allow a small comparison of the two sources on the same lesions. Their predictions had not been looked at when this plan was written.

**Data.** Development pool only; the test set is not read. Nothing is trained.

**A1. The recoding on natural records.**
- **Records.** The development images with sex or site recorded "unknown". The 7 images with only age missing are not changed by the recoding and are left out.
- **Model.** The saved attention ensemble (`artifacts/attention_ensemble/`). Each image is scored only by the 3 members of its own outer fold. Those members held the image out of training and of early stopping, so every prediction is out-of-fold.
- **Integrity gate.** With the recorded metadata, every fold-k member must reproduce its saved P3 out-of-fold probabilities (`runs/p3_fusion/attention/predictions.csv`) exactly, for every image of fold k. If any member fails, the run stops and writes nothing.
- **Conditions.** The recorded metadata, and the prototype's recoding (sex or site "unknown" becomes missing, as in `prepare_metadata`; nothing else changes).
- **Outputs**, per seed and then the mean over the 3 seeds:
  - accuracy, and recall for nv and bkl;
  - the number of mel and bcc images classified correctly (too few for recall);
  - the share of images whose predicted class changes;
  - the mean change in p(nv) and in the true-class probability.

  DINOv2 image-only (P3 predictions on the same images) is shown for reference.

**A2. Within-lesion source comparison.** For the 6 lesions, the P3 out-of-fold mel probability and predicted class of each image (image-only and attention; per seed, and the mean over seeds), grouped by source.

**Reading.** Everything is descriptive. No test is run, and no pre-registered conclusion can change.
- A1's records are mostly nv (P8 §F), so accuracy on them mostly reflects nv recall. The few melanomas cannot show whether the recoding helps melanoma detection.
- A2 has 6 lesions. It can show whether the same lesion is recognised in one source and missed in the other, but not why.

**Output.** `scripts/run_p8_addendum.py` writes `runs/p8_addendum/` (`results.json` with the environment record, and `predictions.csv`) and refuses to overwrite it.

## P8 addendum: results (`runs/p8_addendum/`, code `e9779b1`)

### Run record

- One run at clean commit `e9779b1` (4 torch threads), with the plan committed before it (`a106573`). Development data only; nothing trained.
- **Integrity gate passed.** All 15 members reproduce their saved P3 out-of-fold probabilities exactly (largest difference 0.0, over 24,015 member-image pairs).
- **Departures from the plan:** none. Before the run, a reviewer found no defect; two reporting details were added (the predicted class of the seed mean in A2, and unrounded per-seed values).

### A1. The prototype's recoding on naturally incomplete records (out-of-fold, mean over 3 seeds)

196 development images have sex or site recorded "unknown": 167 nv, 18 bkl, 6 mel and 5 bcc. The unknown field is the site for 149, the sex for 10 and both for 37.

| Condition | Accuracy | nv recall | bkl recall | mel correct (of 6) | bcc correct (of 5) |
|---|---|---|---|---|---|
| Attention, recorded metadata | 0.852 | 0.90 | 0.67 | 1.7 | 3.3 |
| Attention, "unknown" recoded as missing (prototype default) | 0.759 | 0.78 | 0.59 | 3.3 | 4.0 |
| DINOv2 image-only (reference) | 0.779 | 0.79 | 0.67 | 3.7 | 4.3 |

- **What the recoding changes.** It changes the predicted class of 12% of these images (10%–14% by seed). On average p(nv) falls by 0.088 and the true-class probability by 0.076.
- **Melanomas.** The counts are small and vary by seed: correct melanomas per seed are 2, 1, 2 (recorded), 5, 2, 3 (recoded) and 2, 5, 4 (image-only).

**Reading.**
- **The recoding removes the "unknown ⇒ nv" lean.** nv recall falls from 0.90 to 0.78, about the image-only level (0.79), and more of the 6 melanomas are classified correctly (3.3 against 1.7, mean over seeds).
- **Against the recorded metadata, the costs hold in every seed:** correct predictions 150 / 141 / 155 against 170 / 163 / 168, and the mean true-class probability falls from 0.815 to 0.738.
- **Against image-only, the differences are small.** bkl recall is lower (0.59 against 0.67; 10.7 against 12 of 18 images; lower in 2 of 3 seeds, equal in the third). Accuracy is lower on average (0.759 against 0.779, about 4 of 196 images), but only in 1 of 3 seeds (150 / 141 / 155 against 150 / 155 / 153). The mean true-class probability is the same (0.738 against 0.739).
  - Equality is not expected: 159 of the 196 recoded records still carry age and the other recorded field (the 37 with both fields unknown also lack age, so after recoding they carry no metadata), and image-only is a separately trained network.
  - The model never saw a missing sex or site in training, so the "missing" code reaches it through untrained weights (clinical_feature_contract.md). This may contribute, but was not tested.
- **Neither setting is clearly better** on these records: the recorded "unknown" helps accuracy because the records are 85% nv, and the recoding helps the few melanomas at the cost of more melanoma calls on non-melanomas (32.7 per seed on average, against 12.7 with the recorded metadata and 26.7 for image-only; almost all of them nv). With 6 melanomas, nothing can be concluded about melanoma detection.

### A2. Melanoma lesions imaged in both vidir_modern and vidir_molemax (P3 out-of-fold predictions)

6 lesions, one vidir_molemax image each (6 of the 19 development vidir_molemax melanomas). "Recognised" means that mel is the predicted class of the mean over the 3 seeds.

| Lesion (fold) | vidir_modern images recognised as mel: image-only / attention | vidir_molemax image: mean p(mel), image-only / attention | vidir_molemax image: predicted, image-only / attention |
|---|---|---|---|
| HAM_0000492 (1) | 2 of 2 / 2 of 2 | 0.00 / 0.00 | nv / nv |
| HAM_0000871 (3) | 0 of 2 / 0 of 2 | 0.00 / 0.03 | vasc / nv |
| HAM_0002534 (2) | 0 of 2 / 2 of 2 | 0.04 / 0.31 | nv / nv |
| HAM_0003194 (2) | 0 of 1 / 0 of 1 | 0.27 / 0.08 | nv / nv |
| HAM_0004979 (4) | 1 of 2 / 1 of 2 | 0.01 / 0.02 | nv / nv |
| HAM_0005481 (0) | 2 of 2 / 2 of 2 | 0.04 / 0.15 | nv / nv |

- **Every vidir_molemax image is missed** by both models (mean p(mel) at most 0.31). Across the 3 seeds, 1 of 18 image-only and 1 of 18 attention predictions for these images are mel.
- **The same lesions are recognised in a vidir_modern image** in 3 of 6 lesions by image-only and 4 of 6 by attention.

**Reading.** On the same lesions, the vidir_molemax image is missed where a vidir_modern image is often recognised. This is consistent with an acquisition difference between the two sources affecting the image model, and it does not involve metadata. It is not proof: there are only 6 lesions, and the images were not inspected for differences in timing, magnification or lesion appearance.

### What can and cannot be concluded

- The prototype's default recoding trades nv and bkl recall for less "unknown ⇒ nv" bias. It was evaluated out-of-fold on 196 development records only, and not on test. (P10 later evaluated it on test, descriptively; see P10.)
- The within-lesion comparison supports, but cannot establish, a source effect behind the vidir_molemax melanoma misses (P8 §D).
- Both analyses are post-hoc and descriptive, and change no pre-registered conclusion.

## P9 — Improvement study: plan (approved by the user 2026-11-30; committed before any P9 code was written or run)

**Why.** The goal is higher performance for the final report and a better prototype.
- P3b showed that the image backbone matters far more than fusion: DINOv2 beat the CNN baselines by 9–10 points of balanced accuracy, while attention fusion added +0.007.
- Three image-side and training choices were never tested: the input resolution (224 px, a centre crop that keeps about 57% of each image), the pooled representation (the CLS token only) and the training recipe (one untuned recipe for every arm).
- **Balanced accuracy, not plain accuracy, is the target.** nv is 67% of the images, so plain accuracy mostly rewards calling lesions nv (synopsis_errata.md C10). The models already target balanced accuracy, through their class-weighted loss. Plain accuracy is still reported, and Stage A shows the operating point that maximises it.

**What this study cannot do.** The test set was used once, in P5, and is spent.
- No P9 model is evaluated on it, and no test-partition features are extracted. P5 remains the project's held-out result.
  - *Later (2026-12-01): P10 departed from this commitment by the owner's decision; see p10_test_protocol.md §0 and P10.*
- P9 numbers are development cross-validation estimates and are always labelled as such. The prototype states that a P9 ensemble has no held-out result.
- A new held-out claim needs an external dataset (Stage E: optional, planned and approved separately).

**Transparency note (what was seen before this plan was final).**
- A DINOv2 timing probe on 8 development images (the first 8 rows of train.csv): 224 px 0.28 s/image, 518 px 1.86 s/image. No labels were read.
- During the plan review, reviewers ran read-only probes on development data:
  - timing runs;
  - a rebuild of P3 members, which reproduced the saved P3 probabilities exactly;
  - PyTorch's label-smoothing semantics;
  - inner-fold balanced accuracy and macro-F1 across τ for the P3 arms on the current features. Balanced accuracy rose with τ while macro-F1 fell.

  That last probe is why τ is descriptive only below. No result for any new feature set or recipe has been seen.

**Data and protocol.** As in P3:
- the development pool only (train + validation: 8,005 images, 5,976 lesions);
- the committed 5 lesion-grouped folds; seeds 0, 1 and 2;
- outer fold *k* is evaluated; inner fold (*k*+1) mod 5 is used for early stopping and for every selection. Nothing is selected on an outer fold.
- Inner-fold scores are optimistic, because the same fold sets the early-stopping epoch (P3: +0.021 to +0.034 macro-F1). They only rank candidates and are never reported as performance.

**Arms.** The P3 configurations of fusion_image (image-only), concat, attention and attention_maskaug.
- attention_maskaug is **pre-declared as the prototype arm**. The prototype recodes "unknown" or blank sex and site as missing (the user's decision, 2026-11-30), and only masking-augmented models were trained on missing inputs.
- Its expected benefit is small (P4, all metadata missing: +0.008 balanced accuracy). On clean data, attention_maskaug and attention differ by −0.001 in balanced accuracy and −0.010 in macro-F1 (P3).

### Stage A — on the current features (no new extraction)

- **A0. Integrity gate.** Rebuild the P3 members of the 4 arms (`runs/p3_fusion/<arm>`) with the P9 runner at its reviewed commit, loading F0 through the new feature loader. For every (fold, seed), the image_id order must be identical and the largest absolute probability difference must be exactly 0.0, or the study stops. These runs are reused as the (F0, P3 recipe) cell of the factorial below.
- **A1. Operating-point table (descriptive; no selection).** Re-score the outer folds at fixed τ ∈ {−1, −0.5, −0.25, 0, 0.25, 0.5, 1}. The adjusted member probability is softmax(log *p* − τ · log π_k), where π_k is the class frequency in fold *k*'s training rows.
  - The table reports balanced accuracy, macro-F1, plain accuracy and melanoma recall.
  - With the class-weighted loss, τ = 0 is the balanced-accuracy rule, the headline; τ = −1 undoes the weighting and is the plain-accuracy operating point; τ = 1 corrects for the class prior twice.
  - Decision metrics use the adjusted argmax. AUROC, ECE, Brier and log loss use the unadjusted probabilities.
- **A2. Recipe grid.** Four recipes: learning rate {3e-4, 1e-3} × weight decay {1e-4, 1e-2}. Everything else stays as in P3 (AdamW, batch 128, up to 100 epochs, patience 12, class-weighted loss, early stopping on inner macro-F1). The P3 recipe (1e-3, 1e-4) is one of the 4. The recipe is passed into `fit_member` as an argument, and the `RECIPE` constant used by P3–P5 is unchanged.

### Stage B — new image features (development images only)

- **B0. Extraction.** Frozen DINOv2 ViT-B/14 at the pinned revision (provenance.md).
  - **Outputs.** For each image and view: CLS = `last_hidden_state[:, 0]` and patch mean = `last_hidden_state[:, 1:].mean(1)`. dinov2-base has no register tokens. Both come from the same forward pass and are stored as 1,536 float32 values.
  - **Views.** A view is the PIL image flipped *before* the processor.
  - **Image list.** No partition option. The image list is `image_manifest_train.csv` + `image_manifest_validation.csv`, and the extractor asserts that its 8,005 IDs equal those of `cv_folds.csv`. It never globs the image folder.
  - **Files.** New files carry a new prefix (`dinov2mv_`). The writer refuses any existing target and never reopens an existing file for writing. Progress files live outside the tracked folders.
  - **Manifests** record the revision, the weights' SHA-256, the processor settings, library versions, batch size, threads, the view definition and the output hashes.
  - **Extraction units, in this order** (times at the probe speed, so lower bounds):
    1. 224 px, as now (shortest edge 256, crop 224; about 57% of the image), original view: 0.6 h.
    2. 224 px at the same 75% coverage as 518 px (shortest edge 224, crop 224), original view: 0.6 h.
    3. 518 px (shortest edge 518, crop 518; about 75% of the image), original view: 4.1 h.
    4. 224 px as now, three flip views: 1.9 h.
  - **Gate.** The original-view CLS of unit 1 must reproduce the committed `dinov2_{train,validation}_embeddings.npy`. Those files are first checked against their provenance.md SHA-256. The gate runs on the first 64 images before the long runs, and on all 8,005 when unit 1 ends. 0.0 is expected; any non-zero difference up to 1e-4 is disclosed; anything larger stops the study. The recomputed CLS is used only for this gate and inside F1–F3: F0 always loads the committed file.
  - **Machine.** Run on mains power with Windows Update paused and OneDrive sync off. The extractor logs s/image and an estimated finish time. Re-plan if the sustained speed is more than 30% below the probe.
- **B1. Feature sets.** Built in memory from the extraction files; views are averaged at the feature level in a fixed order.

  | Set | Resolution | Coverage | Representation | Views |
  |---|---|---|---|---|
  | F0 | 224 | 57% | CLS (the committed features) | 1 |
  | F1 | 224 | 57% | CLS + patch mean | 1 |
  | F2 | 224 | 57% | CLS + patch mean | 4 (mean) |
  | F3 | 224 | 75% | CLS + patch mean | 1 |
  | F4 | 518 | 75% | CLS | 1 |
  | F5 | 518 | 75% | CLS + patch mean | 1 |

  Each change can be read separately:
  - F1 − F0: the patch mean;
  - F2 − F1: the flip views;
  - F3 − F1: coverage at equal resolution;
  - F5 − F3: resolution at equal coverage;
  - F5 − F4: the patch mean at 518 px.

  The synopsis planned "518 × 518" (errata C1). A centre crop is kept because resizing the whole 4:3 image to a square would distort it.
- **Committed outputs.** The arrays that F1, F2, F3 and F5 load are committed: train and validation files, each at most 39.3 MB, about 196 MB in total. Per-view raw arrays stay local, with their SHA-256 in the manifests. The public repository grows by about 250 MB including the predictions.

### Stage C — the full factorial and the final procedure (the headline P9 estimate)

- **Runs.** Every (feature set × recipe) pair runs for every arm and all 15 (fold, seed) cells, so every candidate is a complete experiment. That is 6 × 4 = 24 candidates per arm.
- **Recorded per run:** outer probabilities (compressed .npz), and inner-fold balanced accuracy and macro-F1 at τ = 0. Every run uses the `run_cv` format, so `compare()` is reused unchanged.
- **Selection.** For each arm and outer fold *k*, choose the candidate with the highest mean of inner balanced accuracy and inner macro-F1, averaged over the 3 seeds. Apply it to all three seeds' members.
  - The criterion matches the decision rule, which needs both metrics.
  - Ties go to the simpler candidate: lower F index, then the P3 recipe.
- **Estimate.** The selected candidates' outer-fold predictions form the P9 procedure's estimate.
- **Estimand.** "Does running this selection procedure beat the untuned P3 configuration?" The P3 configuration is itself a candidate. The procedure says nothing about which change helped; the secondary contrasts describe that.
- **Primary comparisons** (development CV; corrected resampled t-test on the 5 seed-averaged fold-level differences, df = 4; Holm across the 2 comparisons within each metric; the P3 decision rule: intersection–union on balanced accuracy and macro-F1, smallest effect of interest 0.02):
  1. P9 attention procedure − P3 attention;
  2. P9 concat procedure − P3 concat (the best P3 arm).
- **Secondary (exploratory).** Mean differences with 95% CIs; p-values may be listed but carry no significance language, and no secondary result becomes a claim.
  - P9 attention − P9 image-only and P9 attention − P9 concat (H1 with the improved pipeline);
  - P9 attention_maskaug − P3 attention_maskaug;
  - the feature-set contrasts listed in B1 (P3 recipe, per arm);
  - recipe effects (appendix table).
- **Never quoted as performance:** the best candidate's own outer score (winner's curse). Candidates are listed in a fixed order.
- **Descriptive:**
  - plain accuracy;
  - melanoma recall, and melanoma sensitivity at 0.80 specificity;
  - macro AUROC and ECE;
  - melanoma recall in vidir_molemax, the P8 §D failure mode;
  - a 3-seed out-of-fold ensemble per outer fold. This is a weaker proxy for the 15-member ensemble, which has no out-of-fold estimate.
- **Expectations, stated before the run** (directional only): the image changes (patch mean, coverage, resolution) help more than the recipe; τ > 0 raises rare-class recall and balanced accuracy but lowers macro-F1 and plain accuracy, and τ < 0 does the reverse.
- **Power.** An "improvement" needs Holm-significant gains on both metrics with df = 4. For a true 2-point gain on both, the chance is about 3–27% (fold-difference SD 0.010–0.018); for 4 points, about 38–98%. "Equivalent" is out of reach unless the fold-difference SD is below about 0.01. The write-up therefore leads with the mean difference and its 95% CI.

### Stage D — the prototype

- **Configuration.** Fix one configuration for attention_maskaug: the candidate with the highest mean (over all 15 cells) of inner balanced accuracy and inner macro-F1. This configuration's own CV score is optimistic, because every fold served as an inner selection fold, so it is never quoted. The prototype quotes the Stage C nested estimate for attention_maskaug.
- **Members.** Its 15 members are that candidate's factorial runs. Each saved member must reproduce its out-of-fold predictions exactly (0.0). They are saved to `artifacts/attention_maskaug_ensemble_p9/` with a hashed manifest. The manifest records:
  - the feature pipeline (resolution, crop, representation, views and their definition);
  - the out-of-fold predictions file used for the consistency check;
  - the caveats.
- **`scripts/diagnose.py`:**
  - **Caveats** come from the manifest. The P5 sentence is printed only for `artifacts/attention_ensemble`; a unit test checks that a P9 manifest never prints it.
  - **Development-image check.** Detection keeps the 224-px original-view CLS match (unchanged). The consistency check feeds the P9 feature of a matched image to the held-out member of its fold and compares the result with the stored out-of-fold probabilities.
  - **Explanation geometry.** EigenCAM derives its patch grid from the token count, and occlusion derives its block edges from the input size. The 224-px defaults and tests are unchanged, and new tests cover the new sizes.
  - **Occlusion** uses the same view set as the prediction (each block greyed in every view), and its reference probability is the reported one.
  - **Cost.** At 518 px a report needs about 65 DINOv2 passes, about 2 min against about 18 s now.
- **Switching rule, fixed now.** The P9 ensemble becomes the prototype default only if all of these hold:
  - its Stage C mean differences against P3 attention_maskaug are positive on both primary metrics, with the balanced-accuracy difference at least 0.02;
  - melanoma recall falls by at most 0.02;
  - the user accepts the slower reports.

  Otherwise the current ensemble stays the default, and the P9 ensemble is available with `--ensemble`.
- **Explanations.** The P6 faithfulness results describe the 224-px P3 model only. The report says P9 explanations were not re-tested; re-running P6's check at 518 px would take about 6 h and is not part of this plan.

### Stage E — external validation (optional; separate plan and approval)

A one-shot, P5-style comparison of the P5 and P9 ensembles on dermoscopic images that are not in HAM10000 (candidate: the BCN20000 images of the ISIC 2019 training set).
- That archive also contains all of HAM10000, including the spent test images. Only non-HAM10000 entries may be extracted, selected from the metadata before unzipping.
- Images whose ISIC ID or SHA-256 matches HAM10000 are excluded and counted.
- Class and site mappings, the download size and the licence are settled in that plan.

### Integrity

- **Order:**
  1. This plan is committed.
  2. Extractor code review.
  3. Extraction and gate.
  4. Features and manifests committed.
  5. Runner and selector code review, with findings as a dated amendment.
  6. A0.
  7. The factorial runs.
  8. Raw results committed.
  9. Stage D code review.
  10. The prototype artifact committed.
  11. The write-up.
  12. The audit.
- **Frozen by this plan:** the grids, the candidate sets and the selection rule. Any change after outer-fold results have been printed is a dated amendment labelled post-hoc, listing which results had been seen.
- **Runners** refuse a dirty tree and refuse to overwrite. They check every feature file against its manifest SHA-256 and record the feature hashes, the extraction commit, the recipe and τ. They use 4 torch threads and tee their console output to `runs/console_logs/`.
- **Test isolation.** No P9 code opens a test-partition file. The P5 record and `run_test.py` are untouched. The existing unit test `TestRealData` reads test.csv and the test features for shape checks only; any full-suite run during P9 is disclosed.

### Compute (measured on this CPU, 4 threads; lower bounds)

- **Extraction:** about 7.3 h (0.6 + 0.6 + 4.1 + 1.9).
- **Training:** 24 candidates × 15 cells × 4 arms = 1,440 runs, of which A0 provides 60. Mean times per run (P3 log): image-only 8.5 s, concat 9.5 s, attention 19.0 s, attention_maskaug 20.5 s. About 5.5 h.
- **Stage D:** under 1 h.
- **In total** about 13 h of compute, over two or three sessions. Anything else using the CPU makes it slower.

### What the report will say (fixed now)

- **"Improvement" in a primary comparison:** "On development cross-validation, the tuned pipeline improved [arm] by X (95% CI …); this was not tested on held-out data."
- **"Inconclusive":** "The tuned pipeline changed [arm] by X (95% CI …); the study could not confirm an improvement." The P5 test numbers remain the project's held-out result either way.
- **"Worse":** reported as such.
- **In every case:** the P9 numbers are never placed in the same table as the P5 test numbers without the label "development CV".

### Considered and not included

| Option | Reason |
|---|---|
| DINOv2 ViT-L/14 | Needs a download of about 1.2 GB (approval) and about 3× the compute. Possible follow-up. |
| Fine-tuning DINOv2 | CPU only. |
| Label smoothing | With class weights, PyTorch spreads the smoothing mass towards rare classes, so it would not be plain smoothing. It would also double the grid. |
| Choosing τ for the headline | It raises balanced accuracy and lowers macro-F1, against the decision rule. τ is reported as a table instead. |
| Flip views as extra training rows | Multiplies training time by the number of views. |
| 518 px flip views | +4.1 h; the 224-px flip contrast (F2 − F1) estimates the effect of views more cheaply. |
| Per-class thresholds | Many parameters on small inner folds; prone to overfitting. |
| Gated arm | Close to attention in P3; budget. |
| Melanoma alert threshold | Clinically useful, but it needs its own validation; possible follow-up. |

### P9 amendment 1 (2026-11-30; after the extractor and runner reviews, before any P9 training run)

No P9 model has been trained and no P9 result has been seen.

**Reviews.**
- **Extractor** (3 lenses with skeptics, before any extraction). Real-model checks on development images only: the new featurizer reproduces the committed CLS exactly (0.0 on 8 images, and on 200 images through the extractor). Fixes applied in `bcf64f4`:
  - resume keyed to the code's SHA-256;
  - final-array checks, including the gate over every row;
  - batch size 2 and 4 threads fixed;
  - image-file-to-ID check;
  - a full console log;
  - the flip views' manifests committed.
- **Runner and selector** (3 lenses with skeptics). Synthetic checks only. With default arguments the P3 training path is unchanged, and computing inner-fold predictions does not change the outer probabilities. Fixes applied before any run:
  - F0 is hash-checked against provenance.md and goes through the feature loader in A0;
  - the extraction commits and manifest hashes are recorded;
  - every stage refuses uncommitted or modified feature files;
  - the factorial refuses if the training code changed since the A0 gate;
  - only complete experiments count as finished;
  - the analysis refuses dirty or mismatched records and stops if any comparison is skipped, and it writes its outputs only after every check has passed;
  - the candidate table carries a winner's-curse note;
  - denominators and SDs are added to the descriptive outputs.
- **Order.** The runner review took place while the extraction was still running, earlier than the plan's order. A0 runs only after the features are committed, as planned.

**Choices the plan left open, fixed now.**
- **Recipe tie order:** R1 (the P3 recipe), R2 (weight decay 1e-2), R3 (learning rate 3e-4), R4 (both).
- **Recipe effects** (secondary, appendix) are reported at F0 for each arm.
- **Prediction storage.** Outer-fold probabilities are stored as float32 in `predictions.npz`; metrics are computed in float64 before rounding.
- **Stage D's exact-reproduction gate:** a rebuilt member's probabilities, cast to float32, must equal the stored values exactly, with the same image order.

**Disclosures.**
- **Extraction unit 1.** The gate held at exactly 0.0 on all 8,005 images. The speed was 0.38 s/image against 0.28 s in the probe, about 34% more time per image. That changes the schedule, not the design.
- **Full test suite.** It was run once in the main checkout during P9 development (99 tests, at `bcf64f4`). It includes `TestRealData`, which reads `test.csv` and the test-partition features for shape checks only; no model output or metric is computed.

## P9 — Improvement study: results (`runs/p9_improvement/`; code `40f5979`; raw record `bc37e07`)

All P9 numbers are **development cross-validation** (5 lesion-grouped folds × 3 seeds). The test set was not used; P5 remains the project's held-out result.

### Run record

- **Extraction** (`bcf64f4`; features committed in `d43e980`). DINOv2 features of the 8,005 development images:
  - s224c224 orig: 1.0 h;
  - s256c224 hflip: 0.8 h;
  - s256c224 hvflip: 1.0 h;
  - s256c224 orig: 0.8 h;
  - s256c224 vflip: 0.9 h;
  - s518c518 orig: 6.1 h;
  - the reproduction gate held at exactly 0.0 on all 8,005 images (unit s256c224, original view).
  - Sustained speed was slower than the timing probe (224 px: 0.35–0.52 s/image against 0.28; 518 px: 2.75 s/image overall, 2.86 on train and 2.35 on validation, against 1.86).
  - For 518 px this is about 32% below the probe speed (48% more time per image), past the plan's re-plan threshold ("more than 30% below the probe"). The s224c224 view (0.44 s/image) and the s256c224 hvflip view (0.47) were also past it.
  - The extraction continued unchanged, which changed the schedule only.
- **A0 gate passed.** Rebuilt through the P9 code, all four P3 arms reproduce `runs/p3_fusion` exactly, for every seed and fold (largest difference 0.0).
- **Factorial.** 96 experiments (6 feature sets × 4 recipes × 4 arms, 15 runs each; 1,440 runs), all at commit `40f5979`. The 4 F0_R1 experiments are the A0 rebuilds, so the factorial stage ran 92.
  - The run was interrupted once, at about 05:01, when the process ended with the session (no error was logged).
  - 51 of those 92 experiments were complete and intact. The interrupted experiment had written nothing.
  - The stage resumed at 05:06 and re-ran that experiment from the start (training is deterministic).
- **Departures from the plan:**
  - the runner review took place before the features were committed (amendment 1);
  - the extraction speed passed the plan's re-plan threshold, and no re-plan was made (above);
  - the interruption above.
  - Nothing in the design, the grids or the selection rule changed.

### Primary comparisons (pre-registered; Holm across the 2 within each metric; intersection–union rule, SESOI 0.02)

| Comparison | Balanced accuracy | Holm p | Macro-F1 | Holm p | Decision |
|---|---|---|---|---|---|
| P9 attention − P3 attention | +0.044 [+0.002, +0.085] | 0.089 | +0.046 [+0.028, +0.064] | 0.004 | **inconclusive** |
| P9 concat − P3 concat | +0.034 [-0.032, +0.099] | 0.230 | +0.044 [-0.011, +0.099] | 0.090 | **inconclusive** |

### Stage C choices (per arm and outer fold; selected on inner folds only)

| Arm | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| image-only | F5_R3 | F5_R2 | F5_R2 | F5_R3 | F2_R4 |
| concat | F5_R3 | F5_R4 | F5_R4 | F5_R3 | F2_R4 |
| attention (proposed) | F5_R4 | F5_R3 | F5_R3 | F5_R3 | F2_R1 |
| attention_maskaug (prototype arm) | F5_R2 | F5_R3 | F5_R3 | F5_R4 | F2_R4 |

F5 = 518 px, CLS + patch mean; F2 = 224 px, CLS + patch mean, mean of 4 flip views. Recipes: R1 = P3 (lr 1e-3, wd 1e-4), R2 = wd 1e-2, R3 = lr 3e-4, R4 = both.

### P3 against the P9 procedure (development CV, mean over 15 runs; descriptive)

| Metric | image-only | concat | attention (proposed) | attention_maskaug (prototype arm) |
|---|---|---|---|---|
| Balanced accuracy | 0.624 → 0.664 | 0.645 → 0.679 | 0.631 → 0.674 | 0.630 → 0.660 |
| Macro-F1 | 0.590 → 0.635 | 0.614 → 0.658 | 0.602 → 0.648 | 0.592 → 0.639 |
| Accuracy | 0.754 → 0.787 | 0.772 → 0.799 | 0.764 → 0.787 | 0.755 → 0.789 |
| Macro AUROC | 0.936 → 0.950 | 0.944 → 0.956 | 0.932 → 0.947 | 0.932 → 0.947 |
| ECE | 0.128 → 0.101 | 0.104 → 0.091 | 0.143 → 0.119 | 0.136 → 0.123 |
| Melanoma recall | 0.576 → 0.580 | 0.584 → 0.588 | 0.575 → 0.601 | 0.590 → 0.581 |
| Melanoma sensitivity at 0.80 specificity | 0.739 → 0.775 | 0.759 → 0.785 | 0.735 → 0.770 | 0.736 → 0.775 |
| vidir_molemax melanoma recall (19 images × 3 seeds) | 0.105 → 0.158 | 0.123 → 0.123 | 0.123 → 0.228 | 0.105 → 0.140 |
| 3-seed ensemble per outer fold: balanced accuracy | 0.635 → 0.674 | 0.654 → 0.687 | 0.646 → 0.676 | 0.640 → 0.669 |

### What changed the numbers (secondary; exploratory, uncorrected; recipe R1)

Balanced-accuracy difference [95% CI] for each one-factor contrast:

| Contrast | What it isolates | image-only | concat | attention (proposed) | attention_maskaug (prototype arm) |
|---|---|---|---|---|---|
| F1 − F0 | patch mean (224 px) | +0.007 [-0.003, +0.018] | +0.003 [-0.023, +0.030] | +0.003 [-0.010, +0.016] | +0.003 [-0.057, +0.062] |
| F2 − F1 | 4 flip views (224 px) | +0.018 [-0.009, +0.046] | +0.004 [-0.053, +0.062] | +0.010 [-0.022, +0.042] | -0.000 [-0.029, +0.029] |
| F3 − F1 | coverage 57% → 75% (224 px) | -0.010 [-0.055, +0.035] | -0.012 [-0.053, +0.029] | -0.013 [-0.043, +0.016] | -0.009 [-0.058, +0.041] |
| F5 − F3 | resolution 224 → 518 px (75% coverage) | +0.046 [+0.019, +0.073] | +0.046 [+0.009, +0.082] | +0.051 [+0.032, +0.071] | +0.035 [-0.023, +0.093] |
| F5 − F4 | patch mean (518 px) | +0.001 [-0.016, +0.017] | +0.005 [-0.011, +0.020] | +0.003 [-0.019, +0.025] | -0.002 [-0.039, +0.035] |

Recipe effects at F0 (balanced accuracy, vs R1; appendix):

| Recipe | image-only | concat | attention (proposed) | attention_maskaug (prototype arm) |
|---|---|---|---|---|
| R2 − R1 | +0.003 [+0.001, +0.005] | -0.004 [-0.028, +0.020] | +0.005 [-0.016, +0.025] | +0.001 [-0.039, +0.042] |
| R3 − R1 | +0.002 [-0.015, +0.020] | -0.003 [-0.023, +0.016] | -0.004 [-0.018, +0.010] | +0.001 [-0.025, +0.026] |
| R4 − R1 | +0.004 [-0.004, +0.011] | +0.001 [-0.038, +0.040] | -0.000 [-0.026, +0.026] | -0.005 [-0.028, +0.017] |

### Secondary: fusion with the improved pipeline (H1) and the prototype arm

| Comparison | Balanced accuracy | Macro-F1 |
|---|---|---|
| p9_attention − p9_fusion_image | +0.010 [-0.017, +0.037] | +0.013 [-0.003, +0.028] |
| p9_attention − p9_concat | -0.004 [-0.026, +0.017] | -0.009 [-0.026, +0.008] |
| p9_attention_maskaug − p3_attention_maskaug | +0.030 [-0.036, +0.095] | +0.046 [-0.015, +0.108] |

### A1. Operating points of the P3 attention members (fixed τ; descriptive; no selection)

| τ | Balanced accuracy | Macro-F1 | Accuracy | Melanoma recall |
|---|---|---|---|---|
| -1.00 | 0.578 | 0.604 | 0.793 | 0.462 |
| -0.50 | 0.611 | 0.612 | 0.784 | 0.531 |
| -0.25 | 0.623 | 0.609 | 0.774 | 0.553 |
| +0.00 | 0.631 | 0.602 | 0.764 | 0.575 |
| +0.25 | 0.641 | 0.597 | 0.754 | 0.591 |
| +0.50 | 0.647 | 0.588 | 0.741 | 0.606 |
| +1.00 | 0.658 | 0.564 | 0.713 | 0.628 |

### Appendix: every candidate's own outer-fold balanced accuracy (fixed order; descriptive)

The best value in this table is optimistically biased (winner's curse) and is not a performance estimate; the P9 estimate is the Stage C procedure above.

| Candidate | image-only | concat | attention (proposed) | attention_maskaug (prototype arm) |
|---|---|---|---|---|
| F0_R1 | 0.624 | 0.645 | 0.631 | 0.630 |
| F0_R2 | 0.627 | 0.641 | 0.635 | 0.631 |
| F0_R3 | 0.626 | 0.642 | 0.627 | 0.631 |
| F0_R4 | 0.628 | 0.646 | 0.631 | 0.625 |
| F1_R1 | 0.631 | 0.648 | 0.634 | 0.633 |
| F1_R2 | 0.629 | 0.643 | 0.631 | 0.637 |
| F1_R3 | 0.631 | 0.642 | 0.637 | 0.626 |
| F1_R4 | 0.631 | 0.644 | 0.643 | 0.636 |
| F2_R1 | 0.650 | 0.653 | 0.643 | 0.632 |
| F2_R2 | 0.643 | 0.654 | 0.652 | 0.641 |
| F2_R3 | 0.649 | 0.651 | 0.656 | 0.639 |
| F2_R4 | 0.654 | 0.653 | 0.651 | 0.634 |
| F3_R1 | 0.621 | 0.636 | 0.620 | 0.624 |
| F3_R2 | 0.621 | 0.634 | 0.629 | 0.627 |
| F3_R3 | 0.628 | 0.640 | 0.630 | 0.630 |
| F3_R4 | 0.623 | 0.640 | 0.632 | 0.630 |
| F4_R1 | 0.666 | 0.677 | 0.669 | 0.661 |
| F4_R2 | 0.662 | 0.664 | 0.663 | 0.666 |
| F4_R3 | 0.672 | 0.679 | 0.672 | 0.662 |
| F4_R4 | 0.671 | 0.679 | 0.672 | 0.666 |
| F5_R1 | 0.667 | 0.682 | 0.672 | 0.659 |
| F5_R2 | 0.667 | 0.680 | 0.673 | 0.662 |
| F5_R3 | 0.669 | 0.688 | 0.679 | 0.669 |
| F5_R4 | 0.669 | 0.690 | 0.670 | 0.679 |

### Stage D: the prototype (`artifacts/attention_maskaug_ensemble_p9/`)

- **Configuration.** The pre-registered pooled rule chose F5_R4 for attention_maskaug: 518 px, CLS + patch mean, learning rate 3e-4, weight decay 1e-2, masking augmentation. Highest pooled inner scores: F5_R4 0.6897, F5_R3 0.6879, F5_R2 0.6831. These scores only rank candidates; they are not performance.
- **Gate.** All 15 members reproduce their stored out-of-fold probabilities exactly (float32, largest difference 0.0), and the saved ensemble passed the reload round trip (`7868fb2`).
- **Switching rule** (fixed in the plan):
  - balanced accuracy +0.030 against P3 attention_maskaug (at least +0.02 required);
  - macro-F1 +0.046 (must be positive);
  - melanoma recall −0.009 (a fall of at most 0.02 allowed).

  All three numeric conditions hold. The user accepted the slower reports on 2026-12-01 (quoted as about 2 min) and re-confirmed the choice the same day after the measured time (about 2.8 min) was reported, so the P9 ensemble is the prototype default. The P5 ensemble stays available with `--ensemble artifacts/attention_ensemble`.
- **What the prototype may claim.** It quotes the Stage C development-CV estimate for this arm (balanced accuracy 0.660, macro-F1 0.639, single models) and states that no held-out estimate exists.
  - The fixed configuration's own CV score is optimistic, because every fold served as an inner selection fold, so it is not quoted.
  - The 15-member ensemble has no out-of-fold estimate.
- **Cost.** A report takes about 2.8 min on this laptop (65 DINOv2 passes at 518 px plus one at 224 px), against about 50 s with the P5 ensemble (both measured from the gaps between consecutive demo reports; the plan's 2 min and 18 s assumed the probe speed).
- **Demos** (`runs/prototype_demo_p9/`). These are the same development images and arguments as `runs/prototype_demo/`. They predate P10, so their test caveat is superseded by the P10 result in reports generated now. They are in-sample, because 9 of the 15 members trained on each image.

  | Case (true class mel) | P9 ensemble | P5 ensemble | Consistency check |
  |---|---|---|---|
  | ISIC_0026963 | bkl 0.495 (mel 0.478) | mel 0.571 | PASS (1.8e-08) |
  | ISIC_0024400_unknown_recoded | mel 0.846 | mel 0.915 | PASS (8.4e-09) |
  | ISIC_0024400_unknown_kept | mel 0.842 | mel 0.826 | PASS (8.4e-09) |

  Both demo images are melanomas. The P9 ensemble narrowly calls ISIC_0026963 bkl, where the P5 ensemble called it mel. A single in-sample case shows nothing about performance; it illustrates that the two ensembles can disagree.
- **Explanations.** The 518-px EigenCAM (37 × 37 patches) and occlusion (8 × 8 blocks of 64–65 px) were not re-tested for faithfulness. The P6 results apply to the 224-px P3 model only, and the report says so.

### What can and cannot be concluded

1. **The pre-registered decisions are both "inconclusive".**
   - The tuned pipeline changed the proposed model (attention) by +0.044 in balanced accuracy (95% CI +0.002 to +0.085; Holm p = 0.089) and by +0.046 in macro-F1 (95% CI +0.028 to +0.064; Holm p = 0.004); the study could not confirm an improvement.
   - The tuned pipeline changed concat by +0.034 in balanced accuracy (95% CI −0.032 to +0.099; Holm p = 0.230) and by +0.044 in macro-F1 (95% CI −0.011 to +0.099; Holm p = 0.090); the study could not confirm an improvement.
   - The P5 test numbers remain the project's held-out result.
   - The plan's power statement gave about a 38–98% chance of an "improvement" verdict for a true 4-point gain, assuming a fold-difference SD of 0.010–0.018. The observed balanced-accuracy fold-difference SD was larger (0.021 for attention, 0.032 for concat); for macro-F1 (attention) it was 0.009.
2. **The gain comes mostly from the input resolution** (exploratory). Going from 224 px to 518 px at the same 75% coverage raised balanced accuracy by +0.035 to +0.051 across the arms.
   - The patch mean, the flip views and the recipe each changed it by at most about 0.02.
   - More coverage at 224 px slightly lowered it (−0.009 to −0.013). A possible reason, not tested: a larger crop at a fixed 224 px shows each lesion with fewer pixels.
   - This fits P3b: the image side, not fusion, sets performance.
3. **H1 is still not supported.** With the improved pipeline, attention − image-only is +0.010 in balanced accuracy, and attention − concat is −0.004.
4. **The descriptive gains are broad.** For the proposed model:
   - balanced accuracy 0.631 → 0.674, macro-F1 0.602 → 0.648, plain accuracy 0.764 → 0.787;
   - macro AUROC 0.932 → 0.947, ECE 0.143 → 0.119;
   - melanoma sensitivity at 0.80 specificity 0.735 → 0.770; every class's recall rose.
   - The vidir_molemax melanomas remain mostly missed (recall 0.12 → 0.23, on 19 images).
5. **Plain accuracy is not the target.** In A1 the highest plain accuracy (0.793, at τ = −1) costs balanced accuracy (0.578) and melanoma recall (0.462); τ = 0 is the balanced rule the models were trained for.
6. **What P9 does not show:**
   - It is development cross-validation of a selection procedure: the numbers are not comparable with the P5 test results and were never evaluated on held-out data.
   - The gain for 15-member ensembles is not known. The 3-seed proxy gained about 0.03 to 0.04 in balanced accuracy.
   - The changes are frozen-feature changes; fine-tuning stayed out of scope.
7. **The prototype** is now the P9 ensemble (518 px, masking augmentation), with the caveats above. P5 remains the project's only held-out result.
   - *Later (P10, 2026-12-01):* the P9 ensemble was evaluated on the test split in a disclosed, pre-registered second use. P5 remains the pre-registered held-out result.

## P10 — Second test-set evaluation: results (`runs/p10_test/attempt_1/`; protocol and code `p10-approved` = `574c1b2`; test features `fb75935`; raw record `3c0bd5b`)

**This is a post-hoc second use of the test split, decided by the project owner on 2026-12-01 and pre-registered in `docs/p10_test_protocol.md`.** *Presentation change (2026-12-01, after the P10 results and this write-up): at the owner's request, the README and the summary above lead with the P10 numbers, labelled as here. The protocol (§8) planned them beside P5's, never in place of them; both are shown, and P5 remains the result for the pre-registered hypotheses.* P5 remains the project's pre-registered held-out result; its verdicts are not revised. The test split is not used again (D3).

**How the compared ensemble was chosen.** The P9 feature set and recipe (F5_R4) were chosen on development data only. The arm (attention_maskaug) was pre-declared in the P9 plan on 2026-11-30, after the P5 test results were known. The stated reason was development-based: the prototype recodes "unknown" to missing, and only masking-augmented models were trained on missing inputs; in development the two arms differed by −0.001 balanced accuracy. Still, on the P5 test this arm already had the highest clean balanced accuracy of the 12 arms (0.704), so the P9 ensemble's test numbers inherit that selection (protocol §0).

### Run record

- **Approval.** The protocol was approved on 2026-12-01 (`cfa146d`); code `f0b578b`, review fixes `28eb260`, dry-run records and the `p10-approved` tag `574c1b2`. The owner gave the final go-ahead the same day, before any test image was read.
- **Test features** (`scripts/extract_p10_test_features.py`, 11:44–13:15). The label-free image list came from the pinned test index (usecols row_index, image_id, sha256); all 2,008 images matched their recorded SHA-256.
  - s256c224: 14 min (0.42 s/image). Its CLS reproduced the committed `dinov2_test_embeddings.npy` with maximum difference 0.0 on all 2,008 rows.
  - s518c518: 77 min (2.29 s/image).
- **Runner** (`scripts/run_p10_test.py`, 13:15:51–13:15:57, one attempt). Before any label was read: G1 (all 15 P9 members reproduce their stored development predictions; largest difference 0.0), G2 (P5 lock and results intact), G3 (the saved P5 ensemble reproduces P5's 15 locked member predictions exactly; largest difference 0.0) and G4 (feature provenance; CLS gate recomputed: 0.0). Prediction lock SHA-256 `c1e3568c4565cdb5…`. After the labels were read, R1 reproduced P5's published balanced accuracy and macro-F1 (estimates and CIs) exactly.
- **Departures from the protocol after the tag:** none in execution. *(Correction, 2026-12-01, after commit 0f3ae86: one presentation change was made after the results, the README and summary lead with P10; see the note at the top of this section.)* Procedural wording corrected before the tag is listed in the protocol's status line. From the protocol commit until the prediction lock, the test suite was run only with `TestRealData` excluded (protocol §6.5).

### Primary comparison C1: P9 ensemble − P5 ensemble (clean test data; 2,008 images, 1,494 lesions; B = 5,000 lesion-level resamples, P5's seed)

| Comparison | Balanced accuracy | p | Macro-F1 | p | Decision |
|---|---|---|---|---|---|
| C1 = M_P9 − M_P5 | +0.026 [−0.008, +0.060] | 0.136 | +0.015 [−0.020, +0.049] | 0.384 | **inconclusive** |

**Fixed wording (protocol §8):** The test could not show which ensemble is better: +0.026 [−0.008, +0.060] balanced accuracy, +0.015 [−0.020, +0.049] macro-F1. C1 includes an arm difference already observed on this test split in P5 (attention_maskaug − attention: +0.018 balanced accuracy, −0.000 macro-F1).

**Decomposition** (exact: same images and resamples; identity error 0.0):

| Term | Balanced accuracy | Macro-F1 | New on this test split? |
|---|---|---|---|
| M_P5m − M_P5 (arm: masking augmentation, 224 px) | +0.018 [−0.001, +0.040] | −0.000 [−0.022, +0.022] | No: the point estimate follows from P5's per-arm results (0.704 vs 0.685; 0.678 vs 0.678); the paired CI is computed here from P5's locked predictions |
| C2 = M_P9 − M_P5m (the P9 pipeline: 518-px features, recipe R4) | +0.007 [−0.023, +0.037] | +0.016 [−0.018, +0.048] | Yes |
| Sum = C1 | +0.026 | +0.015 | |

Terms are rounded separately. Unrounded: +0.0183 + 0.0072 = +0.0256 (balanced accuracy); −0.0003 + 0.0155 = +0.0153 (macro-F1).

**Rule D2:** keep M_P9. C1 is "inconclusive" with neither metric significant, so the default stays the P9 ensemble. This is a status-quo rule; keeping the P9 ensemble is not evidence that it is better.

### Secondary results (closed list; exploratory, uncorrected; they cannot change the verdict)

**Per model, clean test data** (ensemble values; ECE and Brier are *ensemble calibration*, not comparable with development values):

| Model | Balanced accuracy | Macro-F1 | Accuracy | Macro AUROC | ECE | Brier | Melanoma recall |
|---|---|---|---|---|---|---|---|
| M_P9 (P9 ensemble, 518 px) | 0.711 [0.665, 0.760] | 0.694 [0.645, 0.734] | 0.813 | 0.962 | 0.042 | 0.258 | 0.629 [0.544, 0.714] |
| M_P5 (P5 ensemble, 224 px) | 0.685 [0.637, 0.736] | 0.678 [0.630, 0.721] | 0.793 | 0.959 | 0.048 | 0.287 | 0.633 [0.548, 0.716] |
| M_P5m (P5 attention_maskaug, 224 px) | 0.704 [0.657, 0.752] | 0.678 [0.630, 0.720] | 0.787 | 0.958 | 0.035 | 0.297 | 0.662 [0.584, 0.739] |

Per-class recall (df n = 25 and vasc n = 31 are not interpreted):

| Model | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| M_P9 | 0.592 | 0.757 | 0.714 | 0.440 | 0.629 | 0.877 | 0.968 |
| M_P5 | 0.521 | 0.696 | 0.742 | 0.480 | 0.633 | 0.853 | 0.871 |
| M_P5m | 0.592 | 0.722 | 0.685 | 0.520 | 0.662 | 0.841 | 0.903 |

Per-class recall CIs and the three confusion matrices are in `runs/p10_test/attempt_1/results.json` (`secondary.per_model_clean`).

**The prototype's input setting** (sex or site "unknown" recoded to missing; 48 of the 2,008 test images are affected):

| Model | Balanced accuracy | Macro-F1 |
|---|---|---|
| M_P9 | 0.711 [0.665, 0.759] | 0.693 [0.644, 0.734] |
| M_P5 | 0.685 [0.637, 0.736] | 0.678 [0.629, 0.721] |
| M_P9 − M_P5 | +0.025 [−0.009, +0.060] (p 0.143) | +0.015 [−0.020, +0.049] (p 0.388) |

**Member level, fold by fold** (secondary 4; descriptive, exploratory; not a test of the ensembles): the 5 fold-level member differences, same outer fold, averaged over seeds.

| Comparison | Metric | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Same sign as the ensemble |
|---|---|---|---|---|---|---|---|
| C1 | Balanced accuracy | +0.028 | +0.054 | +0.033 | +0.024 | +0.009 | 5/5 |
| C1 | Macro-F1 | +0.039 | +0.043 | +0.049 | +0.038 | +0.022 | 5/5 |
| C2 | Balanced accuracy | +0.006 | +0.040 | +0.030 | +0.029 | +0.015 | 5/5 |
| C2 | Macro-F1 | +0.018 | +0.042 | +0.057 | +0.053 | +0.018 | 5/5 |

**Member level** (mean ± SD of the 15 members; single models, not the ensembles):
- M_P9: balanced accuracy 0.685 ± 0.022, macro-F1 0.663 ± 0.021;
- M_P5: balanced accuracy 0.655 ± 0.015, macro-F1 0.625 ± 0.015.

### What can and cannot be concluded

1. **The test could not show which ensemble is better.** C1 is "inconclusive" (+0.026 [−0.008, +0.060] balanced accuracy, +0.015 [−0.020, +0.049] macro-F1). No model is called better from the point estimates.
2. **Most of C1's balanced-accuracy difference was already known.** +0.018 of the +0.026 is the arm difference whose two parts P5 had already published for this test split (the arm was declared after those results; see above). The new information, C2, is +0.007 balanced accuracy and +0.016 macro-F1 (exploratory, uncorrected), both with CIs that include 0. For reference only, P9's development-CV analogue (single models of a selection procedure, stated in the protocol as an expectation and not comparable with test ensembles) was +0.030 [−0.036, +0.095] balanced accuracy and +0.046 [−0.015, +0.108] macro-F1.
3. **The direction is consistent at member level** (secondary 4; descriptive): in every outer fold the P9 members scored higher than the P5 members on both metrics. This describes training variability for these single models; it is not a test of the ensembles.
4. **Descriptively**, the P9 ensemble had higher accuracy (0.813 vs 0.793) and lower ensemble ECE (0.042 vs 0.048); bkl recall was lower (0.714 vs 0.742) and melanoma recall about the same (0.629 vs 0.633).
5. **The prototype's recoding** affects 48 test images and changed neither ensemble's balanced accuracy or macro-F1 by more than 0.001.
6. **The prototype default stays the P9 ensemble** (rule D2). Its test numbers above come from the comparison that kept it, on a test split used for the second time, so they are not a clean held-out estimate. Reports generated now show the P10 result (`caveats_for`, `src/explain/diagnose.py`); the committed demo reports in `runs/prototype_demo*/` predate P10, so their test caveats are superseded (the records are not edited).
7. **Scope** (as P5): frozen features, CPU only; lesion-grouped, not patient-grouped, splits; one test split from the same distribution; no external validation.
8. **Only the ensemble choice follows from P10** (rule D2). Any later change informed by these results is test-informed, must be labelled so, and cannot be evaluated on this test split.

## P11 — Descriptive analyses on development data: plan (approved by the owner on 2026-12-01; committed before any P11 code was written or run)

**Status.**
- Post-hoc and descriptive.
- Development data, plus stored P5 test aggregates read by key for B0 items 2–3. The test split itself is never read, and nothing is re-evaluated on it.
- Written and committed before any P11 code is written or run. The owner approved it on 2026-12-01 ("Approve P11 plan"), with the draft text unchanged. It is now binding; any change is recorded as a dated amendment before the run.

**Why.** On 2026-12-01 a whole-project audit made scratch computations on the committed development predictions, features and comparison records. These surfaced risks that no committed result covers:
- melanoma recall in young patients;
- subgroup gaps by sex, age and site;
- how well the acquisition source can be decoded from the image features;
- how large the minimum detectable effects are;
- the development-to-test shift.

Scratch numbers cannot be cited. P11 recomputes them from one committed script, so the README, data_card and prototype caveats can cite a committed record.

**Preview disclosure.** Before this plan was written, the audit computed or examined the following (the ids are the audit's finding ids):
- **G1:** for the P3 image-only, concat, gated, attention, attention_maskaug, attention_relmask and gated_relmask arms and for the P9 F5_R4 attention_maskaug arm:
  - melanoma recall by age band, including < 30 and 30–39;
  - the false-melanoma rate among non-melanomas under 30;
  - paired lesion-bootstrap differences against image-only.
- **G2:** balanced accuracy over classes with at least 10 images in the group, by sex and age band; melanoma recall and balanced accuracy by site.
- **d1-1:** a 4-source probe on the 224-px CLS features, with the per-fold source mix, the balanced accuracy within nv, and molemax vs modern among nevi.
- **d1-2:** fold-level spread and the correlation of fold scores across arms.
- **d1-3:** cross-fold near-duplicate counts.
- **d2-02:** minimum detectable effects, and whether "equivalent" was reachable.
- **d2-06:** the count of P9 secondary tests.
- **d2-07:** member-level test ECE beside development ECE.
- **d1-5:** code reading only, on how the fixed-specificity threshold is set; nothing was computed.

It also looked at stored test aggregates:
- **P5:** member-level ECE, member-level arm ranks, and family-A CI half-widths.
- **P10:** per-class contributions to C1 and C2, and C1's CI width. These are P10 values: a post-hoc second use of the test split, not a clean held-out estimate. P10 was inconclusive against P5, and +0.018 of its difference had already been seen in P5.

The test-derived decomposition (d2-03) is not part of P11. The age bands below were therefore chosen knowing that the under-30 band shows a large gap. That band is not a confirmatory split, and nothing in P11 is a test.

### Data

**File access.** The script installs an open-file audit hook. It refuses any project data file not on the allow-list below, and any path containing "test" other than `runs/p5_test/attempt_1/results.json`, which is read by key only.

All allowed paths are relative to the repository root:
- **Development metadata and folds:** `data/processed/HAM10000/{train,validation}.csv`, `data/processed/HAM10000/cv_folds.csv`, `data/processed/HAM10000/cv_folds_manifest.json`.
- **Clinical features**, if a loader opens them: `data/processed/HAM10000/clinical_features/clinical_features_{train,validation}.csv`, `data/processed/HAM10000/clinical_features/clinical_preprocessing_manifest.json`.
- **224-px CLS features (F0):** `data/processed/HAM10000/image_features/dinov2_{train,validation}_{embeddings.npy,index.csv,manifest.json}`.
- **518-px [CLS, patch mean] features (F5):** `data/processed/HAM10000/image_features/p9/dinov2mv_s518c518_orig_{train,validation}_{features.npy,index.csv,manifest.json}`.
- **Out-of-fold predictions:**
  - `runs/p3_fusion/{fusion_image,attention}/predictions.csv`
  - `runs/p9_improvement/F5_R4/{fusion_image,attention_maskaug}/predictions.npz`
- **Comparison records:**
  - `runs/p3_fusion/comparisons.json`, `runs/p3b_backbones/comparisons.json`, `runs/p4_robustness/comparisons.json`, `runs/p7_age0/comparisons.json`, `runs/p9_improvement/analysis.json`
  - `runs/p3_fusion/*/results.json`, `runs/p3b_backbones/*/*/results.json`
- **Stored P5 aggregates, read by key:** `runs/p5_test/attempt_1/results.json`, for `per_arm[*].clean.member_level.balanced_accuracy.mean` only.

### Arms and labels

| Arm | What it is |
|---|---|
| P3 fusion_image | 224-px CLS, image-only, recipe R1 |
| P3 attention | the pre-registered proposed model |
| P9 F5_R4 fusion_image | 518 px, recipe R4: the like-for-like image-only comparator |
| P9 F5_R4 attention_maskaug | the prototype arm's configuration |

**F5_R4 label.** Every F5_R4 figure carries this label: "fixed configuration selected on these folds (P9 Stage D): optimistic and not a performance estimate (as in the P9 appendix); single members, not the 15-member ensemble; the arm's only development estimate remains the Stage C nested 0.660".

**No overall F5_R4 score.** In line with P9's rule that this configuration's own CV score is never quoted, no all-images F5_R4 balanced accuracy or macro-F1 is reported. F5_R4 subgroup and calibration figures are shown beside F5_R4 fusion_image and read as contrasts.

### Analyses

**B0. Derived statistics.** No training, no new predictions.

1. **Minimum detectable effect at 80% power** for each pre-registered primary CV comparison:
   - Scope: P3 (m = 3), P3b (m = 2), P4 (m = 3, per state), P7 (m = 3) and P9 (m = 2), per metric.
   - Formula: MDE80 = δ80(df = 4, α) × sqrt(1/5 + n_test/n_train) × SD_d, with:
     - SD_d = SD (ddof = 1) of the 5 fold-level differences from the committed records;
     - n_test/n_train = 1/3; the per-record ratio is printed as a check;
     - δ80 = the noncentrality giving 80% power for a two-sided t-test with df = 4, at α = 0.05 and at Holm's first step, α = 0.05/m.
   - Also reported: whether "equivalent" (both CIs within ±0.02) was reachable at the observed SD_d.
   - Secondaries are not included.
2. **Context for the development-to-test shift**, for each CV arm in P3 and P3b:
   - the spread of fold-level balanced accuracy (max fold − mean; fold SDs with ddof = 1);
   - the Pearson correlation of fold scores across arms;
   - beside these, where the arm was one of the 12 P5 arms, the member-level test − CV difference: the stored P5 member-level mean minus the CV mean from the same arm's `results.json`.
   - Label: "stored P5 test aggregates, first use of the test split; nothing re-evaluated".
3. **Rank of attention_maskaug among the 12 P5 arms at member level**, from the stored P5 aggregates.
   - Same label as item 2.
   - Any sentence that uses this rank about the P9 ensemble or P10 also carries the P10 label: a post-hoc second use of the test split, not a clean held-out estimate, inconclusive against P5, +0.018 already seen in P5.

**B1. Subgroups and errors.** For each arm, from out-of-fold predictions, seeds 0–2.

*Groups:*
- **Age band:** < 30, 30–39, 40–49, 50–59, 60–69, ≥ 70, missing. Age 0 is kept as recorded, in < 30, as in P3. The number of age-0 images in each band is printed.
- **Sex:** female, male, unknown.
- **Site:** all 15 recorded values, "unknown" included.
- **Source:** 4 values.
- **Diagnosis type** (`dx_type`). It is confounded with class: follow_up is all nv, confocal all bkl, and every melanoma is histo. So for dx_type only recall per (dx_type, class) with counts and the confusion breakdown are reported. Metrics for absent classes are n/a. This is not a label-quality estimate.

*Per group:*
- the number of images and lesions;
- per-class recall, with counts;
- melanoma recall and melanoma specificity (one-vs-rest);
- the false-melanoma rate among non-melanomas;
- balanced accuracy over the classes with at least 10 images in the group. This is labelled non-standard and the class list is printed. The list is fixed from the full group, not recomputed per resample.

*Estimation:*
- **Point estimates:** the mean over the 3 seeds.
- **Intervals:** 95% percentile intervals from a lesion bootstrap within each group (B = 2,000, numpy seed 20261201). Each group's lesions are resampled with replacement, and the metric is recomputed per seed and averaged.
  - A lesion that spans two groups contributes only its in-group images.
  - A listed class absent from a replicate is dropped from that replicate's average, and the number of such replicates is reported.
- **Paired differences:** against the same-resolution image-only arm (attention − P3 fusion_image; F5_R4 attention_maskaug − F5_R4 fusion_image), on the same resamples. Intervals only, no p values.
- **Confusion matrices:** development out-of-fold, summed over seeds.
- **Implementation:** all macro and per-class metrics use the explicit 7-class label list (`labels=0..6`).

**B2. Source probe.**
- **Probe:** in the committed lesion-grouped folds, `StandardScaler` + `LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)` is fitted on the 4 folds other than k and predicts fold k. The target is the 4-source label (`dataset`). It is run on F0 and on F5: 10 fits.
- **Scoring:** balanced accuracy over all images, within nv only, and among nevi from vidir_molemax and vidir_modern. The subsets are scored from the same 4-source predictions: balanced accuracy over the true sources present, with a prediction of any other source counted as an error.
- **The 19 vidir_molemax melanoma images:** for each image, p(vidir_molemax) from both probes is listed beside each arm's out-of-fold p(nv), per seed and as the 3-seed mean. This is descriptive.
- **Wording rule:** "decodable" is never written as "used by the models".

**B3-lite. Calibration of single members** (development out-of-fold, per seed, for the four arms).
- Top-label ECE, with 15 equal-width bins of the top-class probability, as in `src/evaluation/metrics.py`.
- Class-wise one-vs-rest ECE for each class, melanoma included, with 15 equal-width bins of p(class) over all images.
- Brier score.
- Reliability-diagram data per bin (mean confidence, accuracy, count) and figures.
- The same for the 3-seed average within each fold, labelled "3-member average, not the 15-member ensemble".
- No recalibration is fitted, because no model will use one.

### Outputs and code

**Outputs:** `runs/p11_dev_analyses/`, containing:
- `results.json`, with every analysis above;
- tables as CSV;
- PIL figures: reliability diagrams, recall by age band, a source-probe summary;
- `log.txt`.

Records store repository-relative paths only, plus the commit hash of HEAD.

**Code:** `scripts/run_p11.py`. It:
- refuses to overwrite its output;
- refuses on a dirty tree;
- enforces the allow-list with the audit hook;
- fixes all seeds.

One unit test checks the metric helpers on synthetic data, including a group with an absent class and the within-group bootstrap.

### Process
1. Owner approval of this plan, then commit the approved plan.
2. Write the code; adversarial code review.
3. Commit the reviewed code. Optionally tag it `p11-approved` (local).
4. Run once; commit the raw record unchanged.
5. Write-up:
   - a P11 section here;
   - README Limitations items: the young-patient melanoma trade-off, subgroups, the source probe, power and the shift;
   - data_card.md's "not tested" replaced;
   - a prototype caveat for young patients.
6. Skeptic audit of numbers and claims; commit.

Estimated compute: a few minutes on CPU. Everything reads committed predictions and features; B2 fits 10 logistic probes.

### What will and will not be claimed
- **Everything is descriptive, post-hoc and exploratory.** It rests on development data and single members. There are no hypothesis tests and no Holm correction.
- **Small groups** are reported with their counts and intervals. For example, the under-30 melanomas come from about 10 lesions.
- **The young-patient result** leads to caveat text only: in the README, the prototype report and the final report. This is fixed now. No model change, threshold or remedy will be chosen from these data, and any later change would be labelled exploratory.
- **Test data.** Nothing is computed on the test split. B0 items 2–3 read stored P5 aggregates by key and carry the labels above.

### Not included
- **Not included:** temperature scaling, selective prediction, leave-one-source-out training, external validation, and the uncorrected-test counts (d2-06). The last can be cited directly from the committed records' keys.
- **The 518-px faithfulness re-test (B5)** is excluded unless the viva demo shows the P9 ensemble's 518-px explanations.
  - If it does, B5 is added by dated amendment before the P11 run, as the approved audit plan specifies. It would use the P6 design on the same 49 development images, with its run time measured in a dry run. If the maps fail, the result is reported as "not shown to be faithful".
  - Otherwise the report keeps the 518-px maps labelled "not re-tested".

## P11 — Descriptive analyses on development data: results (`runs/p11_dev_analyses/`; code `a648f03`; raw record `4bedc49`)

**Status.** Post-hoc, descriptive and exploratory; development out-of-fold data, single members; no hypothesis tests and no Holm correction. The plan above was approved and committed before any P11 code, and it discloses what the 2026-12-01 audit had already previewed: among other things, the under-30 gap and the source probe.

**F5_R4 label.** Every F5_R4 figure below is from a fixed configuration selected on these folds (P9 Stage D). It is optimistic and not a performance estimate; it is single members, not the 15-member ensemble. The arm's only development estimate remains the Stage C nested 0.660. Accordingly, no all-images F5_R4 balanced accuracy or macro-F1 is reported; the all-image calibration figures in B3 are shown as contrasts with F5_R4 image-only. The raw record's all-images confusion matrices and per-group recalls would allow such a score to be computed. As `results.json` B1 `f5_r4_note` states, none is to be derived or quoted: it would be the optimistic Stage D score.

### Run record
- `python scripts/run_p11.py` ran once (2026-12-01), at commit `a648f03` on a clean tree, in 24 s (`log.txt`). There was no dry run.
- **Input gates.** For every arm and seed, the predictions cover the 8,005 development images exactly once, with the committed folds and labels. An open-file audit hook allowed only the plan's files; no test-split file was opened.
- **Check.** The stored CIs of all 13 pre-registered primary CV comparisons (26 CIs, both metrics) are reproduced with n_test/n_train = 1/3 (maximum deviation 2e-17; `results.json`, B0).
- **Departures from the plan:** none. The code review's 15 confirmed issues were fixed before the code commit (`a648f03`; its message summarises the review and the resulting safeguards).

### B0. What the cross-validation design could detect (`mde.csv`)

The table gives the minimum detectable effect at 80% power, in balanced-accuracy or macro-F1 points: at α = 0.05, and in brackets at Holm's first step. The range runs over each family's primary comparisons.

| Pre-registered family | Balanced accuracy | Macro-F1 | "Equivalent" reachable? |
|---|---|---|---|
| P3, H1 (m = 3) | 2.7–5.0 (3.7–6.8) | 3.2–5.5 (4.4–7.6) | no (0 of 3) |
| P3b, Objective 6 (m = 2) | 3.8–7.8 (4.6–9.5) | 5.7–7.8 (7.0–9.5) | no (0 of 2) |
| P4, H2 (m = 3) | 8.4–10.5 (11.5–14.4) | 5.5–8.4 (7.5–11.5) | no (0 of 3) |
| P7 (m = 3) | 2.6–4.4 (3.5–6.0) | 2.1–4.6 (2.8–6.2) | no (0 of 3) |
| P9 (m = 2) | 5.7–8.9 (6.9–10.9) | 2.4–7.4 (3.0–9.1) | no (0 of 2) |

- **"Equivalent"** needs both metrics' 95% CIs within ±0.02. At the observed fold SDs, no pre-registered CV comparison could have reached it, even with a mean difference of exactly 0.
- **So "inconclusive" was the expected outcome** for any true effect smaller than a few points (H1) or about ten points (H2). The README's earlier "1–2 points" understated this.

**Development-to-test shift** (B0.2). Data: committed CV records, plus stored P5 test aggregates (first use of the test split; nothing re-evaluated).
- **Fold-to-fold variation.** Across the 17 P3 and P3b arms, the best fold lies 2.5–5.4 points above the arm's mean, and the fold SD is 1.6–4.7 points.
- **Folds move together.** Fold scores are correlated across arms: the median pairwise Pearson r is 0.87 (minimum 0.35).
- **The shift itself.** At member level, the 11 image-based P5 arms scored +1.9 to +4.7 points higher on test than in CV. The metadata-only arm scored −0.8.
- **Reading.** Across arms the shifts are of the same order as the fold spread, and all 11 moved up together. Arm by arm, the shift is smaller than the arm's best fold minus its mean for 8 of the 11. For 3 it is larger:
  - EfficientNet-B0 image-only, +4.7 against +2.6 (about 1.6 fold SDs);
  - ResNet-50 image-only, +4.3 against +4.0;
  - attention_maskaug, +3.1 against +2.5.

  A common favourable draw of the test split is one possible explanation; it is not established. Training-set size is not the cause, because the P5 test members are the CV members themselves (P5 integrity gate).

**Member-level rank of attention_maskaug among P5's 12 arms** (B0.3; stored P5 test aggregates, first use of the test split; nothing re-evaluated):
- 7th, at 0.661, against 0.668 for the top arm.
- At ensemble level the same arm was 1st of 12, at 0.704 (results.md, P5). So most of the P10 headline's +0.018 arm term appears only at ensemble level.
- Any use of this about the P9 ensemble also carries the P10 label: a post-hoc second use of the test split, not a clean held-out estimate, inconclusive against P5, and +0.018 already seen in P5.

### B1. Subgroups (`subgroups.csv`, `paired_differences.csv`, `dx_type_recall.csv`)

**How to read.** Each value is the mean of 3 seeds. Intervals are 95% lesion-bootstrap intervals within the group (B = 2,000). Differences are paired with the same-resolution image-only arm, on the same resamples.

**Melanoma recall by age band:**

| Age band | Melanoma images | 224 px image-only | 224 px attention | Difference | 518 px image-only (F5_R4) | 518 px prototype configuration (F5_R4) | Difference |
|---|---|---|---|---|---|---|---|
| < 30 | 21 (10 lesions) | 0.60 [0.24, 0.91] | 0.22 [0.05, 0.46] | −0.38 [−0.67, −0.10] | 0.44 [0.18, 0.75] | 0.21 [0.00, 0.55] | −0.24 [−0.47, −0.05] |
| 30–39 | 53 | 0.40 [0.23, 0.57] | 0.30 [0.15, 0.45] | −0.10 [−0.22, +0.01] | 0.35 [0.19, 0.53] | 0.27 [0.12, 0.43] | −0.08 [−0.17, −0.02] |
| 40–49 | 103 | 0.43 | 0.45 | +0.02 [−0.03, +0.08] | 0.51 | 0.49 | −0.02 [−0.07, +0.03] |
| 50–59 | 205 | 0.62 | 0.65 | +0.03 [−0.01, +0.07] | 0.67 | 0.69 | +0.02 [−0.02, +0.05] |
| 60–69 | 187 | 0.60 | 0.60 | +0.00 [−0.04, +0.05] | 0.57 | 0.61 | +0.05 [+0.01, +0.09] |
| ≥ 70 | 332 | 0.61 | 0.62 | +0.01 [−0.02, +0.04] | 0.65 | 0.68 | +0.03 [−0.00, +0.06] |

**Notes to the table:**
- **Missing age** covers 2 melanoma images, which are not interpreted.
- **Age 0** (35 images, none of them melanomas) is kept in < 30.
- **Under-30 melanomas.** The 21 images are aged 20–25 and come from 10 lesions (`train.csv`, `validation.csv`).

**The other side of the trade-off.** In the same bands, the fusion arms raise fewer false melanoma alarms in young patients and more in older ones:

| Age band | False-melanoma rate, 224 px image-only → attention | Difference | 518 px image-only → prototype configuration | Difference |
|---|---|---|---|---|
| < 30 | 0.127 → 0.032 | −0.096 [−0.121, −0.070] | 0.105 → 0.032 | −0.073 [−0.095, −0.051] |
| 30–39 | 0.088 → 0.045 | −0.043 [−0.057, −0.029] | 0.061 → 0.048 | −0.013 [−0.023, −0.003] |
| 60–69 | 0.126 → 0.156 | +0.030 [+0.016, +0.045] | 0.083 → 0.121 | +0.038 [+0.026, +0.050] |
| ≥ 70 | 0.167 → 0.182 | +0.015 [+0.002, +0.028] | 0.127 → 0.158 | +0.031 [+0.019, +0.043] |

**Reading.** In development data, both metadata-fusion arms detect fewer melanomas than image-only in patients under 40. That includes the configuration the prototype runs. At the same time they raise fewer false alarms there, and the reverse from about 50 years on. This fits a learned age prior: melanoma is rare under 30 in the development pool (21 of 518 images).
- It is a trade-off, not a uniform harm.
- It rests on few lesions under 30, so the intervals are wide.
- The under-30 band was chosen knowing the audit's preview.
- Single members, not the ensembles.
- It was not examined on test.

**Other groups:**
- **Sex.** Balanced accuracy (all 7 classes in both groups) is lower for males than females in every arm, image-only included:
  - female 0.666 / 0.678 / 0.702 / 0.697;
  - male 0.583 / 0.587 / 0.638 / 0.658, in the order 224 px image-only, attention, 518 px image-only (F5_R4), prototype configuration (F5_R4).

  Because the gap is there without metadata, metadata do not cause it. The class and source mix by sex was not analysed.
- **Site.** Face has the lowest melanoma recall among the sites with at least 20 melanoma images, for every arm: 0.39–0.44 (90 melanoma images). Scalp (9 melanoma images) and ear (13) are reported but not interpreted.
- **Source.** vidir_molemax melanoma recall is 0.11 (224 px image-only) and 0.12 (attention), against 0.21 and 0.19 at 518 px (F5_R4); there are 19 images and the intervals reach 0.00–0.40. The other sources range from 0.52 to 0.72. The 224-px values match P8 §D.
- **Diagnosis type.** It is confounded with class, so only recall per (dx_type, class) is reported. nv recall is 0.98–0.99 for follow-up labels against 0.61–0.69 for histopathology labels. This mixes label source, acquisition source and difficulty, and it is not a label-quality estimate.

### B2. Source probe (`results.json` B2, `molemax_melanomas.csv`, `figures/source_probe.png`)

**Results.** A lesion-grouped logistic probe recovers the acquisition source from the frozen image features (chance for 4 sources: 0.25):

| Features | All images | Within nv | molemax vs modern, among nv |
|---|---|---|---|
| F0 (224-px CLS) | 0.950 | 0.949 | 0.976 |
| F5 (518-px CLS + patch mean) | 0.986 | 0.987 | 0.993 |

The values are balanced accuracies, with no convergence warnings.

**The 19 vidir_molemax melanoma images:**
- **Source recognised:** the probe's mean p(vidir_molemax) is 0.78 (F0) and 0.88 (F5).
- **Read as nevi:** the four arms' mean p(nv) is 0.71–0.81.

**Reading.** The source, and so a "molemax look ⇒ nv" rule, is linearly available to every model built on these DINOv2 features, even within one class. This makes a source shortcut a plausible explanation of the molemax melanoma misses. It does not show that the models use it: decodable is not the same as used.

### B3-lite. Calibration of single members (`calibration.csv`, `figures/reliability_top_label*.png`)

**Top-label ECE.** Out-of-fold, pooled over folds per seed, 15 bins:

| | 224 px image-only | 224 px attention | 518 px image-only (F5_R4) | Prototype configuration (F5_R4) |
|---|---|---|---|---|
| Single members | 0.120–0.132 | 0.139–0.148 | 0.094–0.098 | 0.107–0.124 |
| 3-seed averages | 0.096 | 0.096 | 0.080 | 0.084 |

The 3-seed averages are the same fold's three members, not the 15-member ensemble. Melanoma class-wise ECE of single members is 0.069–0.095.

**Reading.**
- Single members are over-confident, as already reported (README, Calibration). Averaging even three members lowers ECE.
- None of this was recalibrated, and none of it measures the 15-member ensembles or anything on test.
- These pooled values are not identical to the per-run means in P3: for attention, 0.139–0.148 here against 0.143 there.

### What can and cannot be concluded

**Can:**
1. The pre-registered CV comparisons could detect only effects of several points, and "equivalent" was out of reach in every one. The "inconclusive" verdicts are what this design predicts for small effects.
2. In development data, the two attention-fusion arms analysed trade melanoma sensitivity in young patients for fewer false alarms. This holds for the configuration the prototype runs (F5_R4, single members).
3. The acquisition source is almost perfectly decodable from the frozen features.
4. For most arms the development-to-test shift is no larger than the best development fold. For three, including the CNN baselines and the prototype's arm, it is larger.

**Cannot:**
- any statement about test-set subgroups;
- any statement about the 15-member ensembles;
- that the models use the source;
- the clinical impact of the age trade-off;
- performance across skin types (no skin-type field).

**Action**, fixed in the plan: caveat text only, in the README, the prototype report and the final report. No model change, threshold or remedy is chosen from these data.

## P12 — Combined frozen backbones (DINOv2 + EfficientNet-B0): plan (approved by the owner on 2026-12-01; committed before any P12 code was written or run)

**Status.**
- Post-hoc, on development data only. No test-split file is read.
- Written before any P12 code; the owner approved it on 2026-12-01 ("Approve P12 plan"), with the draft text unchanged. It is now binding; any change is recorded as a dated amendment before the run.
- Revised once after an adversarial plan review (10 confirmed points), before submission.

**Question.** Does combining the frozen EfficientNet-B0 features with the frozen DINOv2 features improve 7-class balanced accuracy and macro-F1 over DINOv2 alone? There are two ways to combine them:
- **E1, early fusion:** one image-only head on the concatenated features, with the head design and recipe held fixed.
- **E2, late fusion:** averaging the stored predictions of the two backbones' image-only heads.

**Why.** All models so far use one frozen backbone. P3b showed that the backbone matters more than the fusion head; P9 showed that DINOv2 at 518 px helped most. A second, differently pretrained backbone might add complementary information at almost no cost, because its features are already cached and E2 needs no training. Metadata are left out, because H1 was not supported.

**What is already known (preview disclosure).** No combination of the two backbones has been computed. Known before this plan:
- **EfficientNet-B0 image-only (P3b arm):**
  - its development-CV results (results.md, P3b; P8 §A and §E);
  - its per-class results in P8 §A. On akiec, EfficientNet-B0's F1 is at least DINOv2's, a possible hint of complementarity, so akiec is named here as previewed.
  - its test results in P5 (test-derived, first use of the test split).
- **F5_R4 image-only:**
  - its outer-fold balanced accuracy (P9 appendix);
  - its subgroup and calibration values (P11).
- **Fold scores across arms:** their correlation, including DINOv2 and EfficientNet arms (P11, B0).
- **Power** (expectation only; changes no rule): the earlier families' minimum detectable effects were several points (P11, B0). Both E1 and E2 share the F5 features on both sides, so their fold-level differences may vary less than in those families. The detectable effect may be smaller, and "equivalent" may be reachable. "Inconclusive" remains a likely outcome for small effects.

### Data (development only)

**Environment checks.** Before loading any data, the runner refuses unless:
- the torch, numpy, scikit-learn and pandas versions match `requirements.lock` (that is, the project `.venv`);
- the working tree is clean, checked on the whole tree with `git status --porcelain`, as in P11;
- the training code is unchanged since the P9 runs (commit `40f5979`), with the same check P9 used.

It also sets 4 torch threads. A refusal at this stage is not the run, and it does not trigger "P12 stops".

**File access.** An open-file audit hook enforces this allow-list, as in P11. Paths are under `data/processed/HAM10000/` unless stated:
- **Development data:** `{train,validation}.csv`, `cv_folds.csv`, `cv_folds_manifest.json`.
- **Clinical features**, which `load_dev` opens; no clinical column enters the image-only head: `clinical_features/clinical_features_{train,validation}.csv` and `clinical_features/clinical_preprocessing_manifest.json`.
- **Image features:**
  - `image_features/dinov2_{train,validation}_{embeddings.npy,index.csv,manifest.json}`;
  - `image_features/efficientnet_b0_{train,validation}_{embeddings.npy,index.csv,manifest.json}`;
  - `image_features/p9/dinov2mv_s518c518_orig_{train,validation}_{features.npy,index.csv,manifest.json}`.
- **Stored predictions and their records:**
  - `runs/p9_improvement/F5_R4/fusion_image/predictions.npz`;
  - `runs/p3b_backbones/efficientnet_b0/fusion_image/predictions.csv`;
  - `runs/p3b_backbones/efficientnet_b0/fusion_image/results.json`.

Any path containing "test" is refused.

**Features.**
- **F5:** the P9 518-px DINOv2 [CLS, patch mean] features, 1,536 values, loaded by `with_feature_set` with its hash checks.
- **EfficientNet-B0:** the P3b pooled features at 224 px (57% coverage), 1,280 values, loaded by `load_dev(backbone="efficientnet_b0")`.
- **Alignment:** both are asserted to be in identical development row order, by image_id.

### Gates (before any new arm; results recorded in `gate.json`)

- **G0, F5 path.** Retrain F5_R4 image-only through the P12 code path. Every (seed, fold) must reproduce the stored P9 predictions exactly: the same image order, and a maximum difference of 0.0 after the float32 cast. If G0 fails, P12 stops. E2's F5 member is verified by this gate, and E2's n_train and n_outer are taken from the G0 rebuild record.
- **G1, EfficientNet features.** The train and validation embeddings must match both their manifests' `embeddings_sha256` and the hashes recorded in the P3b record (`config.features`). This reuses the logic of `scripts/run_backbones.py: verified_features`.
- **G2, EfficientNet predictions.**
  - The P3b record must show commit `c33ee96`, `git_dirty` false, the current `cv_folds` hash, seeds 0–2 and 15 runs.
  - The predictions must cover the 8,005 development images once per seed.
  - Their fold column must equal `cv_folds.csv`.
  - Their image order per (seed, fold) must be identical to the F5_R4 file.
  - The SHA-256 of both prediction files is recorded.

### Analyses

**E1, primary 1. Early fusion.** One new arm, image-only on [F5, EfficientNet-B0] (2,816 inputs) with recipe R4, the committed 5 lesion-grouped folds and seeds 0–2, through `run_cv`, exactly as in P9. It is compared with F5_R4 image-only, rebuilt in G0.
- **Capacity.** E1's head has 369,287 parameters against 205,447 for F5_R4: 1.8×, all of it in the image encoder's first layer, Linear(input, 128). E1 cannot separate added information from added capacity or dimension.
- **Scaling.** The per-fold `StandardScaler` standardises each dimension. The two blocks still differ in size: 1,536 against 1,280 dimensions.

**E2, primary 2. Late fusion of stored predictions.** Nothing is trained. Per seed s and image:
- **Mix:** the mean of the probabilities of F5_R4 image-only (seed s) and the stored P3b EfficientNet-B0 image-only member (seed s).
- **Control:** the mean of F5_R4 image-only seeds s and (s + 1) mod 3. Both are 2-member averages that share the F5 member of seed s.
- **E2 label:** the EfficientNet member is not matched to F5_R4 on resolution (224 against 518 px), coverage (57% against 75%), recipe (R1 against R4) or calibration. It is also much weaker on its own (P3b). E2 therefore tests "adding the stored EfficientNet member" against "adding another F5 seed". Its differences cannot be attributed to the backbone alone. With equal weights and a weaker member, "worse" is a plausible outcome.

**Statistics and decision rule** (as in P3 and P9):
- **Test:** the corrected resampled t-test (Nadeau–Bengio) on the 5 seed-averaged fold-level differences, with df = 4 and n_test/n_train = 1/3.
- **Multiplicity:** Holm correction across the 2 primaries, within each metric.
- **Improvement:** Holm p < 0.05 and a positive mean on both balanced accuracy and macro-F1.
- **Worse:** the mirror case.
- **Equivalent:** both 95% CIs within ±0.02.
- **Otherwise:** inconclusive.

**Secondary (descriptive, uncorrected; no p values; no intervals; 3 decimals).** For E1 and E2:
- **Accuracy, melanoma recall and top-label ECE.** Each is computed per seed over all 8,005 out-of-fold predictions (pooled over folds), and the per-seed differences are averaged over the 3 seeds.
- **Melanoma recall under 30 and on vidir_molemax.** Computed the same way, with the number of melanoma images given. The under-30 band was chosen knowing the 2026-12-01 audit's preview (P11), so it is not confirmatory.
- **Per-class recall differences:** a fixed table of all 7 classes, reported in full; no class is singled out in the text.
- **Macro-AUROC:** descriptive only.

**Labels.**
- **F5_R4.** F5/R4 was selected on these folds for attention_maskaug (P9 Stage D) and carried over to image-only. Its selection optimism is a larger share of E2's control (100%) than of the mix (50%). In E1, both sides contain F5 and R4. Differences may therefore be slightly conservative for the combination; the size is unknown.
- **Arm levels** are optimistic and are not performance estimates. The write-up reports differences; arm-level values appear only in `results.json`, with this label.

### Outputs, code and process

**Outputs:** `runs/p12_combined_backbones/`, containing:
- `gate.json` (G0–G2);
- the G0 rebuild's records;
- the E1 arm's `results.json` and `predictions.npz`;
- `comparisons.json` (E1, E2);
- `results.json` (E2, the secondaries, the per-class table);
- `log.txt`.

Records store repository-relative paths only, plus HEAD's commit hash.

**Code:** `scripts/run_p12.py`. It:
- refuses to overwrite its output and refuses on a dirty tree;
- reuses `run_cv`, `fusion`, `compare`, `holm_adjust`, P9's training-code check and the P11 guard;
- has unit tests, on synthetic data only, for the E2 averaging, the control pairing and the G2 checks.

**Process:**
1. Owner approval of this plan, then commit the approved plan.
2. Write the code; adversarial code review; commit the code.
3. Run once; commit the raw record unchanged.
4. Write-up and skeptic audit; commit.

**Estimated CPU cost** (an estimate, not measured): about 15–20 minutes. G0 is one P9 experiment; P9 ran 96 experiments in about 7 hours (README), about 4–5 minutes each. E1 trains the same number of members on a 1.8× larger first layer; E2 takes seconds.

### What will and will not be claimed
- **"Improvement"** would mean development-CV evidence under the pre-registered rule, nothing more. It is not a held-out result: the test split is spent, and P12 cannot be evaluated on it. A held-out claim would need external validation, which would be a separate, pre-registered study.
- **The prototype is not changed by P12.** Combining backbones in the prototype would need its own plan: an attention_maskaug arm with metadata, an ensemble rebuild and new caveats.
- **"Inconclusive"** means a gain of a few points can be neither confirmed nor excluded.

**Not included:**
- ResNet-50 (weaker than EfficientNet-B0 in P3b);
- the attention or metadata arms;
- recipe or feature selection;
- dimensionality reduction;
- weighted late fusion;
- a recipe- or resolution-matched EfficientNet member for E2;
- a noise-dimension control for E1's capacity.

## P12 — Combined frozen backbones: results (`runs/p12_combined_backbones/`; code `2a930dc`; raw record `ef3ecd4`)

**Status.** Post-hoc; development cross-validation only; not a held-out result. The plan above was approved and committed before any P12 code. The prototype is not changed.

### Run record
- `python scripts/run_p12.py` ran once (2026-12-01) at commit `2a930dc` on a clean tree, in 418 s (`log.txt`). There was no dry run.
- **Environment checks passed:** library versions match `requirements.lock`, the whole tree was clean, and the training code is unchanged since `40f5979`.
- **Gates** (`gate.json`):
  - G1: the EfficientNet-B0 embeddings match their manifests and the P3b record.
  - G2: the stored P3b predictions come from commit `c33ee96` (clean tree, the current folds, seeds 0–2, 15 runs) and are aligned image by image with the F5_R4 file.
  - G0: F5_R4 image-only, rebuilt through the P12 code, reproduced the stored P9 predictions exactly in all 15 (seed, fold) cells (maximum difference 0.0).
- **Departures from the plan:** none. The code review's 9 confirmed issues were fixed before the code commit (`2a930dc`).

### Pre-registered decisions (Holm across the 2 primaries within each metric; intersection–union rule; SESOI 0.02)

| Comparison | Balanced accuracy | Macro-F1 | Decision |
|---|---|---|---|
| E1: image-only head on [F5, EfficientNet-B0] − F5_R4 image-only | +0.007 [−0.033, +0.047], Holm p = 0.67 | +0.009 [−0.030, +0.049], Holm p = 1.00 | **inconclusive** |
| E2: mean of F5_R4 and the stored EfficientNet-B0 member − mean of two F5_R4 seeds | −0.010 [−0.034, +0.015], Holm p = 0.67 | −0.006 [−0.042, +0.030], Holm p = 1.00 | **inconclusive** |

**Notes to the table:**
- **Fold signs.** E1's fold-level balanced-accuracy differences are mixed: 3 positive and 2 negative (−0.014 to +0.032). E2's are 2 positive and 3 negative.
- **Equivalence** was not reached: every CI is wider than ±0.02.
- **Source:** `comparisons.json`.

**Labels:**
- **E1** adds inputs and parameters: 369,287 against 205,447 for the F5_R4 head (1.8×, all in the first layer; `log.txt`). It cannot separate added information from added capacity or dimension.
- **E2's EfficientNet-B0 member** is not matched to F5_R4 on resolution, coverage, recipe or calibration, and it is much weaker on its own (P3b). E2 therefore tests "adding the stored EfficientNet-B0 member" against "adding another F5 seed", not the backbone alone. With equal weights and a weaker member, "worse" was a plausible outcome.
- **F5/R4** was selected on these folds for attention_maskaug (P9 Stage D) and carried over to image-only. The differences may be slightly conservative for the combination (size unknown). Arm levels are optimistic and are kept in `results.json` only.

### Secondary (descriptive, uncorrected; no p values or intervals)

The mean over seeds of per-seed differences, each over all 8,005 out-of-fold predictions (`results.json` "secondary"):

| | Accuracy | Melanoma recall | Top-label ECE | Macro-AUROC | Melanoma recall under 30 (21 images) | Melanoma recall, vidir_molemax (19 images) |
|---|---|---|---|---|---|---|
| E1 − F5_R4 | +0.015 | −0.039 | +0.003 | −0.002 | −0.063 | −0.035 |
| E2 mix − control | +0.001 | −0.038 | −0.055 | −0.003 | −0.127 | −0.018 |

**Per-class recall differences** (the plan's fixed 7-class table):

| | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| E1 − F5_R4 | +0.056 | +0.015 | +0.009 | +0.000 | −0.039 | +0.024 | −0.018 |
| E2 mix − control | +0.056 | −0.001 | −0.001 | −0.070 | −0.038 | +0.008 | −0.021 |

**Notes:**
- **akiec** was named in the plan as previewed: EfficientNet-B0's akiec F1 was at least DINOv2's in P8 §A.
- **Under 30.** The band was chosen knowing the audit's preview (P11); it is not confirmatory, and it rests on 21 images.
- **E2's lower ECE** comes from averaging with a different model, not from recalibration.
- **Melanoma recall**, a pre-specified secondary, was about 4 points lower with both combinations (903 melanoma images; descriptive, uncorrected, no intervals).

### What can and cannot be concluded

**Can:**
- **No gain was shown.** Neither concatenating the EfficientNet-B0 features (E1) nor averaging in the stored EfficientNet-B0 member (E2, against a second F5 seed) showed an improvement in development CV. The point estimates are within about ±1 point on both primary metrics.
- **These two combinations did not give a clear gain.** E1's intervals cannot exclude gains of up to about 5 points. E2's balanced-accuracy interval excludes gains above about 1.5 points (macro-F1: up to about 3) for adding the stored EfficientNet-B0 member instead of a second F5 seed. That is not equivalence under the rule, and it says nothing about the backbone alone. Neither can exclude losses of about 3–4 points.

**Cannot:**
- that EfficientNet-B0 features carry no useful information (E1 confounds information with capacity and dimension; E2 with resolution, coverage, recipe, calibration and member strength);
- anything on the test split;
- anything about the prototype ensemble.

**Next.** Not tested here:
- fine-tuning, which needs a GPU and is out of the project's CPU-only scope (synopsis_errata C6);
- more training data;
- a larger frozen backbone (e.g. DINOv2 ViT-L/14, a P9 "possible follow-up").

Whether any of them would help is unknown; each would need its own pre-registered plan.

## P13 — Larger frozen backbone (DINOv2 ViT-L/14 at 224 px): plan (approved by the owner on 2026-12-04, including the download; committed before any P13 code was written or run)

**Status.**
- Post-hoc, on development data only. No test-split file or test image is read.
- Written before any P13 code. The owner approved it on 2026-12-04 ("Approve plan and download"), with the draft text unchanged, including the one download named below. It is now binding; any change is recorded as a dated amendment before the run.
- Revised once, after an adversarial plan review (9 confirmed points), before submission.

**Question.** With the head, training recipe, resolution and crop held fixed, do frozen DINOv2 **ViT-L/14** features improve 7-class balanced accuracy and macro-F1 over frozen DINOv2 **ViT-B/14** features of the same geometry?
- **ViT-L features:** [CLS, mean of the patch tokens], 2,048 values.
- **ViT-B comparator:** P9 feature set F3: 224 px, about 75% coverage, [CLS, patch mean], 1,536 values.

**Why.** Every model so far uses frozen features, and P9's largest effect was resolution (exploratory, uncorrected), which suggests the frozen representation limits accuracy. Combining backbones showed no gain (P12). ViT-L was listed as a "possible follow-up" in the P9 plan (results.md, P9, "Considered and not included"). 224 px keeps the extraction to a few hours on CPU.

**Why this geometry and recipe.**
- **s224c224 (75% coverage)** matches the coverage of F5, the 518-px set. The cross-resolution contrast below, and any later 518-px ViT-L study, therefore hold coverage fixed.
- **R4** follows P12 and the prototype's configuration.

**What is already known (preview disclosure).** No ViT-L feature or result exists in the project. Known before this plan:
- **every P9 candidate's outer-fold balanced accuracy** for every arm (P9 appendix);
- **the P9 one-factor contrasts.** These include F3 − F1 at 224 px: more coverage slightly lowered balanced accuracy (−0.010 image-only).
- **At R4, ViT-B's F3 was the lowest 224-px image-only feature set:** F3_R4 0.623, against F0_R4 0.628, F1_R4 0.631 and F2_R4 0.654 (P9 appendix; candidate values, not estimates).
- **the P10 test results** (post-hoc second use of the test split), and **P11 and P12**.
- **Power** (expectation only; it changes no rule): the earlier backbone comparison had a minimum detectable effect of 3.8–7.8 points of balanced accuracy at 80% power (P11, B0, P3b). There is one primary comparison here (m = 1), but "inconclusive" remains likely unless ViT-L helps by several points.

### The download (needs the owner's explicit approval)

- **What:** `facebook/dinov2-large` from Hugging Face, pinned to revision `47b73eefe95e8d44ec3623f8890bd894b6ea2d6c`.
- **Files** (exactly these three):
  - `model.safetensors`: 1,217,522,888 bytes, SHA-256 `399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23`;
  - `config.json`: 549 bytes;
  - `preprocessor_config.json`: 436 bytes.

  In total, about 1.22 GB.
- **Licence:** Apache-2.0.
- **Source of these facts:** the Hugging Face model API, checked on 2026-12-02 (metadata only).
- **Not fetched:** the revision's other weights file (`pytorch_model.bin`, also about 1.2 GB) and its README.
- **How:**
  - `huggingface_hub.hf_hub_download` is called once for each of the three files at the pinned revision, into the local Hugging Face cache (outside the repository). There is no `snapshot_download`.
  - Recorded: the bytes fetched, the `huggingface_hub` and `hf-xet` versions, and the SHA-256 of all three files.
  - Everything after this runs offline (`HF_HUB_OFFLINE=1`, `local_files_only`).
  - Gate X1 runs before the download.

### Stage 1 — ViT-L features (development images only)

**Code.** A new script, `scripts/extract_p13_vitl.py`. The byte-pinned P9 and P10 extractor files are not edited. It reuses only these pure helpers from `src/feature_extraction/dinov2_multiview.py`: `dev_image_list`, `load_rgb`, `processor_kwargs`. One featurize/extract function is parameterised only by the model id, revision, weights hash and expected hidden size: 768 for ViT-B, 1024 for ViT-L, 257 tokens at 224 px. It serves both X1 and the ViT-L extraction.

The extractor:
- refuses uncommitted changes in src/, scripts/ or tests/;
- copies its console output to `runs/console_logs/p13_extract.log`.

**Inputs:**
- **Image list:** `dev_image_list`, i.e. the train and validation image manifests, which must equal the 8,005 IDs of `cv_folds.csv`. Nothing globs the image folder, and no test image is opened.
- **Geometry:** unit s224c224 (shortest edge 224, centre crop 224), the original view only. Batches of 2 from row 0, with 4 torch threads, exactly as F3 was extracted (its manifests: batch 2, 4 threads, BitImageProcessorPil).
- **Features:** [CLS, mean of the patch tokens] of the last hidden state, 2,048 float32 values. The model has hidden size 1024, 24 layers, 16 heads, patch 14 and no register tokens: 257 tokens at 224 px (its `config.json` at the pinned revision).

**Gates.** A failure stops P13, with a stop record.
- **X1, pipeline equivalence (before the download).** The P13 extraction function, run with the pinned, already-cached ViT-B/14 weights (SHA-256 `d73036b5…`, provenance.md), covers train-manifest rows 0–63 in batches of 2 from row 0. All 1,536 values must match the committed F3 features (`image_features/p9/dinov2mv_s224c224_orig_train_features.npy`) by image_id. The processor class must also match.
  - **Threshold:** 0.0 is expected. Any non-zero difference up to 1e-4 (P9's tolerance) is disclosed; a larger one stops P13.
- **X2, same preprocessing.** ViT-L's `preprocessor_config.json` must equal ViT-B's (cached revision `f9e44c8…`) as a complete dictionary. Both were checked on 2026-12-02 and are identical in all 12 keys: BitImageProcessor, resample 3, rescale 1/255, ImageNet mean/std, the do_* flags, size and crop. The instantiated processor class must also be BitImageProcessorPil, and the call-time overrides must equal `processor_kwargs("s224c224")`.
- **X3, the downloaded files.** The SHA-256 of all three files and the revision must equal the values above.

**Outputs:** `data/processed/HAM10000/image_features/p13/dinov2L_s224c224_orig_{train,validation}_{features.npy,index.csv,manifest.json}`.
- **Manifests record** the P9 fields:
  - unit, view, partition, rows, dimension and layout;
  - library versions, processor class and overrides, batch size, threads, `ids_sha256`;
  - the features and index SHA-256, and the code file hashes.

  They also record the model id, revision, the hashes of the weights and both JSON files, X1–X3, and the timings.
- **Write-once.** Finished files are created once (exclusive create). Partial work resumes from `.p13_progress/`, which is added to `.gitignore`.
- **Commit before training.** The features are committed before any training, as in P9 Stage B. That commit also adds a `docs/provenance.md` entry for the model, the downloaded files and the P13 feature files. The features are data derived from HAM10000 and fall under the repository's CC BY-NC 4.0 data licence (README).
- **File size.** The train array is 52,428,928 bytes: just over GitHub's 50 MiB warning, below its 100 MiB limit.

**Estimated time:** about 2.9–3.5 h of CPU, a lower bound.
- **Basis:** the F3 extraction itself ran at about 0.44 s/image (its manifests: 2,852.5 s for 6,400 and 705.6 s for 1,605 images). ViT-L needs about 3–3.5× the compute (weights 1.22 GB against 0.35 GB; the P9 plan said about 3×).
- **Machine conditions:** mains power, updates paused and OneDrive sync off, as in P9.
- **Disclosure rule:** a sustained rate more than 30% above 0.44 × 3.5 s/image is disclosed; the design does not change.

### Stage 2 — Comparison (development cross-validation)

**Runner:** `scripts/run_p13.py`.
- **Environment checks** (as in P12):
  - library versions match `requirements.lock`;
  - the whole tree is clean;
  - the training code is unchanged since the P9 runs (`40f5979`); no file in P9's training-code list is edited;
  - 4 torch threads.
- **File access.** An open-file audit hook (the P11 guard) enforces this allow-list:
  - `{train,validation}.csv`, `cv_folds.csv`, `cv_folds_manifest.json`;
  - the clinical-feature train and validation CSVs and their manifest (opened by `load_dev`);
  - `image_features/dinov2_{train,validation}_{embeddings.npy,index.csv,manifest.json}` (opened by `load_dev`);
  - the P9 s224c224 orig files (F3, through `with_feature_set`) and the P13 files;
  - `runs/p9_improvement/F3_R4/fusion_image/predictions.npz` and `runs/p9_improvement/F5_R4/fusion_image/predictions.npz`.

  Any path containing "test" is refused.

**Features.** The runner loads the P13 arrays itself; no training-code file is edited.
- **Integrity:** for each partition, the features and index files must match their manifest's SHA-256. The manifest must record `facebook/dinov2-large` at the pinned revision, the weights' SHA-256 and X1–X3 as passed.
- **Shape and alignment:** the arrays must be float32 (N, 2048) with row_index 0..N−1. Rows are joined by image_id, and the IDs and labels must equal `load_dev`'s development order.
- **Use:** the features are passed in with `dataclasses.replace(dev, x_img=...)`, as in P12 E1.

**G0.** Rebuild F3_R4 image-only through the P13 code path. Every (seed, fold) must reproduce the stored P9 predictions exactly: the same image order, and a maximum difference of 0.0 after the float32 cast, in all 15 cells.

**G2-style check of the stored F5_R4 predictions** (used only by the descriptive contrast):
- SHA-256 `27d392ec…`, as recorded in P12's gate.json;
- seeds 0–2, each development image once per seed;
- folds and labels equal to the committed ones;
- the same image order per (seed, fold) as F3_R4.

**L1, the single primary comparison.** ViT-L image-only (recipe R4, the committed 5 lesion-grouped folds, seeds 0–2, through `run_cv`, exactly as in P9) − F3_R4 image-only (from G0).
- **Test:** the corrected resampled t-test (Nadeau–Bengio) on the 5 seed-averaged fold differences, with df = 4 and n_test/n_train = 1/3. There is one primary comparison, so no Holm correction is needed.
- **Improvement:** p < 0.05 and a positive mean on both balanced accuracy and macro-F1.
- **Worse:** the mirror case.
- **Equivalent:** both 95% CIs within ±0.02.
- **Otherwise:** inconclusive.

**Report sentences, fixed now:**
- **Improvement:** "In development CV, ViT-L features improved balanced accuracy and macro-F1 over ViT-B at 224 px (pre-registered rule); this is not a held-out result."
- **Inconclusive:** "The comparison was inconclusive: a gain of a few points can be neither confirmed nor excluded."
- **Worse:** "ViT-L features were worse than ViT-B at 224 px in development CV (pre-registered rule)."

**Labels.**
- **Capacity.** The ViT-L head has 270,983 parameters against 205,447 (1.32×, all in the image encoder's first layer). L1 cannot separate the better representation from the added capacity and dimension.
- **Scope.** L1 holds only at s224c224 with R4. In P9, ViT-B's F3_R4 was the lowest 224-px image-only feature set at R4, and the result is not generalised to other geometries or recipes.
- **R4** was selected on these folds for attention_maskaug (P9 Stage D) and is used on both sides. Arm levels are optimistic and are kept in `results.json` only; the write-up reports differences.

**Secondary (descriptive, uncorrected; no p values or intervals; 3 decimals).** Each is computed per seed over all 8,005 out-of-fold predictions, and the per-seed differences are averaged:
- **for L1:** accuracy, melanoma recall, top-label ECE and macro-AUROC;
- **for L1:** melanoma recall under 30 (P11's band, chosen knowing the audit's preview) and on vidir_molemax (19 images);
- **for L1:** the 7-class recall table, in full; no class is singled out in the text;
- **one cross-resolution contrast,** ViT-L at 224 px − F5_R4 (ViT-B at 518 px), with the same pooled secondaries only.
  - Label: "different backbone (ViT-L vs ViT-B) and resolution (224 vs 518 px); coverage matched at 75%. F5/R4 was selected on these folds (P9 Stage D), so the F5_R4 side is optimistic. Descriptive; not a decision."
  - No balanced-accuracy or macro-F1 value of F5_R4 is quoted or derived (P11 rule).

**Outputs:** `runs/p13_vitl/`, containing:
- `gate.json` (G0 and the F5_R4 checks);
- the G0 and L1 `run_cv` records;
- `comparisons.json`, `results.json`, `log.txt`.

The runner refuses an existing folder and records repository-relative paths only, plus HEAD's commit hash.

**Estimated time:** about 7 minutes (P12 measured 418 s for a comparable rebuild plus one new arm).

### Process
1. Owner approval of this plan, including the download; commit the approved plan.
2. Write the code (extractor, runner, synthetic unit tests); adversarial code review; commit the code.
3. Run X1. Download the three files. Run X2–X3 and the extraction. Commit the features unchanged, with the provenance entry.
4. Run the comparison once; commit the raw record unchanged.
5. Write-up and skeptic audit; commit.

Pushing is asked separately.

### What will and will not be claimed
- **"Improvement"** would mean development-CV evidence under the pre-registered rule, nothing more. The test split is spent; a held-out claim would need a separate, pre-registered external validation.
- **The prototype is not changed by P13.** Switching it would need its own plan: an attention_maskaug arm with metadata, an ensemble rebuild, new caveats and P11's young-patient check.
- **The next step** depends on the result. If ViT-L at 224 px shows an improvement, a 518-px ViT-L study may be proposed as its own plan. Its extraction would take an estimated 18–21 h (P9's 518-px ViT-B time × 3–3.5).

**Not included:**
- ViT-L at 518 px or at 57% coverage;
- metadata arms;
- recipe or feature selection;
- flipped views or test-time augmentation;
- a source probe on the ViT-L features;
- external data.
