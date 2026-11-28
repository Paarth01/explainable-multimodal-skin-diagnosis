# Results log

Every number here comes from a saved run under `runs/`. Each `results.json` records the git commit, the environment and the SHA-256 of the fold file. **All results are cross-validation results on the development pool (train + validation, 8,005 images). The test split has not been used.**

## Protocol (applies to every experiment)

- 5 lesion-grouped, class-stratified folds (`data/processed/HAM10000/cv_folds.csv`).
- For outer fold *k*: train on 3 folds, select on inner fold (*k*+1) mod 5 (hyperparameters and early stopping), evaluate on fold *k*. There is no refit on train + inner.
- The image `StandardScaler` and the clinical preprocessor are refitted on the 3 training folds of each outer fold.
- Seeds 0, 1, 2. Logistic regression is deterministic, so its three seeds are identical.
- Reported as mean ± SD over the 15 (seed, fold) runs. "fold SD" is the SD of the 5 seed-averaged fold scores.
- **Model comparisons** use the Nadeau–Bengio corrected resampled t-test on the 5 fold-level differences, after averaging over seeds (J = 5, df = 4).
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

**Transparency note:** a seed-0 smoke run of `attention`, `attention_relmask` and `fusion_image` (written to a temporary folder, not kept) was seen before this plan was committed. The comparisons above were already fixed in `scripts/run_fusion.py` before that smoke run and were not changed afterwards.

### P3 pre-registration amendment (2026-11-28, before the full P3 run)

These changes came from an adversarial review of the P3 code (3 lenses, each checked by a skeptic). No correctness bug was found in the models. Verified:
- the masking reproduces the preprocessor's encoding of a missing value;
- the key-padding polarity is correct;
- the exact image-only fallback holds;
- training is deterministic.

The design gaps below were fixed before any full P3 result existed.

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
5. **Attention weights are not reported as modality importance.** The image also reaches the output through the residual path, and the weights ignore value-vector norms. Runs now also record the residual norm and the per-token contribution norms ‖W_o Σ_h a_hj v_hj‖. Both are descriptive only.
6. **Parameter counts** include only the components a mode actually builds.
7. **Masking-state caveat for P4.** Masking augmentation uses `__MISSING__`, which never occurs naturally for sex or site (natural gaps are `__UNKNOWN__`). Models trained without augmentation have an untrained `__MISSING__` input. P4 must therefore evaluate `__UNKNOWN__` and `__MISSING__` degradation separately.
8. **Reliability-mask caveat.** On clean data the reliability mask discards "unknown" values, which are label-informative here. `attention_relmask − attention_maskaug` on clean data measures that cost. It does not answer the robustness question, which belongs to P4.
9. **Corrected t-test edge case.** An identical difference in every fold now gives p = 0 (or p = 1 when the difference is exactly 0), not NaN.
