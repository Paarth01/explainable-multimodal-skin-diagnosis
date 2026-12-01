# Clinical feature contract

The clinical encoder (`src/preprocessing/clinical_preprocessor.py`) turns `age`, `sex` and `localization` into a **26-column** vector. This document describes that vector as used by every reported model. It was rewritten on 2026-11-29; the original version described only the first (v1) pipeline.

## Inputs

`age` (years; may be missing), `sex` (`male`, `female`, `unknown`; may be missing) and `localization` (14 body sites or `unknown`; may be missing). HAM10000 records ages in 5-year steps (0, 5, …, 85).

## The 26 columns, in order

| # | Column | Meaning |
|---|---|---|
| 1 | `age_scaled` | (age − training mean) / training SD (population SD, ddof = 0); a missing age is first replaced by the training median |
| 2 | `age_reliable` | 1 if age is observed and finite, else 0 |
| 3 | `sex_reliable` | 1 if sex is a training category other than "unknown", else 0 |
| 4 | `localization_reliable` | 1 if site is a training category other than "unknown", else 0 |
| 5–9 | `sex__female`, `sex__male`, `sex___UNKNOWN_`, `sex___MISSING_`, `sex___UNSEEN_` | one-hot sex, with three reserved states |
| 10–23 | `localization__abdomen` … `localization__upper_extremity` | one-hot site: abdomen, acral, back, chest, ear, face, foot, genital, hand, lower extremity, neck, scalp, trunk, upper extremity |
| 24–26 | `localization___UNKNOWN_`, `localization___MISSING_`, `localization___UNSEEN_` | reserved site states |

**The reserved states are kept separate:**
- `__UNKNOWN__`: the record says "unknown";
- `__MISSING__`: no value at all;
- `__UNSEEN__`: a category never seen in training.

They are separate because in HAM10000 a recorded "unknown" is not neutral. It occurs almost only in one acquisition source and mostly for benign lesions (see [data_card.md](data_card.md)). Models that read the "unknown" code learn that association (results.md, P4–P6).

## Fitting: which encoder each result uses

- **Per fold.** Every cross-validation result (P2–P4, P7, P9), every P5 test member and both saved ensembles use an encoder **refitted on the three training folds of each outer fold** (`src/training/cv.py`, `prepare_fold`). The five fold encoders are saved as `artifacts/attention_ensemble/clinical_fold{0..4}.json` (P5) and `artifacts/attention_maskaug_ensemble_p9/clinical_fold{0..4}.json` (P9).
  - Their training median is 50 years in every fold.
  - Their training mean is 51.4–51.9 years, and their SD 16.8–17.0 years.
- **The v1 artifact.** `artifacts/preprocessing/clinical_preprocessor.json` and the `clinical_features_*.csv` files are the **v1 encoder**, fitted on the original training split only: median 50, mean 51.8, SD 16.9. They define the column order and the stored schema. No reported model uses their values for training.

Validation, test and inference rows are always transformed with an encoder fitted on training rows only.

## Properties to know

- **Never-active columns.** `sex___MISSING_`, `sex___UNSEEN_`, `localization___MISSING_` and `localization___UNSEEN_` are 0 in every development row (P8, section I).
  - In models trained without masking augmentation, their weights are never trained.
  - Masking augmentation (`mask_p` = 0.25) activates the `__MISSING__` columns during training, but never `__UNSEEN__`.
  - The prototype (`scripts/diagnose.py`) labels such inputs in its report.
- **Two of the flags are redundant; the age flag is not.**
  - **Sex and site flags.** `sex_reliable` = 1 − (the three reserved sex columns), and the same holds for site. These two flags are not inputs to the sex or site tokens, so they matter only for the reliability mask, which uses them to exclude tokens.
  - **Age flag.** `age_reliable` is **not** redundant. After median imputation, a missing age and an observed age of 50 have the same `age_scaled`, so `age_reliable` is the only column that separates them. It is an input to the age token in every fusion mode.
- **How FusionNet reads the vector.** It uses `age_scaled` and `age_reliable` for the age token, the five sex columns for the sex token, and the 17 site columns for the site token. `sex_reliable` and `localization_reliable` enter only through the reliability mask.
- **Age 0** (35 development images, all from one source) is kept as an observed age with `age_reliable` = 1. Treating it as missing instead left all three H1 decisions unchanged (results.md, P7).
- **The flags measure input quality, not clinical confidence.** A flag says whether a value is usable. It is not the probability that the recorded value is true.
