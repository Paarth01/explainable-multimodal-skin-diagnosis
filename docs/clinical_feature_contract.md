# Clinical Feature Contract

## Inputs

The preprocessor requires `age`, `sex`, and `localization`.

## Outputs

The numerical feature vector contains:

1. `age_scaled`
2. `age_reliable`
3. `sex_reliable`
4. `localization_reliable`
5. One-hot columns for training-observed sex categories and reserved states
6. One-hot columns for training-observed localization categories and reserved states

The exact categorical columns are serialized in
`clinical_preprocessor.json`. Do not hardcode category counts in the model.

## Reliability semantics

| Feature | Reliability = 1 | Reliability = 0 |
|---|---|---|
| Age | finite, observed age | missing or non-finite age |
| Sex | category observed in training and not `unknown` | missing, explicit `unknown`, unseen |
| Localization | category observed in training and not `unknown` | missing, explicit `unknown`, unseen |

The one-hot representation distinguishes `__MISSING__`, `__UNKNOWN__`, and
`__UNSEEN__`. Reliability is an input-quality/availability signal, not a
clinical confidence score or a probability that the recorded value is true.

## Fitting protocol

Only training records may be used to estimate:
- age median,
- age mean and standard deviation,
- categorical vocabularies.

Validation, test, and inference records are transformed with the saved
training-fitted artifact.
