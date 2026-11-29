# Diagnosis report (research prototype): ISIC_0024400

**Predicted class: mel** (melanoma), probability 0.915 (mean of 15 models; SD across models 0.178).

| Class | Probability |
|---|---|
| mel (melanoma) | 0.915 |
| bkl (benign keratosis-like lesion) | 0.083 |
| nv (melanocytic nevus) | 0.001 |
| bcc (basal cell carcinoma) | 0.000 |
| akiec (actinic keratosis / intraepithelial carcinoma) | 0.000 |
| vasc (vascular lesion) | 0.000 |
| df (dermatofibroma) | 0.000 |

**Metadata used:** age 75.0, sex female, site missing.

**What moved p(mel)** (exact grouped Shapley values; they sum to the probability minus the background average 0.154):

- image: +0.733
- age: +0.026
- sex: -0.003
- site (not provided: encoded by a 'missing' input this model never saw in training): +0.005

Largest single-block occlusion drop: 0.1316. EigenCAM sign strength |r|: 0.01.

![explanations](figure.png)

The figure shows the 224 x 224 crop the model sees, EigenCAM (class-agnostic) and the occlusion map (blocks whose greying-out lowers p(mel) most are hottest).

**Notes**

- site "unknown" was recoded as missing (recorded "unknown" values push the model towards nv; see results.md P4-P6)
- This image matches development image ISIC_0024400 (fold 2; CLS max difference 0.0e+00): 9 of the 15 members trained on it, 3 used it for early stopping and 3 held it out, so this is NOT an out-of-sample prediction.
- Consistency check PASS: with the recorded metadata, the held-out seed-0 member reproduces its saved P3 probabilities to 1.0e-07 (tolerance 0.0001).
- The metadata used (age 75.0, sex female, site missing) differ from the record (age 75.0, sex female, site unknown); the report uses the metadata used.
- EigenCAM's orientation is weakly determined for this image (|r| = 0.01); its hot and cold regions could be swapped.

**Caveats**

- Research prototype; not a medical device and not for clinical decisions.
- Trained on HAM10000 dermoscopic images (7 classes) only; other image types or diseases are out of scope.
- Held-out test performance of this ensemble: balanced accuracy 0.685 [0.637, 0.736], macro-F1 0.678 (docs/results.md, P5), with metadata as recorded. The default recoding of "unknown" to missing was not evaluated on test; with all metadata missing the test ensemble also scored 0.685.
- Attention fusion was not shown to improve on the image-only model (H1 not supported).
- Attention weights are not importance and are not shown. Shapley values are interventional and approximate per case.
- EigenCAM is class-agnostic (backbone-level): it does not show why the model chose a class.
- Occlusion uses grey blocks the model never saw in training; maps are nearly flat for very confident predictions.
