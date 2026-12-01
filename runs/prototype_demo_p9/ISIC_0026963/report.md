# Diagnosis report (research prototype): ISIC_0026963

**Predicted class: bkl** (benign keratosis-like lesion), probability 0.495 (mean of 15 models; SD across models 0.444).

| Class | Probability |
|---|---|
| bkl (benign keratosis-like lesion) | 0.495 |
| mel (melanoma) | 0.478 |
| bcc (basal cell carcinoma) | 0.015 |
| nv (melanocytic nevus) | 0.011 |
| akiec (actinic keratosis / intraepithelial carcinoma) | 0.001 |
| vasc (vascular lesion) | 0.000 |
| df (dermatofibroma) | 0.000 |

**Metadata used:** age 65.0, sex male, site face.

**What moved p(bkl)** (exact grouped Shapley values; they sum to the probability minus the background average 0.137):

- image: +0.337
- age: +0.014
- sex: +0.001
- site: +0.006

Largest single-block occlusion drop: 0.0916. EigenCAM sign strength |r|: 0.10.

![explanations](figure.png)

The figure shows the 518 x 518 crop the model sees (displayed at 224 x 224), EigenCAM (class-agnostic) and the occlusion map (blocks whose greying-out lowers p(bkl) most are hottest).

**Notes**

- This image matches development image ISIC_0026963 (fold 3; CLS max difference 1.5e-05): 9 of the 15 members trained on it, 3 used it for early stopping and 3 held it out, so this is NOT an out-of-sample prediction.
- Consistency check PASS: with the recorded metadata, the held-out seed-0 member reproduces its saved out-of-fold probabilities (runs/p9_improvement/F5_R4/attention_maskaug/predictions.npz) to 1.8e-08 (tolerance 0.0001).
- EigenCAM's orientation is weakly determined for this image (|r| = 0.10); its hot and cold regions could be swapped.

**Caveats**

- Research prototype; not a medical device and not for clinical decisions.
- Trained on HAM10000 dermoscopic images (7 classes) only; other image types or diseases are out of scope.
- No held-out test estimate exists for this ensemble: it was built in P9, after the test set had been used once (P5), and was never evaluated on it. Development cross-validation estimate of the P9 procedure for this arm (single models): balanced accuracy 0.660, macro-F1 0.639 (docs/results.md, P9), with metadata as recorded ("unknown" kept). The default recoding of "unknown" to missing was not evaluated for this ensemble (the P8 addendum evaluated it for the P5 ensemble only). The P5 held-out result belongs to the earlier 224-px ensemble.
- Attention fusion was not shown to improve on the image-only model (H1 not supported in P3, P5 or P9).
- Trained with masking augmentation, so missing sex or site (including "unknown" recoded as missing) are inputs it has seen in training.
- Attention weights are not importance and are not shown. Shapley values are interventional and approximate per case.
- EigenCAM is class-agnostic (backbone-level): it does not show why the model chose a class.
- Occlusion uses grey blocks the model never saw in training; maps are nearly flat for very confident predictions. The P6 faithfulness checks were run on the 224-px P3 model; the 518-px explanations were not re-tested.
