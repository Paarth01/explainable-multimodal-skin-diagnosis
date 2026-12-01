# Data card: HAM10000 as used in this project

Most development-pool figures were computed by `scripts/run_p8_supplementary.py` (section I, `runs/p8_supplementary/results.json`). The vidir_modern 84% / 52% comparison was computed directly from the development CSVs during the documentation audit. The recording quirks were computed from the development CSVs (train.csv + validation.csv); the cross-source predictions come from results.md, P8 addendum A2. The split facts come from [provenance.md](provenance.md).

## Source and licence

- **Citation.** P. Tschandl, C. Rosendahl and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions", *Scientific Data* 5, 180161 (2018).
- **Licence.** The Harvard Dataverse record (doi:10.7910/DVN/DBW86T, version 4.0) gives the terms of use as **CC BY-NC 4.0** ([licence text](https://creativecommons.org/licenses/by-nc/4.0/)). The files in this repository derived from it (`data/`, `artifacts/`, `runs/`) stay under the same terms; everything else in the repository (code and documentation) is MIT-licensed (README.md, "Data").

## Images and splits

- **Images.** 10,015 dermoscopic JPEGs (600 × 450). 2 exact duplicates were removed by SHA-256, leaving **10,013 images**.
- **Split.** The split is lesion-grouped and class-stratified (`create_dataset_splits.py`, seed 42):

  | Partition | Images | Lesions |
  |---|---|---|
  | train | 6,400 | 4,780 |
  | validation | 1,605 | 1,196 |
  | test | 2,008 | 1,494 |

  It must never be regenerated: with today's scikit-learn the same script produces a different split (provenance.md).
- **Not patient-grouped.** HAM10000 has no patient IDs.
- **Development pool.** Train + validation: 8,005 images and 5,976 lesions, in 5 lesion-grouped CV folds.
- **The models' view of each image.** The P2–P8 models (and the P5 prototype ensemble) see a 224 × 224 centre crop of a 256-pixel resize, which keeps about 57% of the image area. P9 also used a 224 × 224 crop of a 224-pixel resize and a 518 × 518 crop of a 518-pixel resize (about 75%); the default P9 prototype ensemble uses the 518-px view.

## Classes

| | akiec | bcc | bkl | df | mel | nv | vasc |
|---|---|---|---|---|---|---|---|
| development pool | 256 | 399 | 886 | 90 | 903 | 5,360 | 111 |
| test | 71 | 115 | 213 | 25 | 210 | 1,343 | 31 |

nv is 67% of the images, so accuracy is never a headline metric. df and vasc are small: on test, one image moves their recall by 3–4 points.

## Acquisition source and diagnosis type (development pool)

Neither the source (`dataset`) nor the diagnosis type (`dx_type`) is ever a model input. Both are strongly tied to the class.

| Source | akiec | bcc | bkl | df | mel | nv | vasc | Total |
|---|---|---|---|---|---|---|---|---|
| rosendahl | 231 | 222 | 389 | 24 | 287 | 604 | 3 | 1,760 |
| vidir_modern | 25 | 171 | 389 | 40 | 548 | 1,450 | 64 | 2,687 |
| vidir_molemax | 0 | 1 | 100 | 22 | 19 | 3,019 | 42 | 3,203 |
| vienna_dias | 0 | 5 | 8 | 4 | 49 | 287 | 2 | 355 |

- **By diagnosis type:**
  - `follow_up`: 3,005 images, all nv.
  - `confocal`: 59 images, all bkl.
  - `consensus`: 717 images, mostly nv and bkl.
  - `histo`: every class; it covers all akiec, bcc and mel.
- **Effect on the models.** The models do much worse on some sources (P8, section D). Melanomas from vidir_molemax, a source that is 94% nv, are almost all missed: recall 0.11–0.14, though there are only 19 such images. The image-only model fails too, so metadata does not cause this. A source shortcut (acquisition differences visible in the images) is one possible explanation. P11 (post-hoc, development data) found the source linearly decodable from the frozen image features: balanced accuracy 0.95 with the 224-px CLS and 0.99 with the 518-px features, also within nevi (results.md P11, B2). It is not shown that the models use it.

## Clinical metadata (development pool)

| Source | Age missing | Age 0 | Sex "unknown" | Site "unknown" | Images |
|---|---|---|---|---|---|
| rosendahl | 2 | 0 | 0 | 11 | 1,760 |
| vidir_modern | 41 | 35 | 47 | 164 | 2,687 |
| vidir_molemax | 1 | 0 | 0 | 9 | 3,203 |
| vienna_dias | 0 | 0 | 0 | 2 | 355 |

- **Age coding.** Ages are in 5-year steps from 0 to 85. Age 0 occurs only in vidir_modern; it may be a placeholder, and P7 tests treating it as missing.
- **Where "unknown" comes from.** Almost all recorded "unknown" values, and most missing ages, come from **one source (vidir_modern)**.
  - Models that read the "unknown" code learn "unknown ⇒ nv" (P4–P6).
  - Within vidir_modern, unknown-site records are 84% nv, against 52% for records with a recorded site. So the association reflects how that source recorded metadata, not only its class mix.
- **Naturally incomplete records.** 203 development images have age missing or sex/site "unknown": 172 nv, 18 bkl, 8 mel and 5 bcc.
- **Encoding.** See [clinical_feature_contract.md](clinical_feature_contract.md).

## Recording quirks

- **Duplicate metadata file (removed).** The download included `HAM10000_metadata`, a byte-identical copy of `HAM10000_metadata.csv` without the extension. It was removed on 2026-11-30 and stays in git history; the root scripts read the `.csv`.
- **One lesion with two sites.** Lesion HAM_0000871 (3 melanoma images) is recorded as chest twice and trunk once. It is the only development lesion whose site differs between its images; sex, age and diagnosis never differ within a lesion.
- **Lesions imaged in two sources.** 6 melanoma lesions have images from both vidir_modern and vidir_molemax, one vidir_molemax image each (6 of the 19 vidir_molemax melanomas). Lesion-grouped folds keep each lesion's images together. All 6 vidir_molemax images are missed, while a vidir_modern image of the same lesion is recognised in 3 (image-only) or 4 (attention) of the 6 lesions (results.md, P8 addendum A2).

## Near-duplicate check (proxy)

- **Method.** Cosine similarity of DINOv2 CLS embeddings between images in *different* CV folds, which are always different lesions.
- **Result.** 0 pairs reach ≥ 0.99, 1 pair reaches ≥ 0.97 (ISIC_0030692 ~ ISIC_0029670, both nv), and 325 pairs reach ≥ 0.95.
- **Limits.** This is only a proxy: no pair was inspected visually.
- **Earlier check.** The 2026-11-28 audit ran the same check across the train, validation and test splits and found 0 pairs ≥ 0.99 and 1 test–train pair ≥ 0.97. That audit report is kept outside the repository.

## Known limitations

- No patient grouping.
- One dataset, so there is no external validation.
- Strong source × class confounding.
- Binned ages.
- Small minority classes.
- Recorded "unknown" values carry label information.
