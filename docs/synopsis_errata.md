# Synopsis errata and reconciliation

This document covers the synopsis *"Explainable Multimodal Skin Disease Diagnosis"* (team MP2026CSE246, September 2026; file `Synopsis Major Project (1).docx`). It lists the statements that are wrong, that the completed experiments now answer, or that describe a method that was changed. It is meant for revising the synopsis and for writing the final report.

**Sources.** Each correction cites its evidence in this repository. Results: [results.md](results.md). Design: [architecture.md](architecture.md). Provenance: [provenance.md](provenance.md). Reference numbers [n] are those of the synopsis's own reference list.

**Companion file.** A copy of the synopsis with these corrections as Word tracked changes and comments is in `deliverables/` (see the end of this document). The original file is unchanged.

**Severity:**
- **A**: false; must be removed or corrected in anything submitted from now on.
- **B**: a stated intention or expectation that the results now answer; update it in the final report.
- **C**: a planned method that was deliberately changed; document it as a deviation.
- **D**: document hygiene.

## A. False statements (correct before any further submission)

| # | Where | The synopsis says | Problem | Correction | Evidence |
|---|---|---|---|---|---|
| A1 | Conclusion | "…able to yield 78.38% of overall test accuracy which is higher than those for ResNet50 and EfficientNetB0…" | **Fabricated.** It was written before any experiment existed; no run ever produced it. | Report the real results (see the replacement text below). Never cite 78.38%. | provenance.md, "Existing results and their status"; results.md P5 |
| A2 | Conclusion | "…the proposed approach was found to be the excellent integration of visual and clinical context, which enabled us to classify the diseases in a better way…" | Not supported. Attention fusion was not shown to improve on image-only, in CV or on test. | "Attention fusion was not shown to improve on the image-only model with the same backbone (inconclusive in CV and on the held-out test)." | results.md P3, P5 family A |
| A3 | Conclusion | "SHAP and EigenCAM were utilized as complementary explanations…to increase the transparency…" | Written as already done, before it was done. EigenCAM was later not shown to be faithful to the classifier. | Describe P6 as actually run (see C4, C5). | results.md P6 |
| A4 | Literature Review (last paragraph) | "Performance of the suggested framework was compared with other state-of-the-art frameworks…recently published" | No such comparison was made. Numbers from papers with different splits and preprocessing are not directly comparable, as the synopsis's own Problem Statement notes. | "The framework is compared with frozen-feature ResNet50 and EfficientNet-B0 image-only baselines trained with the identical head, splits and recipe; published figures from other studies are not directly comparable." | results.md P3b, P5 family B |
| A5 | Methodology, Image Feature Extraction | "DINOv2 model is a self-supervised Vision Transformer that is trained…through weak supervision" | Contradictory. DINOv2 is self-supervised and trained without labels or text (Oquab et al. 2023, reference [11]: "…without supervision"). | "…a self-supervised Vision Transformer, pre-trained on curated images without labels." | ref. [11] |
| A6 | Objective 5; Methodology (XAI module and summary); Literature Review (last paragraph); Introduction; Expected Outcomes | "EigenCAM would be used to create class-level heat maps from the DINOv2 image encoder"; "applied to the diagnostically significant image regions"; "explains the results…visually and metadata-wise…using EigenCAM and SHAP" | EigenCAM is **class-agnostic**: it takes the first principal component of the activations and uses no class information. On a frozen backbone it cannot reflect the classifier's decision. P6 did not show it to be faithful to the classifier (the sign-rule orientation was worse than random on insertion), and found no agreement with occlusion on average. | "EigenCAM visualises the dominant spatial component of the frozen DINOv2 features (class-agnostic, backbone-level). Class-specific image explanations come from occlusion maps, whose deletion/insertion curves beat a random ordering under the same grey-block perturbation." | results.md P6 §3 |
| A7 | Abstract; Literature Review (last paragraph) | "a novel attention-based multimodal model is proposed"; "the two novel features of the suggested method" | Novelty overstated against the synopsis's own references. [19] Ou et al. 2022 already fuses images and metadata with self- and cross-attention, and [20] Ahammed et al. 2025 compares multimodal image + metadata architectures. | "An attention-based multimodal model is to be developed and evaluated in a controlled, backbone-fixed ablation with fidelity-tested explanations." This framing is what the Problem Statement already describes. | refs [19], [20] |
| A8 | Certificate | Enrollment numbers of Students 3 and 4 | Student 3's number has two digits transposed, and Student 4's equals Student 2's. Both disagree with the cover page and the Declaration. | Use the cover-page numbers, after the team confirms them. | the synopsis itself |
| A9 | Literature Review (Fiaz et al. paragraph) | "there has been no study that would use the multimodal fusion of image features and clinical metadata [6]" | False. The synopsis's own refs [18] Yap et al. 2018, [19] Ou et al. 2022 and [20] Ahammed et al. 2025 are such studies. | "However, this study did not fuse image features with clinical metadata [6]." | refs [18]–[20] |

**Replacement for the Conclusion's result sentences (A1–A3).**
- The performance numbers come from the pre-registered held-out test in P5 (2,008 images, 1,494 lesions), where each model is a 15-member cross-validation ensemble. P10 later used the test split a second time (post hoc), only to compare the two prototype ensembles (inconclusive; +0.018 of the +0.026 balanced-accuracy difference was already seen on this test split in P5; results.md, P10).
- The explanation results (last sentence) come from P6, on the development data (out-of-fold, individual members). No explanations were computed on the test set.

> On the held-out HAM10000 test split, in its pre-registered evaluation (P5), the DINOv2 attention-fusion model (an average of its 15 cross-validation models) reached a balanced accuracy of 0.685 [95% CI 0.637–0.736] and a macro-F1 of 0.678. Under the pre-registered decision rule, it improved on the frozen ResNet-50 image-only baseline (balanced accuracy 0.614; difference +0.072 [+0.020, +0.124]). Against EfficientNet-B0 (0.636) it was inconclusive: +0.049 [−0.004, +0.105], although the macro-F1 difference of +0.065 was significant. The difference from both baselines comes mainly from the DINOv2 backbone, since the DINOv2 image-only model reached the same balanced accuracy (0.685). Attention fusion was not shown to improve on image-only or plain concatenation. On the development data, exact grouped Shapley values gave the image about 80% of the total absolute attribution for the predicted-class probability; class-specific occlusion maps ranked image regions better than a random ordering on both deletion and insertion curves, under the same grey-block perturbation used to build them (a consistency check, not proof that the maps are correct), while EigenCAM, which is class-agnostic, did not.

**Plain accuracy and the fabricated figure.**
- Plain accuracy, which the synopsis used, is 0.793 for this ensemble. It is in `runs/p5_test/attempt_1/results.json` but was not a pre-registered metric.
- It is dominated by the majority class (nv, 67% of images), and the DINOv2 image-only ensemble reaches 0.786.
- A single trained model scores less than the ensemble: member-level balanced accuracy on test is 0.655 ± 0.015.
- Any coincidental closeness of these numbers to the fabricated 78.38% does not validate that figure.

## B. Expectations that the results now answer (update in the final report)

| # | Where | The synopsis says | What the experiments found | Evidence |
|---|---|---|---|---|
| B1 | Problem Statement; Methodology, Attention-based fusion | Fusion learns "the relative importance of each type of features"; the model "can assign attention weights in order to determine the importance of each modality" | **Attention weights are not importance.** The image also passes through the residual connection. P6: the attention weights put 77% on metadata tokens, while exact grouped Shapley values give the image about 80% of the total absolute attribution. Do not present attention weights as an explanation. | results.md P3 "Attention diagnostics", P6 §1 |
| B2 | Introduction (contributions) | Attention-based fusion "to ensure better diagnoses" | H1 not supported: inconclusive in all 3 pre-registered comparisons, in CV and on test. | results.md P3, P5 family A |
| B3 | Expected Outcomes | "A definitive yes/no answer whether attention based multimodal fusion leads to improved performance" | The honest answer is "not shown". Equivalence (within ±0.02) was not established either, so neither a definitive yes nor a definitive no is available. | results.md P5 "Final status" |
| B4 | Expected Outcomes; Objective 6 | Comparison with ResNet50 and EfficientNet-B0 "trained under the same settings" | Done with frozen features and identical heads, not fine-tuning. The proposed system improved on ResNet-50 in CV and on test. Against EfficientNet-B0 it improved in CV but was inconclusive on test. In development CV, the image-only backbone difference accounts for +0.094 of the +0.100 balanced-accuracy gain over ResNet-50, and for +0.084 of +0.090 over EfficientNet-B0. | results.md P3b, P5 family B |
| B5 | Expected Outcomes | Visual explanations plus SHAP attributions "exemplified through case studies" | Delivered in P8 (section G): 7 case figures that combine the image explanations with that image's grouped Shapley values and metadata, plus the Shapley values of the 6 unknown-site melanomas. Per-image attributions are approximate. 5 of the 7 occlusion panels are uninformative, because the predictions are saturated or every block raises the target probability. | results.md P6 §3; P8 §G |
| B6 | Problem Statement | SHAP attributions should show "some indication of consistency" | Measured. Agreement is above a shuffle reference for the metadata-only ranking: by 0.24–0.29 between seeds and by 0.31 between backgrounds. Per-image metadata values change by 35–45% (median) between backgrounds. | results.md P6 §1 |
| B7 | Expected Outcomes; Algorithm 1 (step 11) | "An operational prototype"; "Diagnosis report generation" | Delivered as a research prototype: `scripts/diagnose.py` takes one image plus age, sex and site and writes a report. The report gives ensemble probabilities, exact grouped Shapley values, occlusion and EigenCAM, with caveats; demos are in `runs/prototype_demo/` (P5 ensemble) and `runs/prototype_demo_p9/` (P9 ensemble). It is not a medical device. Since P9 its default ensemble is the 518-px P9 ensemble; on test (P10, a post-hoc second use) it scored balanced accuracy 0.711 (from the P10 comparison that kept it as the default, on a test split used for the second time; not a clean held-out estimate), and the difference from the P5 ensemble was inconclusive (+0.018 of the +0.026 balanced-accuracy difference was already seen on this test split in P5). The P5 ensemble remains available. | README.md "Single-case prototype"; architecture.md §9.1; results.md P9, P10 |
| B8 | Expected Outcomes; Objective 6 | "A controlled ablation experiment – image only, metadata only, and multimodal fusion models using the same exact backbone and training process" | Done, with DINOv2 and the training recipe held fixed across the image-only, metadata-only and fusion arms. Every DINOv2 image-based model tested is far above metadata-only (development CV, post-hoc: +0.32 to +0.34 balanced accuracy, all p < 0.0001). Held-out test balanced accuracy: metadata-only 0.338, image-only 0.685, attention 0.685, concatenation 0.701. Fusion was not shown to improve on image-only (B2). | results.md P3, P5 "Per-arm test results", P8 §B |

## C. Planned methods that were changed (document as deviations)

| # | Synopsis plan | What was done | Why |
|---|---|---|---|
| C1 | Resize to 518 × 518 | 224 × 224 (resize 256, centre crop), DINOv2 CLS embedding | CPU only. The synopsis itself says resolution "will be verified later". The embeddings were extracted once and are cached. P9 later tested 518-px features in development cross-validation only: +0.035 to +0.051 balanced accuracy at equal coverage (exploratory, uncorrected one-factor contrast at the P3 recipe; results.md, P9). On test (P10, a post-hoc second use of the test split), the P9 pipeline's own part (518-px CLS + patch mean with recipe R4, together; not a resolution-only contrast) was +0.007 [−0.023, +0.037] balanced accuracy and +0.016 [−0.018, +0.048] macro-F1 (exploratory, uncorrected). |
| C2 | Median imputation and **label encoding** of sex and site | Train-fitted median imputation and standardised age. One-hot sex and site with separate `__MISSING__` / `__UNKNOWN__` / `__UNSEEN__` states and 3 reliability flags (26-d). One linear encoder per variable. | Label encoding imposes a false order. "unknown" is a recorded value associated with benign lesions, distinct from a missing value. |
| C3 | Paired t-tests | Corrected resampled t-test (Nadeau–Bengio) on 5 fold-level differences for CV, and a lesion-grouped paired bootstrap for test. Holm correction, with a pre-registered decision rule (smallest effect of interest 0.02). | A plain paired t-test on CV folds overstates significance, because the training sets overlap. |
| C4 | SHAP DeepExplainer | Exact grouped Shapley values over 4 players (image, age, sex, site), with all 16 coalitions and a 50-row interventional background. The `shap` library was not used. | Exact values are possible with 4 players. They equal what KernelSHAP estimates for the same grouping and background, with no sampling error. (DeepExplainer computes a different, per-feature DeepLIFT-based approximation.) |
| C5 | EigenCAM only, for images | EigenCAM kept, labelled class-agnostic. **Added:** class-specific occlusion, deletion/insertion faithfulness tests against a random ordering, and a randomisation check. | The synopsis's own Problem Statement: "plausibility and fidelity do not equate". |
| C6 | GPU "required"; DINOv2 fine-tuning or inference at 518 on a 12–16 GB GPU; cloud GPU | CPU only (Intel i5-1135G7, 15.7 GB RAM). Frozen backbones; only small heads are trained. | The project is CPU only, so the backbones were frozen. Frozen features also make every condition cheap and identical. Conclusions do not extend to fine-tuned models. |
| C7 | Experiment tracking with TensorBoard or W&B; hosted Git; Jupyter/Colab | Each cross-validation and P6 run writes a `results.json` (commit, environment, fold hash) under `runs/`; P5 records its environment in `environment.json`. Git, pushed to a public GitHub repository on 2026-11-30. Plain Python scripts. | Same reproducibility need, without extra infrastructure. |
| C8 | Matplotlib/Seaborn figures | Pillow-rendered figures: explanation figures (P6) and report figures (P8) — confusion matrices, learning curves, Shapley shares and degradation curves | Matplotlib is not installed in the pinned environment. |
| C9 | Dataset of 10,015 images | 10,013 images: 2 exact duplicates were removed by SHA-256. Lesion-grouped split: train 6,400 / validation 1,605 / test 2,008. Development CV over train + validation. | Prevents the same lesion, or the same image, appearing on both sides of a split. Not patient-grouped: HAM10000 has no patient IDs. |
| C10 | Metrics: "accuracy, precision, recall, F1 score and per-class metrics" | Primary: balanced accuracy and macro-F1. Descriptive: macro AUROC, per-class recall, calibration (ECE). Reported post-hoc in P8: accuracy, macro precision, weighted F1, Brier score and log loss for every main model; melanoma precision/recall/F1 on test for every main model; per-class precision/recall/F1 for the proposed model and the DINOv2, ResNet-50 and EfficientNet-B0 image-only baselines, in CV and on test; test macro-F1 and accuracy with all metadata missing; confusion-matrix figures. | Imbalance. The synopsis's own Problem Statement says overall accuracy is not enough. |
| C11 | (not in synopsis) | **Added:** the reliability-masking extension (H2) and a robustness study with missing, unknown and unseen metadata. | Found a failure mode in a synthetic 100% stress test (descriptive): "unknown" metadata lowers melanoma recall in fusion models without reliability masking (test: 0.62 → 0.27 for concatenation). |

## D. Document hygiene

| # | Where | Issue | Fix |
|---|---|---|---|
| D1 | Problem Statement | Citation placeholder "[X]" | Cite a source that actually supports the claim, after checking it. [18] Yap et al. 2018 (multimodal skin-lesion classification) is a candidate from the existing reference list. |
| D2 | Literature Review | "Table I below" is referenced, but no Table I exists | Add the table or remove the references to it. |
| D3 | Methodology | Fig. 1 (architecture) has no caption. It draws EigenCAM as explaining the classification output, but EigenCAM works on the backbone features. | Add the caption "Fig. 1. …". Attach EigenCAM to the DINOv2 feature extractor, and add occlusion as the class-specific method. |
| D4 | Methodology | Equations numbered out of order: (2) appears before (1) | Renumber in order of appearance. |
| D5 | Throughout | "In this paper" / "research paper" in a synopsis. The Conclusion is in the past tense for work that had not been done. | Use "this project". Keep the tense honest about what was and was not done. |
| D6 | Abstract; Dataset | The HAM10000 dataset paper is not cited. The Abstract cites "HAM10000 dataset [15]", but [15] is Maduranga and Nandasena (mobile CNN). | Cite P. Tschandl, C. Rosendahl and H. Kittler, *Scientific Data* 5, 180161 (2018), in both places. |
| D7 | Literature Review | "Like Manole et al., Badhon et al. … used Transfer Learning … using EfficientNet … [9]": the work is attributed to Badhon et al., but reference [9] is Manole et al. | "Manole et al. used transfer learning with EfficientNet … [9]". |
| D8 | Methodology, XAI module | The explanations "increase transparency, robustness, and clinical reliability" | Robustness and clinical reliability of explanations were not tested. Say "intended to increase transparency". |
| D9 | Methodology, XAI module | The added methods have no references | Add references for occlusion (Zeiler and Fergus, ECCV 2014), deletion/insertion curves (Petsiuk, Das and Saenko, RISE, BMVC 2018) and the randomisation check (Adebayo et al., NeurIPS 2018). |
| D10 | Methodology; evaluation | The statistical methods, the calibration metric and the CNN baselines that the project uses have no references | Add the methods references listed under "Prior work and references to add" below. |

## Prior work and references to add

**Positioning.** The individual components have prior work: metadata-driven attention or gating of image features (MetaBlock), missingness indicators (the missing indicator method) and quality-aware dynamic fusion (QMF). Missing metadata in skin-lesion fusion is addressed by a peer-reviewed MetaBlock extension (MetaBlock-SE, 2025) and by two 2026 preprints: residual gated fusion with random metadata masking (Barua et al.), and availability-aware fusion that reduces exactly to the image-only pathway when no metadata are available (GAMF-Net). All three use PAD-UFES-20, not HAM10000. This project's contribution is therefore not a new fusion block. It is the controlled study on HAM10000:
- the image backbone and training recipe held fixed across the image-only, metadata-only and fusion arms, with frozen CNN baselines that use identical heads;
- pre-registered decisions, lesion-grouped splits and a held-out test used once for them (a second, disclosed use in P10 compared only the two prototype ensembles);
- separate missing, "unknown" and unseen metadata states, which exposed the "unknown ⇒ nv" association;
- explanations checked for faithfulness, and inconclusive results reported as such.

Use this framing in the final report's literature review, and check the status of the preprint before citing it.

**Close prior work.** Found and checked during the 2026-11-28 audit; MetaBlock-SE and GAMF-Net were added, and checked against Crossref and arXiv, on 2026-11-29. Check each again against the original before citing.

| Work | Venue | Relevance here |
|---|---|---|
| A. G. C. Pacheco and R. A. Krohling, "An attention-based mechanism to combine images and metadata in deep learning models applied to skin cancer classification" (MetaBlock) | IEEE Journal of Biomedical and Health Informatics 25(9), 3554–3563, 2021 | Metadata-gated image features, evaluated on two datasets, which the authors' code identifies as ISIC 2019 (dermoscopic; its training set includes the HAM10000 images, with age, sex and anatomical site as metadata) and PAD-UFES-20 (smartphone clinical images). It has no dedicated mechanism for missing metadata. Its reported figures differ across secondary sources, so quote the original and confirm the datasets in its experiments section. |
| P. H. G. Bouzon, W. F. da Rocha, L. A. Souza and A. G. C. Pacheco, "MetaBlock-SE: a method to deal with missing metadata in multimodal skin cancer classification" | IEEE Journal of Biomedical and Health Informatics 29(12), 8855–8862, 2025 | Peer-reviewed extension of MetaBlock for missing or incomplete metadata; evaluated on PAD-UFES-20 and an extended version of it, not HAM10000. |
| M. Van Ness, T. M. Bosschieter, R. Halpin-Gregorio and M. Udell, "The missing indicator method: from low to high dimensions" | KDD 2023 | Indicators help when missingness carries label information, which is what the "unknown" association here shows. |
| Zhang et al., "Provable dynamic fusion for low-quality multimodal data" (QMF) | ICML 2023, PMLR 202 | Quality-aware dynamic fusion in general machine learning, not dermatology. |
| Barua et al., "Masked privileged-information distillation for multimodal skin lesion classification under missing clinical metadata" | arXiv 2610.03991, October 2026 (preprint, not peer-reviewed) | Close prior work for masking augmentation: residual gated fusion with random metadata masking, on PAD-UFES-20, not HAM10000. |
| Y. Zhuo, J. Yan, F. Liu, L. Liu, Z. Chen, Z. Luo and Z. Xie, "GAMF-Net: grouped availability-aware multimodal fusion for smartphone skin lesion classification" | arXiv 2610.28129, October 2026 (preprint, not peer-reviewed) | Close prior work for reliability masking (H2): field-level availability masks; only available metadata groups enter the fusion, and with no metadata the model reduces exactly to the image-only pathway. PAD-UFES-20, not HAM10000. |
| Cassidy et al., "Analysis of the ISIC image datasets: usage, benchmarks and recommendations" | Medical Image Analysis 75, 102305, 2022 | Duplicates and train/test leakage in ISIC data; supports de-duplication and lesion-grouped splits. |

**Methods references (D10).** Not yet checked in this project; check each against the original before citing. Lundberg and Lee (SHAP) and Muhammad and Yeasin (Eigen-CAM) are already in the synopsis's reference list.
- C. Nadeau and Y. Bengio, "Inference for the generalization error", *Machine Learning* 52(3), 239–281, 2003 (corrected resampled t-test).
- S. Holm, "A simple sequentially rejective multiple test procedure", *Scandinavian Journal of Statistics* 6(2), 65–70, 1979.
- B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993.
- L. S. Shapley, "A value for n-person games", in *Contributions to the Theory of Games II*, Annals of Mathematics Studies 28, 307–317, 1953.
- C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On calibration of modern neural networks", ICML 2017, PMLR 70, 1321–1330 (expected calibration error).
- K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition", CVPR 2016, 770–778 (ResNet-50).
- M. Tan and Q. V. Le, "EfficientNet: rethinking model scaling for convolutional neural networks", ICML 2019, PMLR 97, 6105–6114 (EfficientNet-B0).

## Tracked-changes copy

`deliverables/Synopsis_Major_Project_tracked_corrections.docx` is a copy of the synopsis with corrections made as Word **tracked changes** (author "Claude (AI-suggested)"), plus **comments**. A PDF showing the markup is next to it.
- **Tracked changes:** A1–A9, B2, C1–C4, C6–C8 (including removing OpenCV, which was not used), C10 and D7–D8.
- **Comments:**
  - where the team must decide or supply information: A8, D1–D6, D9 and D10 (D6 at both the Abstract and the Dataset section);
  - where results answer the synopsis's expectations: B1, B3, B4 and B6–B8;
  - for the A6 statements that remain in the Introduction, the methodology summary and Expected Outcomes (the Expected Outcomes comment also covers B5 and points to the P8 case studies);
  - for C9;
  - for the removed 78.38% (A1);
  - on close prior work, at the end of the Literature Review (see "Prior work and references to add");
  - a general note.
- **Not marked in the copy:** C5 (covered by the A6 edits) and C11 (an addition).
- **Regenerated after P8.** The copy was rebuilt on 2026-11-29 from the unchanged original, so its C8 and C10 changes, its B5 comment and its Conclusion text agree with this document. (The copy's Conclusion is a shortened version of the replacement text above, without the CIs of the differences or the macro-F1 clause.) The earlier, pre-P8 copy was deleted on 2026-11-30. The build tooling (edit specification and Word scripts) is in `deliverables/build/`.
- **Interaction with D2.** The A7 edit no longer refers to Table I, so it stands whether or not the team adds the table.

Accept or reject each change in Word (Review → Accept/Reject). The original file in Downloads is unchanged. The copy contains the team's names and enrollment numbers, so `deliverables/` is not committed to Git.
