# References

Every entry below was checked against a primary bibliographic record on 2026-12-01: Crossref, arXiv, PMLR, NeurIPS or Harvard Dataverse. Each entry names its record. There are two exceptions, both explained in their entries:
- Holm 1979 has no working DOI, and its details come from secondary indexes.
- RISE's BMVC venue comes from an index record.

**Scope of the check.** It covers metadata only: authors, title, venue, volume, pages, year and identifier. It does not cover what the papers say. Attributing a standard method to its paper is not flagged. Where this repository attributes a specific finding or rule to a paper, the entry says whether that has been checked against the full text. Check the original before quoting it in the report.

## Dataset

- P. Tschandl, C. Rosendahl and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions", *Scientific Data* 5, 180161, 2018. doi:10.1038/sdata.2018.161 (Crossref).
- P. Tschandl, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions", Harvard Dataverse, 2018, V4 (released 2023-02-07), doi:10.7910/DVN/DBW86T. Terms of use: Creative Commons Attribution-NonCommercial 4.0 International (Dataverse metadata).

## Backbones

- M. Oquab et al., "DINOv2: Learning robust visual features without supervision", *Transactions on Machine Learning Research*, 2024. arXiv:2304.07193 (arXiv; the TMLR bibliography page). The repository uses `facebook/dinov2-base` at the revision recorded in [provenance.md](provenance.md).
  - Not verified here: the claim (results.md, P3b) that DINOv2 was pretrained on LVD-142M. It comes from the model card and paper and has not been checked against the full text.
- K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition", CVPR 2016, pp. 770–778. doi:10.1109/CVPR.2016.90 (Crossref).
- M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks", ICML 2019, PMLR 97, pp. 6105–6114 (PMLR).

## Close prior work on metadata fusion

- A. G. C. Pacheco and R. A. Krohling, "An attention-based mechanism to combine images and metadata in deep learning models applied to skin cancer classification" (MetaBlock), *IEEE Journal of Biomedical and Health Informatics* 25(9), 3554–3563, 2021. doi:10.1109/JBHI.2021.3062002 (Crossref, PubMed 33635800).
  - Not verified here: which datasets it was evaluated on (synopsis_errata.md, "Close prior work"). Confirm this in the paper's experiments section.
- P. H. G. Bouzon, W. F. da Rocha, L. A. Souza and A. G. C. Pacheco, "MetaBlock-SE: a method to deal with missing metadata in multimodal skin cancer classification", *IEEE Journal of Biomedical and Health Informatics* 29(12), 8855–8862, 2025. doi:10.1109/JBHI.2025.3612837 (Crossref, PubMed 41359712).
- M. Van Ness, T. M. Bosschieter, R. Halpin-Gregorio and M. Udell, "The missing indicator method: from low to high dimensions", Proc. 29th ACM SIGKDD (KDD 2023), pp. 5004–5015. doi:10.1145/3580305.3599911 (Crossref); arXiv:2211.09259.
- Q. Zhang, H. Wu, C. Zhang, Q. Hu, H. Fu, J. T. Zhou and X. Peng, "Provable dynamic fusion for low-quality multimodal data" (QMF), ICML 2023, PMLR 202, pp. 41753–41769 (PMLR).
- A. Barua, M. M. A. Khan, A. Iktidar and M. S. Islam, "Masked privileged-information distillation for multimodal skin lesion classification under missing clinical metadata", arXiv:2610.03991, October 2026. A preprint; its arXiv record gives no venue.
- Y. Zhuo, J. Yan, F. Liu, L. Liu, Z. Chen, Z. Luo and Z. Xie, "GAMF-Net: grouped availability-aware multimodal fusion for smartphone skin lesion classification", arXiv:2610.28129, October 2026. The authors' arXiv comment says "Accepted at MMM 2027". The conference version was not found on 2026-12-01; cite the published version once it exists.
- B. Cassidy, C. Kendrick, A. Brodzicki, J. Jaworek-Korjakowska and M. H. Yap, "Analysis of the ISIC image datasets: usage, benchmarks and recommendations", *Medical Image Analysis* 75, 102305, 2022. doi:10.1016/j.media.2021.102305 (Crossref).

## Statistics

- C. Nadeau and Y. Bengio, "Inference for the generalization error", *Machine Learning* 52(3), 239–281, 2003. doi:10.1023/A:1024068626366 (Crossref). Source of the corrected resampled t-test.
- R. R. Bouckaert and E. Frank, "Evaluating the replicability of significance tests for comparing learning algorithms", PAKDD 2004, LNCS, pp. 3–12. doi:10.1007/978-3-540-24775-3_3 (Crossref). Cited in `src/evaluation/metrics.py`. The rule stated there has not been checked against the full text.
- S. Holm, "A simple sequentially rejective multiple test procedure", *Scandinavian Journal of Statistics* 6(2), 65–70, 1979. JSTOR stable URL https://www.jstor.org/stable/4615733.
  - DOI 10.2307/4615733, which some indexes list, returned HTTP 404 at doi.org and Crossref, so cite the JSTOR URL.
  - The volume, pages and year come from Semantic Scholar and library catalogue records. The JSTOR page itself could not be fetched.
- R. L. Berger, "Multiparameter hypothesis testing and acceptance sampling", *Technometrics* 24(4), 295–300, 1982. doi:10.1080/00401706.1982.10487790 (Crossref; a JSTOR record, doi:10.2307/1267823, also exists). The intersection–union principle behind the "both balanced accuracy and macro-F1" decision rule.
- D. J. Schuirmann, "A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability", *Journal of Pharmacokinetics and Biopharmaceutics* 15(6), 657–680, 1987. doi:10.1007/bf01068419 (Crossref).
  - Equivalence testing against a margin, as in the project's "equivalent" label (95% CI within ±0.02).
  - The project's CI-inclusion rule is stricter than the TOST procedure: a 95% CI corresponds to two 2.5% one-sided tests.
- B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*, Chapman & Hall, 1993. doi:10.1007/978-1-4899-4541-9 (Crossref record of the 1993 edition).

## Calibration

- C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On calibration of modern neural networks", ICML 2017, PMLR 70, pp. 1321–1330 (PMLR). The project computes top-label expected calibration error with 15 equal-width bins (`src/evaluation/metrics.py`).

## Explainability

- L. S. Shapley, "A value for n-person games", in *Contributions to the Theory of Games II*, Annals of Mathematics Studies 28, 1953. Crossref's chapter record (Princeton UP, doi:10.1515/9781400881970-018) gives pp. 307–318. The commonly cited 307–317 appears in the title of the reprint in *Classics in Game Theory* (Princeton UP, 1997, pp. 69–79, doi:10.1515/9781400829156-012).
- S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions" (SHAP), NeurIPS 2017. arXiv:1705.07874 (arXiv comment: "To appear in NIPS 2017"); the proceedings page was not fetched.
- M. B. Muhammad and M. Yeasin, "Eigen-CAM: Class activation map using principal components", IJCNN 2020, pp. 1–7. doi:10.1109/IJCNN48605.2020.9206626 (Crossref); arXiv:2008.00299.
- M. D. Zeiler and R. Fergus, "Visualizing and understanding convolutional networks", ECCV 2014, LNCS, pp. 818–833. doi:10.1007/978-3-319-10590-1_53 (Crossref). Occlusion sensitivity.
- V. Petsiuk, A. Das and K. Saenko, "RISE: Randomized input sampling for explanation of black-box models", BMVC 2018. arXiv:1806.07421.
  - The BMVC venue was confirmed only through an index record.
  - Deletion and insertion curves; this has not been checked against the full text (`src/explain/xai.py`).
- J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt and B. Kim, "Sanity checks for saliency maps", NeurIPS 2018 (Advances in Neural Information Processing Systems 31); arXiv:1810.03292 (NeurIPS proceedings page). The randomisation check.
  - Not verified here: the statement at results.md (P6 amendment) about which rank correlations the paper reports. It has not been checked against the full text.

## Not in this list

The synopsis's own reference list (refs [6], [9], [11], [15], [18]–[20], cited in [synopsis_errata.md](synopsis_errata.md)) is in the team's synopsis, which is not in this repository. Check it against the original records before the final report.
