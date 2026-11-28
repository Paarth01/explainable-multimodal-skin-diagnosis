# HAM10000 DINOv2 image-only baseline

Adds a frozen-feature image-only baseline: balanced multinomial logistic regression and a class-weighted CPU MLP with early stopping on validation macro F1. It uses only train and validation partitions. See `docs/image_baseline_windows11.md`.
