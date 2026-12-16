# VesselGard: experimental protocol

Fixed by the team before training (9–10 Dec 2026). Deviations are listed in [`../CHANGELOG.md`](../CHANGELOG.md).
The instructor confirmed on 9 Dec that there is no classical baseline: one deep-learning model is trained on original, enhanced and both inputs, and the original input is the reference.

## Rules
1. **Only the input changes between studies.** Architecture, training, split, post-processing and metrics are identical for the three studies.
2. **The testset is sealed.** Every choice (thresholds, model, stage-2 filter) is made on the valset. Each final model is evaluated on the testset once, and each opening is logged in `testset_access_log.jsonl`.
3. **The data is frozen.** No re-splitting, re-enhancing or re-normalising.

## Data
- ARCADE stenosis subset, 512×512 grayscale frames, binary stenosis masks.
- Split: trainset 989 / valset 193 / testset 300 (the official test set, untouched).
- Leakage control: ARCADE has no patient IDs, so near-duplicate frames are grouped into clusters, and a cluster never crosses splits.

| Study | Input (2 channels) | Role |
|---|---|---|
| 1 | original + original | reference |
| 2 | enhanced + enhanced | enhanced |
| 3 | original + enhanced | fused |

Enhancement: Anscombe transform + non-local-means denoising, top-hat flattening, CLAHE.

## Stage 1: segmentation network
- nnU-Net v2, residual-encoder U-Net (ResEnc-M), 2d, the same plans for all three studies.
- Default nnU-Net training: Dice + cross-entropy loss, SGD, default augmentation, 250 epochs.
- A pilot run measured the epoch time before full training.
- The decision threshold and minimum lesion area are calibrated on the valset: the highest precision with recall at least equal to Study 1's.

## Stage 2: false-positive filter
- Candidate lesions are described by the probabilities from the 3 models, their shape, contrast and vesselness.
- Compared: random forest, XGBoost, stacking, and the mean of the three models. Chosen by 5-fold cross-validation on the valset, grouped by cluster.

## Representation study
- On the best study only: a U-Net with a random, ImageNet or SimCLR-pretrained encoder, plus a linear probe and PCA/t-SNE plots.

## Evaluation
- Pixel precision, recall and F1 (pooled and per image), lesion-level detection and false positives per image.
- 95% bootstrap confidence intervals and paired tests (Wilcoxon-Holm, McNemar).
- Error analysis: where the false positives are, errors by lesion size, and best and worst cases.
