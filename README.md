# VesselGard: coronary stenosis segmentation on X-ray angiography (ARCADE)

> **Does image enhancement help a deep network find coronary stenoses?**
> VesselGard trains **the exact same nnU-Net model three times** on the ARCADE stenosis dataset and changes **only the input image**:
> the original frame, a vessel-enhanced frame, or both together. Everything else (architecture, loss, optimiser, epochs, augmentation,
> data split, threshold rule, metrics) is identical, so any difference between the three studies comes from the input.

| | |
|---|---|
| **Task** | Binary semantic segmentation of stenotic segments (≥ 50 % narrowing) in 2D X-ray coronary angiography (XCA) frames |
| **Dataset** | ARCADE, stenosis subset (Popov et al., *Scientific Data* 2024): 989 train / 193 validation / 300 test frames, 512 × 512 |
| **Model** | nnU-Net v2 (2.8.1), residual-encoder U-Net (`nnUNetPlannerResEncM`), 2D, 250 epochs, 140 M parameters |
| **Studies** | Study 1 `[raw, raw]` · Study 2 `[enh, enh]` · Study 3 `[raw, enh]` |
| **Main result** | Study 1 (original frames) is the best single model on the sealed test set: pooled pixel F1 **0.637**, per-image F1 **0.621**, **0.67** false-positive lesions per image. Enhancement did **not** help. |
| **External test** | Zero-shot on CADICA (42 patients, 6,126 keyframes, no fine-tuning): frame-level ROC-AUC **0.874**, lesion recall **0.649** at box IoU ≥ 0.1 |
| **Compute** | Kaggle, 2 × NVIDIA Tesla T4, 4 CPU cores |

> Research prototype for a Master 2 Pattern Recognition module project. **Not a medical device.**

---

## Table of contents

1. [Objectives](#1-objectives)
2. [Pipeline overview](#2-pipeline-overview)
3. [Dataset and data audit](#3-dataset-and-data-audit)
4. [Leak-free preprocessing and split](#4-leak-free-preprocessing-and-split)
5. [Image enhancement](#5-image-enhancement)
6. [The three experimental studies](#6-the-three-experimental-studies)
7. [Model architecture](#7-model-architecture)
8. [Training](#8-training)
9. [Calibration on the validation set](#9-calibration-on-the-validation-set)
10. [Evaluation protocol and metrics](#10-evaluation-protocol-and-metrics)
11. [Results](#11-results)
12. [External zero-shot evaluation on CADICA](#12-external-zero-shot-evaluation-on-cadica)
13. [Demo application](#13-demo-application)
14. [Repository structure](#14-repository-structure)
15. [Installation and dependencies](#15-installation-and-dependencies)
16. [How to reproduce](#16-how-to-reproduce)
17. [Limitations](#17-limitations)
18. [References](#18-references)

---

## 1. Objectives

1. **Comparative study.** Measure the effect of the input regime (original, enhanced, original + enhanced) on stenosis segmentation, with a single
   frozen model and training protocol (the three "golden rules" of [`docs/protocol.md`](docs/protocol.md) §0):
   - only the input changes between studies;
   - the test set is sealed: every choice (threshold, epochs, model, stage-2 filter) is made on the validation set, and each final model is
     evaluated on the test set **once**, through a logged `TestsetGuard`;
   - the data are never re-split, re-enhanced or re-normalised after the preprocessing stage.
2. **Data preprocessing first.** Build a reproducible, checksummed, leak-free dataset (`arcade_vesselgard`) with separate `trainset`,
   `valset` and `testset`, where the split is made **before** any data-dependent statistic or enhanced image exists.
3. **Precision-oriented evaluation.** Report pixel precision / recall / F1 (pooled and per image), lesion-level detection (precision, recall,
   AP, false positives per image), bootstrap confidence intervals and paired statistical tests.
4. **Generalisation.** Test the best model, unchanged, on a second dataset from another centre (CADICA).

The instructor confirmed on 9 Dec 2026 that no classical-descriptor baseline is required: the project goes straight to deep learning, with
the original frames (Study 1) as the reference ([`CHANGELOG.md`](CHANGELOG.md)).

---

## 2. Pipeline overview

```mermaid
flowchart TD
    A["ARCADE (Kaggle mirror nirmalgaud/arcade-dataset)<br/>stenosis + syntax subsets, 3,000 frames"] --> B["00 · Audit + SHA-256 fingerprints"]
    B --> C["00 · Near-duplicate clustering<br/>pHash + SSIM (stand-in for patient IDs)"]
    C --> D["00 · SPLIT FIRST<br/>official test = testset (frozen)<br/>train/val re-split by cluster"]
    D --> E["00 · Enhancement tuned on trainset only, then frozen<br/>Anscombe + NLM → top-hat → CLAHE"]
    E --> F["arcade_vesselgard<br/>images_raw · images_enh · masks · COCO · manifests"]
    F --> G["10 · nnU-Net export (testset excluded)<br/>Datasets 501 / 502 / 503 · identical plans"]
    G --> H1["11a · Study 1 [raw, raw]"]
    G --> H2["11a · Study 2 [enh, enh]"]
    G --> H3["11b · Study 3 [raw, enh]"]
    H1 & H2 & H3 --> I["20 · Threshold calibration<br/>valset only"]
    I --> J["40 · Final test, once per study<br/>TestsetGuard log"]
    J --> K["21 · Stage-2 false-positive filter / ensemble"]
    J --> L["41 · False-positive location analysis"]
    I --> M["50 · Demo app (valset examples)"]
    J --> N["CADICA · zero-shot external test (Study 1)"]
```

Notebooks are run in this order: `00 → 10 → 11a → 11b → 20 → 40 → 21 → 41 → 50`, then the CADICA notebook.
Notebook 21 runs after 40 because it reuses the test probability maps saved by 40 instead of predicting the test set again.

---

## 3. Dataset and data audit

### 3.1 ARCADE

ARCADE (Automatic Region-based Coronary Artery Disease diagnostics using X-ray angiography imagEs; Popov et al., *Scientific Data* 11, 20, 2024)
has two subsets with COCO polygon annotations:

| Subset | Official train | Official val | Official test | Annotations | Used for |
|---|---|---|---|---|---|
| `stenosis` | 1,000 | 200 | 300 | 2,417 stenosis polygons (category 26) | **all model training and evaluation** |
| `syntax` | 1,000 | 200 | 300 | 25 SYNTAX coronary segments | split sharing, enhancement tuning (vessel masks), Frangi threshold in notebook 41 |

All frames are 512 × 512. The copy used is the public Kaggle mirror `nirmalgaud/arcade-dataset`.

### 3.2 Audit findings (notebook 00, every input file fingerprinted with SHA-256)

| Check | Finding | Action |
|---|---|---|
| Channels | 850 official-train PNGs stored as RGB/RGBA (301 stenosis, 549 syntax), all with **identical** channels (max difference 0) | One channel kept, pixel values unchanged; every split ends up single-channel uint8 |
| Polygons | 52 annotations overshoot the frame by at most 1 px (25 of them in test) | `cv2.fillPoly` clips them; test annotations are logged, never edited |
| Empty labels | 3 official-train stenosis frames have no lesion polygon (`738.png`, `888.png`, `218.png`) | Dropped from train/val (test frames are never dropped) |
| Duplicates | 719 pHash candidate pairs, of which 132 are exact pixel duplicates; 462 confirmed pairs link a `stenosis` frame to a `syntax` frame | Clustered (see §4); one shared split for both subsets |
| Category ids | The paper lists 25 SYNTAX regions with ids 1–26 | The JSON is the source of truth; the stenosis category is found by name |
| Class imbalance | Stenosis foreground ≈ 0.82 % of trainset pixels; 1,674 trainset lesions, area p5 / p50 / p95 = 340 / 1,029 / 3,084 px, 1.69 lesions per image | Motivates precision-first calibration, lesion-size error bins and the min-area filter |

---

## 4. Leak-free preprocessing and split

ARCADE publishes **no patient IDs**, so near-duplicate clusters stand in for patient groups.

1. **Near-duplicate clustering over all 3,000 frames of both subsets.** 64-bit perceptual hash (DCT of a 32 × 32 thumbnail), Hamming
   distance ≤ 8 as candidate, confirmed by SSIM ≥ 0.90 at 256 × 256. Every candidate pair is grouped (`group_on="candidate"`), because
   over-grouping only costs split balance while under-grouping leaks. Connected components give `cluster_id`.
2. **Split first, before any statistic or enhanced image exists.**
   - `testset` = the 300 official ARCADE test frames of each subset, frozen and re-verified against the input checksums.
   - Any train/val frame whose cluster touches a test frame is **dropped** (30 frames; never the test frame).
   - The remaining official train + val pool is re-split with `StratifiedGroupKFold` (groups = `cluster_id`, strata = subset × lesion
     count 0/1/2/3+): 1/6 to `valset`, the rest to `trainset`, plus 5 group folds for optional cross-validation.
     **One** assignment for both subsets, so a frame and its duplicate in the other subset always land in the same split.
3. **Rasterise labels per image** (`cv2.fillPoly`, no statistics); COCO boxes are recomputed from the polygons.
4. **Tune the enhancement on trainset frames only, freeze it, then apply it per image to every split** (§5).
5. **Write manifests and tools:** `split_manifest.csv`, SHA-256 checksums of every derived file, nnU-Net split files, YOLO-seg labels,
   the loader `vesselgard_io.py` and the evaluation library `vesselgard_metrics.py`.
6. **Leakage asserts** (the run fails if any fails): every frame in exactly one split; no identical pixel content across splits; no grouped
   pair crosses splits; testset = official test split, unchanged; no frame clustered with a test frame in train/val; enhancement tuned on
   trainset frames only; raw / enh / mask / manifest list the same frames in each split.

**Final split**

| | trainset | valset | testset |
|---|---|---|---|
| stenosis frames | **989** | **193** | **300** (official test) |
| syntax frames | 986 | 199 | 300 (official test) |

> A valset frame can be called `stenosis_train_…`: file names keep the frame's *original* ARCADE split, and train/val were re-split by
> cluster. Official test frames (`stenosis_test_*`) are only in `testset`.

**Output structure** (`arcade_vesselgard/`, 13,383 files, 641 MB, built in 15.8 min on CPU):

```
arcade_vesselgard/
  trainset/ valset/ testset/
    stenosis/  images_raw/ images_enh/ masks/                          labels_yolo/ annotations.json
    syntax/    images_raw/ images_enh/ masks_vessel/ masks_syntax/     labels_yolo/ annotations.json
  manifests/   split_manifest.csv  preprocess_config.json  nnunet_splits_final_<task>.json  nnunet_splits_cv5_<task>.json
               vesselgard_io.py  vesselgard_metrics.py  categories.json  derived_checksums.sha256  ...
  README.md
```

Label consistency is checked on all splits: masks equal the COCO polygons (Dice 1.0) and YOLO polygons match COCO vertices within 0.01 px.

---

## 5. Image enhancement

Recipe, in this order (denoise → background → contrast; CLAHE before denoising would amplify noise into vessel-like texture).
The code is [`src/vesselgard/enhancement.py`](src/vesselgard/enhancement.py), copied verbatim from notebook 00.

| Step | Method | Frozen value |
|---|---|---|
| 1. Denoise | Non-local means (Buades et al. 2005) inside an **Anscombe** variance-stabilising transform, with the Mäkitalo & Foi (2011) closed-form inverse | `vst=True`, `nlm_h_frac=0.02` |
| 2. Background | **Flatten top-hat**: `255 − black top-hat` with a square kernel; removes structures wider than the kernel (ribs, diaphragm, vignetting) | `tophat_mode="flatten"`, `tophat_kernel=31` |
| 3. Contrast | **CLAHE** (Zuiderveld 1994) | `clahe_grid=8`, `clahe_clip=1.5` |

**How it was chosen (trainset only).** 216 parameter sets were searched on 50 random **trainset** `syntax` frames (they have vessel masks).
Selection rule: among sets that pass a **diameter-fidelity test** (median change of the vessel full width at half depth ≤ 1 px vs raw),
keep those within 5 % of the best median vessel contrast-to-noise ratio (CNR), and pick the one with the **least width change**, since
stenosis is judged by width.

| | Value |
|---|---|
| Median vessel CNR, raw → enhanced | 1.318 → **3.403** |
| Vessel width change (median / p90) | 0.87 px / 4.76 px |
| Width-measurement repeatability on raw images (median / p90) | 0.29 px / 1.94 px |

No network was trained and no valset or testset pixel was read during this search. The frozen parameters are stored in
`manifests/preprocess_config.json` (key `enhancement_frozen`) and were applied to every frame of every split (5,934 images written).

---

## 6. The three experimental studies

Every study feeds the network **2 channels**, so the architecture is bit-for-bit the same; only the pixels differ.

| Study | nnU-Net dataset | Channel 0 | Channel 1 | Question |
|---|---|---|---|---|
| **Study 1** (reference) | `Dataset501_VG_stenosis_study1` | `images_raw` | `images_raw` | Baseline on original frames (Raw / Raw) |
| **Study 2** (enhanced) | `Dataset502_VG_stenosis_study2` | `images_enh` | `images_enh` | Does enhancement help? (Enhanced / Enhanced) |
| **Study 3** (fused) | `Dataset503_VG_stenosis_study3` | `images_raw` | `images_enh` | Does combining both help? (Raw / Enhanced) |

Notebook 10 proves that the three datasets receive **identical nnU-Net plans** (2D configuration SHA `a74553a8b26605cf`) and that each export
contains exactly the 1,182 trainset + valset cases, byte-identical to the manifest, with `imagesTs` empty (testset excluded).

---

## 7. Model architecture

nnU-Net v2 with the residual-encoder M planner (Isensee et al., *Nature Methods* 2021; *nnU-Net Revisited*, MICCAI 2024). The planner output
(identical for the three studies) is:

![Architecture](figures/report/fig_architecture.png)

| Item | Value (from `nnUNetResEncUNetMPlans.json`, 2D configuration) |
|---|---|
| Network | `ResidualEncoderUNet`, 8 stages |
| Features per stage | 32, 64, 128, 256, 512, 512, 512, 512 |
| Residual blocks per encoder stage | 1, 3, 4, 6, 6, 6, 6, 6 |
| Decoder | 1 conv block per stage, transposed-conv up-sampling, skip connections, deep supervision |
| Convolutions | 3 × 3, stride-2 down-sampling, instance norm, LeakyReLU |
| Patch / batch size | 512 × 512 / 13 |
| Input / output | 2 channels / 2 classes (background, stenosis) |
| Normalisation | `ZScoreNormalization` per image and per channel (asserted in the notebooks, so no dataset statistic leaks into training) |
| Parameters | 140,017,326 (reported by the CADICA notebook) |

The full frozen specification is in [`configs/nnunet.yaml`](configs/nnunet.yaml).

---

## 8. Training

| Setting | Value (identical for the three studies) |
|---|---|
| Trainer | `nnUNetTrainer_250epochs` (250 epochs × 250 iterations) |
| Loss | Dice + cross-entropy, deep supervision (nnU-Net default) |
| Optimiser | SGD, Nesterov, momentum 0.99, initial LR 0.01, poly decay, weight decay 3e-5 |
| Sampling | foreground oversampling 0.33 |
| Augmentation | nnU-Net default (rotation, scaling, elastic, gamma, brightness/contrast, blur, noise, mirroring) |
| Fold | fold 0 = our split (`manifests/nnunet_splits_final_stenosis.json` copied to `splits_final.json`): train = trainset, validation = valset |
| Validation output | `--npz` (valset probability maps, used for calibration and stage 2) |
| Checkpoint used | `checkpoint_final.pth` (epoch 250) |
| Runtime settings | `nnUNet_compile=f`, `nnUNet_n_proc_DA=2`, 2 × T4 (one run per GPU) |

**Pilot (notebook 10).** Two 5-epoch runs in parallel measured **369 s per epoch** (`nnUNet_n_proc_DA=2`; 4 workers was not faster).
The pilot recommended 100 epochs because of the Kaggle GPU quota (250 epochs × 3 studies ≈ 54 GPU hours). The team kept the protocol
default of **250 epochs for all three studies** and covered the extra time with more Kaggle sessions.

**Sessions.** Kaggle stops a session after 12 h, so training ran over several sessions of the same notebook. A watchdog stops a run only right
after a 50-epoch checkpoint, and the next session resumes it with `--c` (weights, optimiser and LR schedule are in the checkpoint).
Studies 1 and 2 ran in parallel (`11a`, finished 12 Dec 2026); Study 3 ran in `11b` and was resumed from epoch 200 to 250 (finished 14 Dec 2026).

**nnU-Net's own validation Dice** (argmax, threshold 0.5, end of training):

| Study 1 | Study 2 | Study 3 |
|---|---|---|
| 0.6013 | 0.5818 | 0.5763 |

nnU-Net training is not bit-deterministic on GPU (cudnn benchmark). A second run per study was planned but cancelled for lack of GPU quota,
so run-to-run variance is not measured (see [`CHANGELOG.md`](CHANGELOG.md)).

---

## 9. Calibration on the validation set

Notebook 20 reads only the valset probability maps.

1. `REF_RECALL` = recall of Study 1 at its best pooled-F1 point on valset = **0.5977**, written to `ref_recall.json` **before** Studies 2
   and 3 are calibrated.
2. Each study gets the operating point with the **highest pooled pixel precision at recall ≥ `REF_RECALL`**, searched over
   threshold 0.30–0.90 (step 0.02) × minimum component area {0, 10, 25, 50, 100, 150, 200} px.

| Study | Threshold | Min area (px) | Valset pixel P | R | F1 (pooled) | F1 (per image) | FP lesions / image |
|---|---|---|---|---|---|---|---|
| 1 | 0.30 | 200 | 0.699 | 0.598 | 0.644 | 0.603 | 0.38 |
| 2 | 0.30 | 0 | 0.688 | 0.577 | 0.627 | 0.589 | 0.96 |
| 3 | 0.30 | 0 | 0.691 | 0.573 | 0.626 | 0.582 | 0.87 |

On valset, the differences between studies are **not significant** (Wilcoxon + Holm on per-image F1, all p_holm ≥ 0.40; McNemar on lesion
hits, all p ≥ 0.54). Study 1 is the best study by valset per-image F1.

---

## 10. Evaluation protocol and metrics

All metrics come from one library, `vesselgard_metrics.py` (written by notebook 00 into `manifests/`, self-tested, AP cross-checked against
`pycocotools`).

| Level | Metrics | Protocol |
|---|---|---|
| Pixel | Precision (PPV), recall (sensitivity), F1 (= Dice), IoU | **pooled** over all images (as U-Mamba's "pixel F1") **and** per-image mean (ARCADE challenge rule) |
| Lesion | AP50, AP50:95; precision, recall, F1 and false positives per image at the operating point | COCO-style greedy one-to-one matching; candidates = connected components of `prob ≥ 0.30`, area ≥ 10 px; mask IoU ≥ 0.1 and ≥ 0.5 |
| Uncertainty | 95 % bootstrap confidence intervals (10,000 resamples on test) | image-level resampling |
| Comparisons | Wilcoxon signed-rank + Holm correction and paired bootstrap on per-image F1; exact McNemar on lesion hits | same 300 test images for every model |
| Error analysis | lesion confusion (TP / FP / FN), recall by lesion size (< 340, 340–3,084, > 3,084 px = trainset p5 / p95), FP near the border, FP on / off vessel | |

**Test set access.** Notebook 40 is the only notebook that predicts the test set. Before each study's prediction, `TestsetGuard.open()` appends
one line to `testset_access_log.jsonl`; re-running refuses by default. The log of the final run:

```
study1   2026-12-14T10:58:06Z   final · nnUNetTrainer_250epochs · checkpoint_final · thr 0.3 min_area 200
study2   2026-12-14T11:03:08Z   final · nnUNetTrainer_250epochs · checkpoint_final · thr 0.3 min_area 0
study3   2026-12-14T11:07:49Z   final · nnUNetTrainer_250epochs · checkpoint_final · thr 0.3 min_area 0
stage2   2026-12-14T14:14:19Z   final · headline S1+S2+S3/net @ 0.4741; all 16 pre-specified variants applied once
ensemble 2026-12-14T14:14:19Z   final · mean of 3 study maps, thr 0.34 min_area 200
```

---

## 11. Results

### 11.1 Final test set (300 official ARCADE test frames, 386 lesions, evaluated once)

| Model | Pixel P | Pixel R | Pixel F1 (pooled) | Pixel F1 (per image) | Lesion AP50 | FP lesions / image |
|---|---|---|---|---|---|---|
| **Study 1** `[raw, raw]` | **0.702** [0.672, 0.731] | **0.584** [0.557, 0.611] | **0.637** [0.616, 0.658] | **0.621** [0.597, 0.644] | 0.335 | **0.67** [0.57, 0.76] |
| Study 2 `[enh, enh]` | 0.677 [0.646, 0.706] | 0.534 [0.506, 0.562] | 0.597 [0.574, 0.619] | 0.566 [0.541, 0.590] | 0.279 | 1.40 [1.23, 1.58] |
| Study 3 `[raw, enh]` | 0.700 [0.670, 0.730] | 0.568 [0.542, 0.594] | 0.627 [0.605, 0.648] | 0.610 [0.587, 0.634] | 0.334 | 1.17 [1.02, 1.32] |
| Stage 2 (S1+S2+S3, network score ≥ 0.474) | 0.698 [0.667, 0.728] | 0.609 | **0.650** [0.628, 0.671] | **0.626** [0.602, 0.650] | 0.354* | **0.48** [0.40, 0.56] |
| Ensemble (mean of 3 maps, thr 0.34, min area 200) | 0.707 [0.677, 0.736] | 0.589 | 0.643 [0.622, 0.664] | 0.622 [0.599, 0.644] | 0.354* | 0.65 [0.56, 0.75] |

95 % bootstrap CIs in brackets. \*AP at IoU 0.5 computed on the stage-2 candidates (notebook 21).

![Test pixel metrics](figures/report/fig_test_pixel_metrics.png)

**Statistical comparison on the test set** (per-image F1, Wilcoxon signed-rank + Holm):

| Comparison | Mean difference (95 % CI) | p (Holm) | Conclusion |
|---|---|---|---|
| Study 2 − Study 1 | −0.055 [−0.073, −0.038] | < 0.001 | Study 2 significantly **worse** |
| Study 3 − Study 1 | −0.010 [−0.023, 0.002] | 0.061 | not significant |
| Study 3 − Study 2 | +0.045 [0.028, 0.061] | < 0.001 | Study 3 significantly better than Study 2 |
| Stage 2 − Study 1 | +0.006 [−0.004, 0.015] | p = 0.25 (0.50 after Holm) | not significant |
| Ensemble − Study 1 | +0.001 [−0.008, 0.010] | 0.71 | not significant |

Lesion hits (exact McNemar) do not differ significantly between any pair.

**Lesion confusion at IoU 0.1** (one-to-one matching): Study 1 TP 332 / FP 200 / FN 54; Study 2 324 / 420 / 62; Study 3 333 / 351 / 53.
**Recall by lesion size** (IoU 0.1): lesions of 340–3,084 px are found at 0.85 / 0.82 / 0.85 (S1 / S2 / S3), lesions > 3,084 px at
0.94 / 0.95 / 0.94; the test set has only 2 lesions < 340 px.

### 11.2 Stage-2 false-positive filter (notebook 21)

Candidates (`prob ≥ 0.30`, area ≥ 10 px) of each model combination (S1, S2, S3, S1+S2+S3) are scored by four methods: the network's own
probability (*net*), a random forest (500 trees, balanced, OOB error reported), XGBoost (300 trees, depth 4) and logistic stacking.
Features: mean / max probability of each study, area, box elongation, distance to the border, blob-vs-ring CNR in raw and enhanced, mean Frangi
vesselness, centroid. Cross-validation is `GroupKFold(5)` by `cluster_id` on **valset** candidates; the threshold is the highest out-of-fold
lesion precision with recall ≥ Study 1's valset lesion recall (0.691).

The headline variant, fixed on valset before the test cell ran, is **S1+S2+S3 / net** (the mean of the three study maps, thresholded at
0.474; valset out-of-fold lesion P 0.786 at R 0.691). **No RF / XGBoost / stacking classifier is in the headline row**: on valset none
beat the network score. All 16 variants were applied once to the test set and are reported in the notebook.

![Stage 2](figures/report/fig_stage2.png)

### 11.3 Where are the false alarms? (notebook 41)

Each false-positive lesion of the final test run (IoU < 0.1 with every ground-truth lesion) is classified as near the border (box within 20 px
of the edge), on a vessel (≥ 50 % of its pixels on a Frangi vessel tree, threshold chosen on trainset SYNTAX masks) or off a vessel.

| Study | False positives | On vessel | Off vessel | Near border |
|---|---|---|---|---|
| 1 | 171 | 77.8 % | 20.5 % | 1.8 % |
| 2 | 396 | 73.5 % | 25.8 % | 0.8 % |
| 3 | 322 | 76.7 % | 22.4 % | 0.9 % |

Most false alarms lie **on vessels**, not on background. The Frangi vessel proxy is weak (valset Dice 0.15 against the partial SYNTAX vessel
masks), so the on/off split is approximate. The 171 here vs 200 in the lesion confusion table differ only by the matching rule (duplicate
detections on an already matched lesion count as FP in one-to-one matching).

![FP location](figures/report/fp_location.png)

### 11.4 Comparison with published results on the same 300 test frames

| Method | Training data | Pixel P | Pixel F1 | Per-image F1 |
|---|---|---|---|---|
| U-Mamba BOT (arXiv 2412.02568) | official ARCADE train | 0.6992 | 0.6879 | — |
| U-Mamba ENC (arXiv 2412.02568) | official ARCADE train | 0.7113 | 0.6857 | — |
| ARCADE challenge, 2nd place | challenge data | — | — | 0.5353 |
| StenUNet, 3rd place (arXiv 2310.14961) | challenge data | — | — | 0.5348 |
| **VesselGard Study 1** | our cluster-based trainset (989 frames) | **0.702** | **0.637** | **0.621** |

U-Mamba does not state whether its F1 is pooled or per image. **VesselGard does not beat U-Mamba's pixel F1**; its per-image F1 is above
the ARCADE challenge 2nd place. Training sets differ, so the comparison is indicative only.

### 11.5 Main findings

- **Enhancement did not help.** Study 2 (enhanced only) is significantly worse than the original frames and doubles the false alarms
  (1.40 vs 0.67 per image), even though the enhancement raised the median vessel CNR on trainset frames from 1.32 to 3.40.
- **Fusion recovers accuracy but not precision.** Study 3 is not significantly different from Study 1 in F1, but has 1.75× its false alarms.
- **Ensembling cuts false alarms.** The stage-2 mean-map filter lowers false positives from 0.67 to 0.48 per image at similar F1; its F1 gain
  is not significant.

### 11.6 Representation study (notebook 30, not included in this repository)

Run on Study 1 inputs only (best on valset), with a `segmentation_models_pytorch` U-Net (ResNet-34 encoder). Valset Dice: random encoder 0.50,
ImageNet 0.58, SimCLR pre-trained on trainset images 0.55; linear-probe AUC 0.91 / 0.94 / 0.96 ([`CHANGELOG.md`](CHANGELOG.md)).

---

## 12. External zero-shot evaluation on CADICA

Notebook: [`notebooks/CADICA_Zero_Shot_Generalization_Evaluation.ipynb`](notebooks/CADICA_Zero_Shot_Generalization_Evaluation.ipynb).

**Question:** can the Study 1 model, trained on ARCADE, find stenoses on another dataset **without any training, fine-tuning or weight update**?

### 12.1 Protocol (pre-registered before any CADICA result)

| Item | Choice |
|---|---|
| Model | Study 1, `Dataset501`, `nnUNetTrainer_250epochs`, `checkpoint_final.pth` (epoch 250, plans SHA `a74553a8b26605cf`), loaded with `strict=True`, all 140,017,326 parameters frozen, `eval()` + `torch.inference_mode()` |
| Integrity | SHA-256 of all weights checked before and after inference (`b97acb2d60d93919…`, unchanged); no optimiser built, no gradient computed |
| Fidelity check | 5 ARCADE valset frames re-predicted and compared with the maps nnU-Net saved during training: mask Dice ≥ 0.9997 → **PASS** |
| Data | CADICA (Jiménez-Partinen et al. 2024; Kaggle `ariadnapartinen/cadica-a-new-dataset-for-coronary-artery-disease`): keyframes of all `selectedVideos` (lesion and non-lesion), decoded with the same `read_grey` as notebook 00, 512 × 512, no resizing |
| Input | `[raw, raw]`, nnU-Net per-image z-score, sliding window 512, step 0.5, Gaussian weighting, mirroring TTA (as `nnUNetv2_predict`) |
| Operating point | frozen ARCADE valset point of Study 1: threshold **0.30**, min area **200 px**; no CADICA-based tuning |
| Ground truth | CADICA gives graded **boxes**, not masks. Primary GT = boxes ≥ 50 % (`p50_70`…`p100`, ARCADE's stenosis definition); boxes < 50 % = ignore regions (a prediction with IoA ≥ 0.5 in one and touching no ≥ 50 % box is neither TP nor FP) |
| Metrics | Lesion level: precision, recall, F1, FP per frame, AP50 at **box IoU ≥ 0.1** (primary) and ≥ 0.5. Frame level: sensitivity, specificity, PPV, NPV, balanced accuracy, ROC-AUC (score = max probability). No Dice / IoU / Hausdorff (no masks) |
| Uncertainty | 95 % CI by **patient-level** bootstrap (2,000 resamples, seed 42) |

### 12.2 Data used

42 patients, 382 videos (269 lesion, 113 non-lesion), **6,126 keyframes** (all uint8, single channel, 512 × 512; 0 excluded, 0 box-file issues):
2,171 frames with a ≥ 50 % stenosis, 2,130 negatives (non-lesion videos), 1,825 with only < 50 % boxes. Inference took 76 min on one T4
(0.75 s per frame).

### 12.3 Results

| Dataset (same box metrics, same operating point) | Frames | GT lesions | P@0.1 | R@0.1 | F1@0.1 | FP / frame | AP50 |
|---|---|---|---|---|---|---|---|
| ARCADE valset (threshold chosen here, optimistic) | 193 | 330 | 0.748 | 0.685 | 0.715 | 0.39 | 0.276 |
| ARCADE testset (notebook 40 maps, re-scored) | 300 | 386 | 0.609 | 0.839 | 0.706 | 0.69 | 0.232 |
| **CADICA, ≥ 50 % (primary)** | 6,126 | 3,089 | **0.329** [0.246, 0.412] | **0.649** [0.565, 0.748] | **0.437** [0.354, 0.517] | **0.67** [0.55, 0.78] | 0.115 |
| CADICA, all grades (secondary) | 6,126 | 6,161 | 0.495 | 0.556 | 0.524 | 0.57 | 0.100 |

**Frame level (primary):** sensitivity **0.940** [0.885, 0.981], specificity **0.473** [0.369, 0.580], balanced accuracy 0.706,
ROC-AUC **0.874** [0.813, 0.922] (confusion matrix: TN 1,007, FP 1,123, FN 131, TP 2,040).

**Recall by CADICA grade** (box IoU 0.1): p0_20 0.473, p20_50 0.468, p50_70 0.670, p70_90 0.660, p90_98 0.649, p99 0.413, p100 0.446.

**Domain shift** (CADICA vs ARCADE trainset + valset image statistics): the largest differences are sharpness (Laplacian variance median
25.7 vs 137, standardised mean difference −1.33), contrast (intensity std 30.5 vs 38.6, SMD −0.87) and dark level (1st percentile 51 vs 25,
SMD +0.61). Lesion recall is lowest in the noisiest quartile and in the highest-Laplacian-variance quartile of CADICA frames (0.47 in both, vs 0.76 and 0.75 in the lowest quartiles).

**Reading.** Without any adaptation, the model still detects most significant stenoses (recall 0.65, frame sensitivity 0.94), but precision
falls from 0.61 on ARCADE test to 0.33 on CADICA (F1@0.1 −0.27). The threshold sweep in the notebook is descriptive only and is not used to
select anything.

---

## 13. Demo application

A Gradio web app ([`src/vesselgard/demo/`](src/vesselgard/demo/)): drop an angiography frame, or click a validation example, and see what
Study 1, 2, 3 and the ensemble mark as stenosis at their valset operating points, next to the expert annotation.

![Demo](figures/demo/clinical_viewer_preview.png)

| File | Role |
|---|---|
| `app.py` | Web page (dark clinical-viewer layout), command-line options |
| `engine.py` | Loads the three nnU-Net models, applies the frozen enhancement to **new** frames, predicts with nnU-Net's own predictor (mirroring TTA), applies the valset calibration |
| `../enhancement.py` | Frozen enhancement recipe, verbatim from notebook 00 |

Notebook 50 checks the demo on Kaggle: the enhancement reproduces the stored `images_enh` exactly (5/5 valset frames identical) and the
demo's probabilities match nnU-Net's saved validation maps (mask agreement Dice ≥ 0.9997). Testset frames stay locked in the app until their
final evaluation is in the access log.

**The trained weights (~1.1 GB per study) are not in this repository.** Notebook 50 builds an offline bundle with the weights, the thresholds
and a few validation frames. Unzip it, then:

```bash
# Windows: double-click START_DEMO_WINDOWS.bat
# macOS / Linux, inside the bundle folder:
bash start_demo_mac_linux.sh          # first start installs a virtual environment (10-20 min), then opens http://127.0.0.1:7860
```

Main options of `app.py` (`python app.py --help`):

| Option | Default | Meaning |
|---|---|---|
| `--models` | `./models` | folder containing the `Dataset501/502/503` model folders (an `nnUNet_results` folder) |
| `--calibration` | `./config/calibration_stage1.json` | notebook 20 output |
| `--ensemble-calibration` | `./config/stage2_ensemble_calibration.json` | notebook 21 output (optional) |
| `--data` | `./data` | `arcade_vesselgard` folder or the bundle's data folder |
| `--device` | `auto` | `auto`, `cpu`, `cuda` or `mps` |
| `--no-mirroring` | off | faster on CPU, but not how the thresholds were chosen |
| `--host` / `--port` | `127.0.0.1` / `7860` | server address |
| `--share` | off | public `*.gradio.live` link |
| `--selfcheck` | off | run the self-check and exit |

---

## 14. Repository structure

```
vesselgard-arcade/
├── README.md                 this file
├── CHANGELOG.md              every protocol decision and deviation, with date and reason
├── requirements.txt          Python packages
├── configs/
│   └── nnunet.yaml           frozen model and training settings (identical for the three studies)
├── docs/
│   └── protocol.md           team protocol fixed before training (cited as "protocol §x" in the notebooks)
├── notebooks/                Kaggle notebooks with their printed outputs, in running order
│   ├── 00_data_preprocessing.ipynb
│   ├── 10_pilot.ipynb
│   ├── 11a_train_studies_1_2.ipynb
│   ├── 11b_train_study_3.ipynb
│   ├── 20_calibration.ipynb
│   ├── 40_test_evaluation.ipynb
│   ├── 21_false_positive_filter.ipynb
│   ├── 41_false_positive_location.ipynb
│   ├── 50_demo.ipynb
│   ├── CADICA_Zero_Shot_Generalization_Evaluation.ipynb
│   └── README.md             inputs and output files of each notebook
├── src/vesselgard/
│   ├── enhancement.py        frozen enhancement recipe (verbatim from notebook 00)
│   └── demo/                 Gradio demo: app.py, engine.py, requirements.txt, launch scripts
├── results/                  small result files (CSV / JSON / JSONL / PNG) from each notebook's Kaggle output, one folder per notebook
└── figures/
    ├── report/               figures used in the report
    └── demo/                 screenshots of the demo
```

**Not in the repository** (too large, or not ours to redistribute): ARCADE and CADICA images, `arcade_vesselgard`, nnU-Net raw /
preprocessed folders, trained weights (`*.pth`), probability maps (`*.npz`), the offline demo bundle (see [`.gitignore`](.gitignore)).

---

## 15. Installation and dependencies

The notebooks were run on Kaggle, which installs `nnunetv2` with pip (Internet on). Versions printed in the notebook outputs:

| Package | Version |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| nnunetv2 | **2.8.1** (pinned in every model notebook) |
| NumPy / pandas | 2.1.3 / 2.3.3 |
| OpenCV | 4.14.0 |
| scikit-image / scikit-learn / SciPy | 0.25.2 / 1.6.1 / 1.16.3 |
| XGBoost | 3.4.1 (notebook 21) |
| Gradio | 6.33.0 (demo) |

Local installation (for reading the code, running the demo or re-running notebooks on your own GPU):

```bash
git clone <this-repository-url>
cd vesselgard-arcade
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # nnunetv2==2.8.1 brings PyTorch; gradio==6.33.0 is only for the demo
```

nnU-Net needs three environment variables:

```bash
export nnUNet_raw=/path/to/nnUNet_raw
export nnUNet_preprocessed=/path/to/nnUNet_preprocessed
export nnUNet_results=/path/to/nnUNet_results
```

---

## 16. How to reproduce

### 16.1 On Kaggle (the way the results were produced)

1. Import each notebook of `notebooks/` (**File → Import Notebook**) in the order below.
2. Settings: **GPU T4 × 2** (notebooks 10, 11a, 11b, 40, 50; the CADICA notebook uses one T4), **Internet on**.
3. Attach the inputs listed for each notebook (**Add Input**), then **Save Version → Save & Run All**.
   Each notebook finds its inputs under `/kaggle/input` and stops with a clear error if a file is missing or a rule would be broken
   (for example, a second test-set evaluation).

| Step | Notebook | Inputs to attach | Hardware |
|---|---|---|---|
| 1 | `00_data_preprocessing` | ARCADE `nirmalgaud/arcade-dataset` | CPU |
| 2 | `10_pilot` | ARCADE (it rebuilds `arcade_vesselgard` by running notebook 00's code cells unchanged) | 2 × T4 |
| 3 | `11a_train_studies_1_2` | output of 10 (+ previous version of 11a when resuming) | 2 × T4, several sessions |
| 4 | `11b_train_study_3` | outputs of 10, 11a | T4, several sessions |
| 5 | `20_calibration` | outputs of 10, 11a, 11b | CPU |
| 6 | `40_test_evaluation` | outputs of 10, 11a, 11b, 20 | GPU, **run once** |
| 7 | `21_false_positive_filter` | outputs of 10, 11a, 11b, 20, 40 | CPU |
| 8 | `41_false_positive_location` | outputs of 10, 20, 40 | CPU |
| 9 | `50_demo` | outputs of 10, 11a, 11b, 20, 21 | GPU |
| 10 | `CADICA_Zero_Shot_Generalization_Evaluation` | CADICA `ariadnapartinen/cadica-a-new-dataset-for-coronary-artery-disease`, output holding `nnUNet_results` (11b), output of 20, output of 10, optional output of 40 | 1 × T4, ~80 min |

The output files of each notebook are listed in [`notebooks/README.md`](notebooks/README.md).

### 16.2 The nnU-Net commands run by the notebooks

```bash
# notebook 10 / 11: plan + preprocess (testset is never exported for training)
nnUNetv2_plan_and_preprocess -d 501 502 503 -pl nnUNetPlannerResEncM -c 2d --verify_dataset_integrity -np 4
# then manifests/nnunet_splits_final_stenosis.json is copied to each dataset's splits_final.json

# notebook 10: pilot (5 epochs, one study per GPU)
CUDA_VISIBLE_DEVICES=0 nnUNetv2_train 501 2d 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainer_5epochs --npz
CUDA_VISIBLE_DEVICES=1 nnUNetv2_train 502 2d 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainer_5epochs --npz

# notebook 11a / 11b: training (add --c to resume from the last checkpoint in a new session)
CUDA_VISIBLE_DEVICES=0 nnUNetv2_train 501 2d 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainer_250epochs --npz
CUDA_VISIBLE_DEVICES=1 nnUNetv2_train 502 2d 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainer_250epochs --npz
CUDA_VISIBLE_DEVICES=0 nnUNetv2_train 503 2d 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainer_250epochs --npz

# notebook 40: the single test prediction per study (inside TestsetGuard)
nnUNetv2_predict -i testset_inputs/study1 -o testset_pred/study1 -d 501 -c 2d -p nnUNetResEncUNetMPlans \
  -tr nnUNetTrainer_250epochs -f 0 -chk checkpoint_final.pth --save_probabilities
# same for study2 (-d 502) and study3 (-d 503)
```

### 16.3 Using the preprocessed data in your own code

```python
import glob, sys
from pathlib import Path
ROOT = Path(glob.glob("/kaggle/input/**/arcade_vesselgard/manifests/split_manifest.csv", recursive=True)[0]).parents[1]
sys.path.insert(0, str(ROOT / "manifests"))
from vesselgard_io import VG
import vesselgard_metrics as vm

vg = VG(ROOT)
df = vg.manifest("stenosis", "trainset")      # one row per frame
x, y = vg.load(df.iloc[0], study=3)           # x: (2, 512, 512) uint8 [raw, enh], y: (512, 512) {0, 1}
```

---

## 17. Limitations

- **One training run per study.** nnU-Net is not bit-deterministic on GPU and the planned second runs were cancelled (GPU quota), so
  run-to-run variance is unknown.
- **No patient IDs in ARCADE.** Near-duplicate clustering catches repeated or similar frames of one view, not different angles of the same
  patient.
- **Partial labels.** ARCADE vessel masks label only part of the visible vessels; this limits the Frangi vessel proxy of notebook 41
  (Dice 0.15).
- **Small lesions.** The test set has only 2 lesions below 340 px, so small-lesion recall is not measurable on test.
- **Literature comparison.** U-Mamba was trained on the official ARCADE train split and does not state its F1 averaging; our models were
  trained on a cluster-based subset (989 frames).
- **CADICA.** Box labels only (no Dice / IoU / Hausdorff); box IoU depends on how tightly each team draws boxes; grade definitions differ
  from ARCADE; keyframes of one video are near-duplicates, so per-frame counts overstate the effective sample size.
- **Not done:** external tests on Danilov et al. and XCAD (planned in the protocol), and a vessel-segmentation model on the SYNTAX subset.

---

## 18. References

- Popov M. et al. *Dataset for automatic region-based coronary artery disease diagnostics using X-ray angiography images.* Scientific Data 11, 20 (2024). (ARCADE)
- Jiménez-Partinen A. et al. *CADICA: a new dataset for coronary artery disease detection by using invasive coronary angiography.* arXiv:2402.00570 (2024); data: Mendeley Data `p9bpx9ctcv`.
- Isensee F. et al. *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.* Nature Methods 18 (2021).
- Isensee F. et al. *nnU-Net Revisited: a call for rigorous validation in 3D medical image segmentation.* MICCAI 2024.
- U-Mamba results on ARCADE: arXiv:2412.02568. StenUNet: arXiv:2310.14961.
- Buades A., Coll B., Morel J.-M. *A non-local algorithm for image denoising.* CVPR 2005.
- Mäkitalo M., Foi A. *Optimal inversion of the Anscombe transformation in low-count Poisson image denoising.* IEEE TIP 20(1), 2011.
- Zuiderveld K. *Contrast limited adaptive histogram equalization.* Graphics Gems IV, 1994.
- Frangi A. et al. *Multiscale vessel enhancement filtering.* MICCAI 1998.
- Shit S. et al. *clDice: a novel topology-preserving loss function for tubular structure segmentation.* CVPR 2021.
- Maier-Hein L. et al. *Metrics Reloaded: recommendations for image analysis validation.* Nature Methods 2024.
- Immerkær J. *Fast noise variance estimation.* Computer Vision and Image Understanding 64(2), 1996.

---

## Team

<!-- Add the team members' names before publishing. -->

| Part | Notebooks |
|---|---|
| Data audit, leak-free split, enhancement, metrics library | 00 |
| Models, calibration, evaluation, stage 2, external test, demo | 10–50, CADICA |

The ARCADE and CADICA datasets belong to their authors; cite the papers above and follow each dataset's licence terms when reusing them.
