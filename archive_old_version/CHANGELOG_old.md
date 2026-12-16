# CHANGELOG

All experiments of the VesselGard project. Newest entries last. Frozen protocol: see README.

## [Model A: nnU-Net v2 ResEnc-M 2d] 2026-12

### Training (valset only)
- Dataset ids 501 / 502 / 503 = Study 1 (raw+raw), Study 2 (enh+enh), Study 3 (raw+enh).
- Plans `nnUNetResEncUNetMPlans`, configuration 2d, fold 0 (team split), trainer `nnUNetTrainer_VG100ep`.
- **EPOCHS = 100 for the 3 studies.** Reason: Kaggle weekly GPU quota (30 h); measured ~320 s/epoch, 250 epochs would need ~47 GPU-h (does not fit), 150 epochs ~28 h, 100 epochs ~18.8 h.
- Checkpoint every 10 epochs, torch.compile off (speed/stability only, model unchanged).

### Valset calibration (thresholds chosen on valset only)
- `REF_RECALL` = 0.5821 (Study 1, F1-optimal point).
- Calibrated pooled results on valset (P / R / F1): Study 1 0.7012 / 0.5821 / 0.6361; Study 2 0.6843 / 0.5284 / 0.5963; Study 3 0.6807 / 0.5481 / 0.6072.
- Study 1 significantly better than Study 2 and 3 on per-image F1 (Wilcoxon-Holm p = 6.6e-5 and 0.0054). The enhancement does not help.
- The three studies chose the grid floor 0.30 for the threshold. Extending the grid below 0.30 was not done (would be exploratory, valset only).

### Stage 2 false-positive filter (valset only, model A)
- Candidates = connected components of the mean of the 3 study probability maps; 14 features; GroupKFold(5) by cluster; RF, XGBoost, stacking.
- Modest, non-significant gain at lesion level (precision 0.662 -> ~0.76 at IoU 0.1); pixel precision unchanged.

### Final test (testset, run once per study, 2026-12-14)
- Study 1 / 2 / 3, pooled P / R / F1: 0.6955 / 0.5740 / 0.6289; 0.6914 / 0.5043 / 0.5832; 0.6691 / 0.5510 / 0.6043.
- Per-image F1: 0.6064 / 0.5446 / 0.5799. Study 1 best (Wilcoxon-Holm vs Study 2 p = 3e-8, vs Study 3 p = 7e-5).
- Single access per study, logged in `results/nnunet/test/testset_access_log.jsonl`.
- Note: lesion-level precision is lower on test than on valset (Study 1: 0.517 vs 0.662).
- Not comparable to the published U-Mamba figures (different operating point: recall 0.574 vs >= 0.66).
