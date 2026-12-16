# Notebooks

Running order: `00 → 10 → 11a → 11b → 20 → 40 → 21 → 41 → 50`. Each was run on Kaggle; the printed outputs are kept.

| Notebook | Input | Main output files (copied to `../results/<notebook>/`) |
|---|---|---|
| `00_data_preprocessing` | ARCADE (`nirmalgaud/arcade-dataset`) | `arcade_vesselgard/` (data, not in the repo), `split_manifest.csv`, checks |
| `10_pilot` | ARCADE (rebuilds the data with 00's code) | `pilot_timing.json`, `plans_2d_sha.txt`, `PILOT_SUMMARY.md` |
| `11a_train_studies_1_2` | output of 10 | `studies_status_501_502.csv`, training logs |
| `11b_train_study_3` | outputs of 10, 11a | `studies_status.csv`, `progress.json`, training log |
| `20_calibration` | outputs of 10, 11a, 11b | `calibration_stage1.json`, `ref_recall.json`, `best_study_valset.json`, `stage1_valset_report.csv`, `stage1_valset_stats.csv` |
| `40_test_evaluation` | outputs of 10, 11a, 11b, 20 | `final_testset_table.csv`, `final_testset_metrics.json`, `final_testset_wilcoxon.csv`, `final_testset_mcnemar.csv`, `final_testset_lesion_confusion.csv`, `testset_access_log.jsonl` |
| `21_false_positive_filter` | outputs of 10, 11a, 11b, 20, 40 | `stage2_choice.json`, `stage2_testset.csv`, `stage2_final_rows.csv`, `stage2_testset_wilcoxon.csv`, `stage2_rf_importance.png`, `testset_access_log.jsonl` |
| `41_false_positive_location` | outputs of 10, 20, 40 | `fp_location_summary.csv`, `fp_location_robustness.csv`, `fp_location.png`, `fp_location_examples.png`, `testset_analysis_log.jsonl` |
| `50_demo` | outputs of 10, 11a, 11b, 20, 21 | `demo_selfcheck.csv`, `demo_examples.csv`, `demo_backup_gallery.png` |

Two cells hold long code as text strings on Kaggle (10: the preprocessing code; 50: the demo files). In this copy they are replaced by a comment
pointing to the readable source (`00_data_preprocessing.ipynb` and `src/vesselgard/`). Progress bars and the 900-frame prediction log of 40 were removed.
