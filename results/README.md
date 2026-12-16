# Results

One folder per notebook, with the small files (CSV, JSON, JSONL, PNG) that the notebook wrote in its Kaggle output.
The list per notebook is in [`../notebooks/README.md`](../notebooks/README.md).

Most important files:
- `40_test_evaluation/final_testset_table.csv`: the final test table, with 95% confidence intervals.
- `40_test_evaluation/testset_access_log.jsonl`: proof that the test set was opened once per study.
- `20_calibration/calibration_stage1.json`: the thresholds chosen on the validation set, before the test.

Never stored here: images, masks, network weights (`.pth`), probability maps (`.npz`), the demo zip.
