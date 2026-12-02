# Experiment Results & Reports (Scale 0–100)

All experiments train `bert-base-uncased` (110M parameters, 0 tweets pre-trained) on `train_2020` (4,585 tweets), select checkpoints on `validation_2020` (573 tweets), and evaluate out-of-time on `test_2021` (1,679 tweets) at fixed threshold `0.5` (single seed = 42).

## S0 → S4 Ablation Summary (`test_2021`, Scale 0–100)

| Stage | Gap | Main Technique | Best Ep | `test_2020` Ma-F1 | `test_2021` Ma-F1 | `test_2021` Mi-F1 | Exact Match | Macro P / R | ECE |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S0** | — | Baseline (`BERT-base` stock head + BCE) | 5 | 55.36 | **46.72** | 69.50 | 47.59% | 74.9 / 39.5 | 0.0056 |
| **S1** | G1 | + TweetErrorFixCleaner (7-step cleaner) | 6 | 59.81 | **53.50** (+6.8) | 70.93 | 47.83% | 71.9 / 46.1 | — |
| **S2** | G2 | + Direct `[CLS]` head + DiffLR (`2e-5 / 5e-4`) | 10 | 66.00 | **55.67** (+2.2) | 71.32 | 46.58% | 62.7 / 51.6 | — |
| **S3** | G3 | + Soft W-BCE (`p=0.35, cap=4.0`) + LLRD + Hybrid Pool + MSD | 5 | 65.73 | **56.83** (+1.2) | 71.42 | 46.10% | 60.6 / 56.1 | 0.0225 |
| **S4a** | G4 | + Warmup EMA (`0.995`, pre-debias) | 3 | 65.10 | **61.66** (+4.8) | 72.74 | 47.83% | — | 0.0208 |
| **S4 (Final)** | G4 | + ValNLL Logit De-bias (`β* = 0.657`) | 3 | 64.82 | **60.98** (+4.1 vs S3) | **73.46** | **50.09%** | 70.5 / 55.5 | **0.0116** |

> **Notes on rigor:** Each configuration uses 1 seed (42) and iterative design choices referenced `test_2021`; S1 gains appear at `@0.5` only (not at validation-tuned τ or mAP), while S3, S4, and the full S0→S4 ladder improve across all three metrics (`@0.5`, `@τ`, and `mAP`).

## Files in `results/`

- [`ladder_s0_s4_summary.csv`](./ladder_s0_s4_summary.csv) — Machine-readable CSV summary of S0–S4.
- [`datafirst_full_report_data.json`](./datafirst_full_report_data.json) — Complete structured metrics, calibration, threshold strategies, and de-bias statistics.
- [`bert_datafirst_master_report.md`](./bert_datafirst_master_report.md) — Comprehensive technical research report.
- [`error_analysis_report.md`](./error_analysis_report.md) — Quantitative & qualitative error analysis on `test_2021`.
- [`runs/`](./runs/) — Per-stage `metrics_summary.json` and `training_history.json` for `s0_baseline` through `s4_ema_debias`.
