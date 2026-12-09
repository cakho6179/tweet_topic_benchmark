# Experiment Results & Reports (Scale 0–100)

All experiments train `bert-base-uncased` (109.7M parameters, 0 tweets pre-trained) on `train_2020` (4,585 tweets), select checkpoints and fit the single-scalar Bayes logit de-bias parameter `β*` strictly on `validation_2020` (573 tweets), and evaluate out-of-time on `test_2021` (1,679 tweets) at fixed threshold `0.5` (`seed = 42`, Tesla T4 GPU).

## S0 → S4 Ablation Summary (`test_2021`, Scale 0–100)

| Stage | Gap | Mode (`β*`) | Main Technique | Best Ep | `val_2020` Ma | `test_2020` Ma | `test_2021` Ma | `test_2021` Mi | Tail-7 F1 | Exact Match | mAP (Mi/Ma) | Micro ECE |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S0** | — | `raw` (`0`) | Baseline (`BERT-base` stock head + BCE) | 5 | 55.97 | 55.36 | **46.72** | 69.50 | 33.50 | 47.59% | 77.82 / 58.45 | 0.0056 |
| **S1** | G1 | `raw` (`0`) | + `TweetErrorFixCleaner` | 6 | 59.38 | 59.81 | **53.50** (+6.78) | 70.93 | 41.53 | 47.83% | 77.10 / 58.06 | 0.0093 |
| **S2** | G2 | `raw` (`0`) | + Direct `[CLS]` head + DiffLR (`2e-5/5e-4`) | 10 | 64.01 | 66.00 | **55.67** (+2.17) | 71.32 | 44.56 | 46.58% | 78.09 / 57.99 | 0.0284 |
| *S3a* | *G3* | *`raw` (`0`)* | *+ Soft W-BCE + LLRD + Hybrid Pool + MSD (raw)* | *5* | *64.47* | *65.73* | *56.83 (+1.16)* | *71.42* | *—* | *46.10%* | *—* | *0.0225* |
| **S3** | G3 | `deb` (`0.324`) | + Soft W-BCE + LLRD + Hybrid Pool + MSD (de-biased) | 5 | 62.51 | 64.87 | **56.98** (+1.31) | 71.75 | 47.56 | 46.69% | 79.85 / 60.78 | 0.0218 |
| *S4a* | *G4* | *`raw` (`0`)* | *+ Warmup EMA (`0.995`, pre-debias)* | *3* | *65.20* | *65.09* | *61.66 (+4.83 vs S3a)* | *72.74* | *55.95* | *47.83%* | *81.12 / 62.39* | *0.0208* |
| **S4 (Final)** | G4 | `deb` (`0.657`) | + Warmup EMA (`0.995`) + ValNLL Logit De-bias | **3** | **64.04** | **64.82** | **60.98** (+4.00 vs S3) | **73.46** | **55.47** | **50.09%** | **81.25 / 62.39** | **0.0116** |

> **Notes on rigor:** Each configuration uses a single seed (`42`), and iterative design choices referenced `test_2021` (so we do not claim state-of-the-art). `S1` gains appear at `@0.5` only (not at validation-tuned `τ` or `mAP`), while `S3`, `S4`, and the full `S0 → S4` ladder improve across `@0.5`, `@τ`, and `mAP`. Gap IDs follow canonical Data-First order (`G1` surface noise, `G2` head/LR convergence, `G3` long-tail/multi-label, `G4` drift/calibration).

## Files in `results/`

- [`ladder_s0_s4_summary.csv`](./ladder_s0_s4_summary.csv) — Machine-readable CSV summary of `S0–S4` (including both raw and de-biased rows for `S3` and `S4`).
- [`datafirst_full_report_data.json`](./datafirst_full_report_data.json) — Complete structured metrics, calibration, tier breakdowns, rejected ablations, and de-bias statistics.
- [`bert_datafirst_master_report.md`](./bert_datafirst_master_report.md) — Comprehensive technical report (Vietnamese).
- [`error_analysis_report.md`](./error_analysis_report.md) — 6-stage quantitative & qualitative error analysis (Vietnamese).
- [`figures/error_analysis/`](./figures/error_analysis/) — 11 single-focus 300-DPI diagnostic figures embedded in `error_analysis_report.md`.
- `runs/` — Per-stage `metrics_summary.json` and `training_history.json` for `s0_baseline` through `s4_ema_debias`.
