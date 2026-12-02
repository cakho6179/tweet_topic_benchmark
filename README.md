# Multi-Label Topic Classification on Twitter with BERT (`S0 → S4`)

A systematic, data-first deep learning study on **CardiffNLP `tweet_topic_multi`** (19 topics, 7,410 English tweets, temporal split `2019–2020 → 2020–2021`). Keeping a compact **`bert-base-uncased` (110M parameters, 0 tweets pre-trained)** backbone fixed, we diagnose **4 data-driven gaps (`G1–G4`)** and address each through a clean four-step progression (**`S1 → S2 → S3 → S4`**).

---

## Key Results (`test_2021` Out-of-Time · Scale `0–100`, `@0.5`)

### 1. S0 → S4 Ablation Ladder

| Stage | Gap | Main Technique | Best Epoch | `test_2021` Macro-F1 | `test_2021` Micro-F1 | Rare-Class F1 (Tail) | Exact Match |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **S0** | — | Baseline (`bert-base-uncased` stock head + BCE) | 5 | 46.7 | 69.5 | 32.1 | 47.6% |
| **S1** | **G1** | + `TweetErrorFixCleaner` (7-rule cleaner before WordPiece) | 6 | 53.5 (**+6.8**) | 70.9 (+1.4) | 41.8 (+9.7) | 47.8% |
| **S2** | **G2** | + Direct `[CLS]` head + DiffLR (`2e-5` / `5e-4`) | 10 | 55.7 (**+2.2**) | 71.3 (+0.4) | 41.9 (+0.1) | 46.6% |
| **S3** | **G3** | + Soft Weighted BCE (`p=0.35, cap=4.0`) + LLRD + Hybrid Pool + MSD | 5 | 56.8 (**+1.2**) | 71.4 (+0.1) | 46.4 (+4.5) | 46.1% |
| **S4** | **G4** | + Warmup EMA (`0.995`) + ValNLL Logit De-bias (`β* = 0.657`) | **3** | **61.0** (**+4.1**) | **73.5** (+2.0) | **56.9** (+10.5) | **50.1%** |
| **Total** | **G1–G4** | **Full `S0 → S4` Ladder** | — | **+14.3** | **+4.0** | **+24.8** | **+2.5%** |

### 2. Comparison Against Published Baselines (`train_2020 → test_2021`)

| Model | Source | Params · Pre-train | Micro-F1 | Macro-F1 | Exact Match |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **S4 BERT-base (Proposed)** | This repo | **110M · 0 tweets** | 73.46 | **60.98** | 50.09% |
| TimeLM-large (2022) | SuperTweetEval (EMNLP 2023) | 354M · tweets up to 2022 | — | 58.84 | — |
| OPT-350M | SuperTweetEval (EMNLP 2023) | 350M · general | — | 58.78 | — |
| RoBERTa-large | SuperTweetEval (EMNLP 2023) | 354M · 0 tweets | — | 58.71 | — |
| RoBERTa-large (2020) | CardiffNLP HF | 354M · 0 tweets | 73.24 | 57.95 | 49.37% |
| Twitter-RoBERTa-19-90M | CardiffNLP HF | 125M · 90M tweets | **73.67** | 56.56 | **51.34%** |
| S0 BERT-base (Baseline) | This repo | 110M · 0 tweets | 69.50 | 46.72 | 47.59% |

> **Honest Limitations:** Each configuration is run with a single seed (`42`), iterative design decisions referenced `test_2021` (so we do not claim state-of-the-art), `Twitter-RoBERTa-19-90M` remains slightly higher on Micro-F1 (`+0.21`) and Exact Match (`+1.25`), and multi-label tweets (`≥ 2` labels) remain challenging (`67%` of FN are secondary labels; `48%` of FN have `p < 0.1`).

---

## Repository Structure

```text
tweet_topic_benchmark/
├── tweet_topic/                        # Clean core package (BERT Data-First S0–S4)
│   ├── core/                           # Base interface, ModelFactory, Registry
│   ├── data/                           # TweetTopicDataModule & 19-class taxonomy
│   ├── addons/                         # TweetErrorFixCleaner (S1 · 7-step cleaner)
│   ├── models/bert/                    # Encoder, Direct [CLS], Hybrid Pooling, MSD, Soft W-BCE, Warmup EMA
│   └── evaluation/                     # Micro/Macro/Tweet metrics, ECE calibration, thresholding, selective curves
├── configs/                            # 5 canonical YAML configs (s0_baseline .. s4_ema_debias)
├── notebooks/                          # 4 Kaggle GPU notebooks corresponding to S1, S2, S3, S4
│   ├── 01_s1_tweet_cleaner.ipynb
│   ├── 02_s2_direct_cls_head.ipynb
│   ├── 03_s3_hybrid_pooling_wbce.ipynb
│   └── 04_s4_ema_logit_debias.ipynb
├── scripts/
│   ├── run.py                          # Unified Kaggle-enforced training & evaluation CLI
│   └── run_datafirst_full_analysis.py  # Full ablation, calibration & ValNLL Logit De-bias analysis
├── eda/                                # Exploratory data analysis script, report & figures
├── results/                            # Verified metrics CSV/JSON, per-stage run summaries & research reports
├── presentation/
│   └── BERT_Twitter_Topic_Modeling_final.pptx
└── docs/
    └── final_bai_noi_hoan_chinh.md
```

---

## Quick Navigation

- **4 Kaggle Training Notebooks (`S1 → S4`):**
  1. [01_s1_tweet_cleaner.ipynb](./notebooks/01_s1_tweet_cleaner.ipynb) — G1 · 7-rule `TweetErrorFixCleaner`
  2. [02_s2_direct_cls_head.ipynb](./notebooks/02_s2_direct_cls_head.ipynb) — G2 · Direct `[CLS]` head + Differential LR (`2e-5 / 5e-4`)
  3. [03_s3_hybrid_pooling_wbce.ipynb](./notebooks/03_s3_hybrid_pooling_wbce.ipynb) — G3 · Soft Weighted BCE + LLRD + Hybrid Pooling + MSD
  4. [04_s4_ema_logit_debias.ipynb](./notebooks/04_s4_ema_logit_debias.ipynb) — G4 · Warmup EMA (`0.995`) + ValNLL Logit De-bias (`β* = 0.657`)
- **Reports & Metrics:** [results/README.md](./results/README.md) · [ladder_s0_s4_summary.csv](./results/ladder_s0_s4_summary.csv) · [bert_datafirst_master_report.md](./results/bert_datafirst_master_report.md) · [error_analysis_report.md](./results/error_analysis_report.md)
- **Presentation & Speaking Script:** [BERT_Twitter_Topic_Modeling_final.pptx](./presentation/BERT_Twitter_Topic_Modeling_final.pptx) · [final_bai_noi_hoan_chinh.md](./docs/final_bai_noi_hoan_chinh.md)

---

## Reproducing on Kaggle GPU

All model training runs on Kaggle GPU (T4 / P100) via the notebooks in `notebooks/` or directly via CLI:

```bash
python scripts/run.py --config configs/s4_ema_debias.yaml
```
