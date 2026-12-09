# Multi-Label Topic Classification on Twitter with BERT (`S0 → S4`)

A systematic, data-first deep learning study on **CardiffNLP `tweet_topic_multi`** (19 topics, 7,410 English tweets, temporal split `2019–2020 → 2020–2021`). Keeping a compact **`bert-base-uncased` (109.7M parameters, 0 tweets pre-trained)** backbone fixed, we diagnose **4 data-driven gaps (`G1–G4`)** and address each in a controlled four-step progression (**`S1 → S2 → S3 → S4`**):

- **`G1` (Surface & Tokenization Noise):** `{@Entity@}` wrappers, broken contractions (`don t`), glued/compound hashtags, and emojis collapsing to WordPiece `[UNK]`.
- **`G2` (Head & Optimization Bottleneck):** Stock `BertPooler (tanh)` saturation + uniform learning rate under-training the random classification head.
- **`G3` (Long-Tail Imbalance & Multi-Label Compression):** 20.2× class skew (`news` vs `fashion`) and 51.8% multi-label tweets (`≥ 2` topics).
- **`G4` (Temporal Drift & Logit Bias):** Distribution shift (`2020 → 2021`, `JSD = 0.1377`) and false-positive inflation induced by weighted BCE.

---

## Key Results (`test_2021` Out-of-Time · Scale `0–100`, `@0.5`, Single Seed `42`)

### 1. S0 → S4 Ablation Ladder (Canonical JSON-Synced Metrics)

All values below are verified directly against [`results/datafirst_full_report_data.json`](./results/datafirst_full_report_data.json) and `results/runs/*/metrics_summary.json` (tail tier = 7 rarest classes: `arts`, `family`, `fashion`, `food`, `learning`, `travel`, `youth`; latency measured on **Tesla T4**).

| Stage | Gap | Mode (`β*`) | Main Technique | Best Ep | Macro-F1 | Micro-F1 | Tail-7 F1 | Exact Match | Micro ECE | Latency (ms/tweet) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S0** | — | `raw` | Baseline (`bert-base-uncased` stock head + BCE) | 5 | 46.72 | 69.50 | 33.50 | 47.59% | 0.0056 | 2.06 |
| **S1** | **G1** | `raw` | + `TweetErrorFixCleaner` (before WordPiece) | 6 | 53.50 (**+6.78**) | 70.93 (+1.43) | 41.53 (+8.03) | 47.83% | 0.0093 | 2.01 |
| **S2** | **G2** | `raw` | + Direct `[CLS]` head + DiffLR (`2e-5` / `5e-4`) | 10 | 55.67 (**+2.17**) | 71.32 (+0.39) | 44.56 (+3.03) | 46.58% | 0.0284 | 1.88 |
| **S3** | **G3** | `deb` (`0.324`) | + Soft W-BCE (`p=0.35, cap=4.0`) + LLRD + Hybrid Pool + MSD | 5 | 56.98 (**+1.31**) | 71.75 (+0.43) | 47.56 (+3.00) | 46.69% | 0.0218 | 2.01 |
| *S4a* | *G4* | *`raw`* | *+ Warmup EMA (`0.995`, pre-debias)* | *3* | *61.66* | *72.74* | *55.95* | *47.83%* | *0.0208* | *1.83* |
| **S4 (Final)** | **G4** | `deb` (`0.657`) | + Warmup EMA (`0.995`) + ValNLL Logit De-bias | **3** | **60.98** (**+4.00**) | **73.46** (+1.71) | **55.47** (+7.91) | **50.09%** | **0.0116** | **1.83** |
| **Total** | **G1–G4** | — | **Full `S0 → S4` Ladder** | — | **+14.26** | **+3.96** | **+21.97** | **+2.50%** | **−44.2% vs S4a** | **−11.2%** |

> *Note on `S3` mode:* Uncalibrated `S3a (raw, β = 0)` scores `56.83` Macro-F1 / `71.42` Micro-F1 / `46.10%` Exact Match / `0.0225` ECE; applying ValNLL prior de-bias (`β* = 0.3235`, fit on `validation_2020`) yields the `S3` row above (`56.98` / `71.75`). Both rows are recorded in [`results/ladder_s0_s4_summary.csv`](./results/ladder_s0_s4_summary.csv). Also note `S1` gains occur at fixed threshold `@0.5` (`mAP` shifts `77.82/58.45 → 77.10/58.06`), whereas `S3`, `S4`, and the full `S0 → S4` progression improve across `@0.5`, validation-tuned `τ`, and `mAP` (`81.25/62.39`).

### 2. Comparison Against Published Baselines (`train_2020 → test_2021`)

| Model | Source | Params · Pre-train | Micro-F1 | Macro-F1 | Exact Match |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **S4 BERT-base (Proposed, seed 42)** | This repo | **110M · 0 tweets** | 73.46 | **60.98** | 50.09% |
| TimeLM-large (2022) | SuperTweetEval (EMNLP 2023) | 354M · tweets up to 2022 | — | 58.84 | — |
| TimeLM-21 | Antypas et al. (COLING 2022) | 125M · 124M tweets | — | 58.80 | 47.10% |
| OPT-350M | SuperTweetEval (EMNLP 2023) | 350M · general | — | 58.78 | — |
| RoBERTa-large | SuperTweetEval (EMNLP 2023) | 354M · 0 tweets | — | 58.71 | — |
| RoBERTa-large (2020) | CardiffNLP HF | 354M · 0 tweets | 73.24 | 57.95 | 49.37% |
| Twitter-RoBERTa-19-90M | CardiffNLP HF | 125M · 90M tweets | **73.67** | 56.56 | **51.34%** |
| S0 BERT-base (Baseline, seed 42) | This repo | 110M · 0 tweets | 69.50 | 46.72 | 47.59% |

> **Honest Limitations:** Each configuration is run with a single seed (`42`), and iterative design decisions referenced `test_2021` (so we **do not claim state-of-the-art**). `Twitter-RoBERTa-19-90M` remains slightly higher on Micro-F1 (`+0.21`) and Exact Match (`+1.25%`), and multi-label tweets (`≥ 2` labels) remain challenging. A 6-model consensus audit on `validation_2020` also estimates `44.1%` (`210/476`) of residual errors reflect extreme `6/6` consensus against noisy/incomplete crowdsourced labels.

---

## Repository Structure

```text
tweet_topic_benchmark/
├── tweet_topic/                        # Core package (BERT Data-First S0–S4)
│   ├── core/                           # Base interface, ModelFactory, Registry
│   ├── data/                           # TweetTopicDataModule & 19-class taxonomy
│   ├── addons/                         # TweetTextCleaner, TweetTextCleanerV2, TweetErrorFixCleaner
│   ├── models/bert/                    # Encoder, Direct [CLS], Hybrid Pooling, MSD, Soft W-BCE, Warmup EMA
│   └── evaluation/                     # Micro/Macro/Tweet metrics, ECE calibration, thresholding, selective curves
├── configs/                            # 5 canonical YAML configs (s0_baseline .. s4_ema_debias)
├── notebooks/                          # 4 Kaggle GPU notebooks (01_s1 .. 04_s4)
├── scripts/
│   ├── run.py                          # Unified training & evaluation CLI (run training on Kaggle GPU)
│   └── run_datafirst_full_analysis.py  # Ablation, calibration & ValNLL logit de-bias report generator
├── eda/                                # Exploratory data analysis script, report & figures
├── results/                            # Verified CSV/JSON metrics, per-stage runs, reports & 300-DPI figures
├── tests/
│   └── test_cleaner.py                 # Pure-CPU unit tests for TweetErrorFixCleaner & companion cleaners
├── presentation/
│   └── BERT_Twitter_Topic_Modeling_final.pptx
├── docs/
│   └── final_bai_noi_hoan_chinh.md
├── requirements.txt
├── setup.py
└── LICENSE                             # MIT License
```

---

## Quick Navigation

- **4 Kaggle Training Notebooks (`S1 → S4`):**
  1. [01_s1_tweet_cleaner.ipynb](./notebooks/01_s1_tweet_cleaner.ipynb) — `G1` · `TweetErrorFixCleaner`
  2. [02_s2_direct_cls_head.ipynb](./notebooks/02_s2_direct_cls_head.ipynb) — `G2` · Direct `[CLS]` head + Differential LR (`2e-5 / 5e-4`)
  3. [03_s3_hybrid_pooling_wbce.ipynb](./notebooks/03_s3_hybrid_pooling_wbce.ipynb) — `G3` · Soft Weighted BCE + LLRD + Hybrid Pooling + MSD
  4. [04_s4_ema_logit_debias.ipynb](./notebooks/04_s4_ema_logit_debias.ipynb) — `G4` · Warmup EMA (`0.995`) + ValNLL Logit De-bias (`β* = 0.657`)
- **Reports & Metrics:** [results/README.md](./results/README.md) · [ladder_s0_s4_summary.csv](./results/ladder_s0_s4_summary.csv) · [bert_datafirst_master_report.md](./results/bert_datafirst_master_report.md) · [error_analysis_report.md](./results/error_analysis_report.md)
- **Presentation & Speaking Script:** [BERT_Twitter_Topic_Modeling_final.pptx](./presentation/BERT_Twitter_Topic_Modeling_final.pptx) · [final_bai_noi_hoan_chinh.md](./docs/final_bai_noi_hoan_chinh.md)

---

## Setup & Usage

```bash
pip install -r requirements.txt
pip install -e .

# Run lightweight pure-CPU preprocessing unit tests locally
pytest tests/ -v
```

### Reproducing Training on Kaggle GPU
All model training runs on **Kaggle GPU (Tesla T4 / P100)** via `notebooks/` or:

```bash
python scripts/run.py --config configs/s4_ema_debias.yaml
```

## License

Released under the [MIT License](./LICENSE).
