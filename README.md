# Multi-Label Topic Classification on Twitter with BERT (`S0 → S4`)

A systematic, data-first deep learning study on **CardiffNLP `tweet_topic_multi`** (19 topics, 7,410 English tweets, temporal split `2019–2020 → 2020–2021`). Keeping a compact **`bert-base-uncased` (109.7M parameters, without additional tweet-domain pretraining)** backbone fixed, we diagnose **4 data-driven gaps (`G1–G4`)** and address each in a controlled four-step progression (**`S1 → S2 → S3 → S4`**):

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
| **S4 BERT-base (Proposed, seed 42)** | This repo | **110M · no tweet pre-train** | 73.46 | **60.98** | 50.09% |
| TimeLM-large (2022) | SuperTweetEval (EMNLP 2023) | 354M · tweets up to 2022 | — | 58.84 | — |
| TimeLM-21 | Antypas et al. (COLING 2022) | 125M · 124M tweets | — | 58.80 | 47.10% |
| OPT-350M | SuperTweetEval (EMNLP 2023) | 350M · general | — | 58.78 | — |
| RoBERTa-large | SuperTweetEval (EMNLP 2023) | 354M · no tweet pre-train | — | 58.71 | — |
| RoBERTa-large (2020) | CardiffNLP HF | 354M · no tweet pre-train | 73.24 | 57.95 | 49.37% |
| Twitter-RoBERTa-19-90M | CardiffNLP HF | 125M · 90M tweets | **73.67** | 56.56 | **51.34%** |
| S0 BERT-base (Baseline, seed 42) | This repo | 110M · no tweet pre-train | 69.50 | 46.72 | 47.59% |

> **Honest Limitations:** Intermediate stages `S1–S3` remain single-seed (`42`), while the baseline (`S0`) and final model (`S4`) are verified across **5 matched seeds (`[42, 101, 202, 303, 404]`)** below. Because iterative design decisions referenced `test_2021`, we **do not claim state-of-the-art**. `Twitter-RoBERTa-19-90M` remains slightly higher on Micro-F1 (`+0.21` vs seed 42) and Exact Match (`+1.25%`), and multi-label tweets (`≥ 2` labels) remain challenging. A 6-model consensus audit on `validation_2020` also estimates `44.1%` (`210/476`) of residual errors reflect extreme `6/6` consensus against noisy/incomplete crowdsourced labels.

### 3. Five-Seed Verification & Homogeneous Ensemble (`[42, 101, 202, 303, 404]`)

Re-running `S0` and `S4` from commit `096319e` on Kaggle Tesla T4 GPUs reproduces seed `42` identically (`46.72` / `60.98`, `0.00` discrepancy) and reveals that seed `42` is the highest single draw (`57.52–60.98`). Across all 5 matched seeds on `test_2021` (`@0.5`), the `S0 → S4` gain remains large and statistically significant (paired two-sided `t`-test; full breakdown in [`results/multiseed/README.md`](./results/multiseed/README.md)):

| Model | Macro-F1 | Micro-F1 | Tail-7 F1 | Exact Match | Micro ECE | Total Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **S0 (Baseline, raw)** | 49.46 ± 2.12 | 70.33 ± 0.62 | 34.42 ± 3.32 | 47.17 ± 0.74% | 0.0087 ± 0.0023 | 1402.8 ± 12.0 |
| *S4a (EMA, raw)* | *59.96 ± 1.00* | *72.15 ± 0.42* | *52.16 ± 2.24* | *46.56 ± 0.77%* | *0.0206 ± 0.0010* | *1453.2 ± 25.5* |
| **S4 (EMA + De-bias)** | **58.61 ± 1.42** | **72.57 ± 0.54** | **50.25 ± 3.02** | **48.62 ± 0.88%** | **0.0137 ± 0.0023** | **1353.4 ± 30.2** |
| **Paired Δ (`S4 − S0`)** | **+9.16** (`p=0.0036`, `d_z=2.74`) | **+2.24** (`p=0.0115`) | **+15.82** (`p=0.0016`, `d_z=3.42`) | **+1.45%** (`p=0.0360`) | +0.0050 (`−33.5%` vs `S4a`) | **−49.4** (`−99.8` vs `S4a`) |
| **S4 5-Seed Ensemble (`logit avg`, `β*=0.5618`)** | **59.66** | **72.69** | **53.25** | **48.72%** | **0.0128** | **1347** |

### 4. ONNX Runtime Export & Dynamic INT8 Audit (`S4` seed `42`, `max_len = 128`)

Measured on the same Kaggle T4 host (4-thread `x86_64` CPU, `onnxruntime 1.32.0`) with a mandatory post-quantization release gate (`ΔMacro-F1 ≥ −1.0`):

| Runtime | Size (MB) | Macro-F1 | Micro-F1 | Tail-7 F1 | CPU `b=1` Mean (p95) | `b=32` Throughput | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 (CPU, 4t) | — | 60.98 | 73.46 | 55.47 | 144.78 ms (152.89 ms) | 8.7 tw/s | Baseline |
| **ONNX Runtime FP32 (CPU, 4t)** | **416.4** | **60.98** | **73.46** | **55.47** | **120.96 ms (126.50 ms)** | **8.3 tw/s** | **Selected (`max \|Δlogit\| = 1.3e-5`)** |
| ONNX INT8 — naive `QInt8` | 173.0 (−58.5%) | 37.50 | 65.68 | 26.25 | 90.05 ms (97.53 ms) | 11.4 tw/s | **Rejected (`−23.48` Ma-F1)** |
| PyTorch FP16 AMP (Tesla T4 GPU) | — | — | — | — | — | 474.8 tw/s (`2.11 ms/tw`) | GPU Reference |

A 7-variant follow-up ablation ([`results/multiseed/quantization_ablation_report.json`](./results/multiseed/quantization_ablation_report.json)) testing `QUInt8`/`QInt8`, per-channel `reduce_range`, `MatMulConstBOnly=True`, symmetric activations, excluding `ResidualHybridPooling`/head nodes, and restricting quantization strictly to FFN layers `0–10` (`int8_qint8_ffn_only`: `268.2 MB`, `test_2021` `Macro-F1 = 37.56`, `−23.42`) showed the same logit shift (`mean |Δlogit| = 0.98–1.17`), consistent with per-tensor dynamic activation quantization around fine-tuned BERT FFN outliers (Bondarenko et al., EMNLP 2021). Accordingly, the local serving API defaults strictly to **numerically faithful `ONNX Runtime FP32`** (`max |Δlogit| = 1.3e-5`, `1.20×` faster CPU `b=1` vs PyTorch on 4 threads, no PyTorch runtime dependency), leaving **QAT / SmoothQuant** as future work for INT8.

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
├── serving/                            # Local CPU FastAPI inference API (ONNX Runtime, no PyTorch runtime dep.)
│   ├── app.py                          # /predict, /predict/batch, /health, /model-info, /metrics
│   ├── predictor.py                    # ONNX Runtime wrapper, validation-NLL prior calibration & margin deferral flag
│   ├── schemas.py                      # Pydantic v2 request/response contracts
│   └── metrics.py                      # In-process thread-safe Prometheus 0.0.4 text exposition
├── configs/                            # 5 canonical YAML configs (s0_baseline .. s4_ema_debias)
├── notebooks/                          # 4 Kaggle GPU notebooks (01_s1 .. 04_s4)
├── scripts/
│   ├── run.py                          # Unified training & evaluation CLI (run training on Kaggle GPU)
│   ├── kaggle_multiseed_onnx.py        # Multi-seed S0/S4 runner + ONNX FP32/INT8 exporter (Kaggle-only)
│   ├── kaggle_quantize_ablation.py     # Post-training dynamic INT8 root-cause ablation (Kaggle CPU)
│   ├── aggregate_multiseed.py          # Computes mean ± std, paired t-test & 5-seed logit ensemble
│   └── run_datafirst_full_analysis.py  # Ablation, calibration & ValNLL logit de-bias report generator
├── eda/                                # Exploratory data analysis script, report & figures
├── results/                            # Verified CSV/JSON metrics, per-stage runs, multiseed/ & 300-DPI figures
├── tests/
│   ├── test_cleaner.py                 # 12 pure-CPU unit tests for TweetErrorFixCleaner & companion cleaners
│   └── test_serving.py                 # 4 API/contract, calibration-parity & synthetic ONNX Runtime tests
├── presentation/
│   └── BERT_Twitter_Topic_Modeling_final.pptx
├── docs/
│   └── final_bai_noi_hoan_chinh.md
├── Dockerfile                          # Lean python:3.11-slim CPU serving container (non-root, HEALTHCHECK)
├── requirements.txt
├── requirements-serving.txt            # CPU-only ONNX Runtime + FastAPI dependencies (no PyTorch)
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

### Local Inference API (FastAPI + ONNX Runtime + Dockerfile)

> **Scope note:** This is a local / self-hosted CPU inference API (not cloud-deployed). Exported ONNX model artifacts are not committed to Git and must be mounted under `artifacts/s4_seed42/` (`model_fp32.onnx`, `metadata.json`, `tokenizer/`). The `"route"` field emits a margin-based JSON deferral flag (`"auto"` vs `"defer_to_llm"`) for downstream callers; no external LLM call is executed inside this service.

```bash
# Local CPU (no PyTorch runtime dependency)
pip install -r requirements-serving.txt
ARTIFACT_DIR=artifacts/s4_seed42 MODEL_PRECISION=fp32 uvicorn serving.app:app --host 0.0.0.0 --port 8000

# Docker (build locally when Docker daemon is running)
docker build -t tweet-topic-serving:latest .
docker run --rm -p 8000:8000 -v "$(pwd)/artifacts/s4_seed42:/app/artifacts/s4_seed42:ro" tweet-topic-serving:latest
```

Endpoints: `POST /predict`, `POST /predict/batch` (1–64 tweets), `GET /health`, `GET /model-info`, and `GET /metrics` (in-process Prometheus `0.0.4` text format tracking request counts, `auto`/`defer_to_llm` flags, label counts, margin sums, and latency histograms). Default `MODEL_PRECISION=fp32` enforces the post-quantization quality gate (`defer_uncertainty_threshold_fp32 = 0.830232`, calibrated on `validation_2020` for 80% target coverage). Automated verification covers 16 `pytest` unit tests (`12` text-preprocessing tests in `tests/test_cleaner.py` and `4` API/contract tests using stub/synthetic ONNX backends in `tests/test_serving.py`).

## License

Released under the [MIT License](./LICENSE).
