# Multi-Seed Verification & ONNX Deployment Benchmark

Reproduced from pinned commit `096319e` on Kaggle (`NvidiaTeslaT4` for training/export; `onnxruntime 1.32.0`).

- **S0 seeds (5):** `[42, 101, 202, 303, 404]` (`configs/s0_baseline.yaml`)
- **S4 seeds (5):** `[42, 101, 202, 303, 404]` (`configs/s4_ema_debias.yaml`)
- **Archived seed `42` match:** Both `S0` (`46.72` Ma-F1 / `69.50` Mi-F1) and `S4` (`60.98` Ma-F1 / `73.46` Mi-F1 / `β* = 0.6570`) reproduced identically (`0.00` discrepancy).

---

## 1. `test_2021` Multi-Seed Stability (`@0.5`, Scale `0–100`, Mean ± Std)

| Model | Macro-F1 | Micro-F1 | Tail-7 F1 | Exact Match | Micro ECE | Total Errors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **S0 (Baseline, raw)** | 49.46 ± 2.12 | 70.33 ± 0.62 | 34.42 ± 3.32 | 47.17 ± 0.74% | 0.0087 ± 0.0023 | 1402.8 ± 12.0 |
| **S4a (EMA, raw)** | 59.96 ± 1.00 | 72.15 ± 0.42 | 52.16 ± 2.24 | 46.56 ± 0.77% | 0.0206 ± 0.0010 | 1453.2 ± 25.5 |
| **S4 (EMA + De-bias)** | **58.61 ± 1.42** | **72.57 ± 0.54** | **50.25 ± 3.02** | **48.62 ± 0.88%** | **0.0137 ± 0.0023** | **1353.4 ± 30.2** |
| **S4 5-Seed Ensemble (`logit avg`, `β* = 0.5618`)** | **59.66** | **72.69** | **53.25** | **48.72%** | **0.0128** | **1347** |

> **Honest variance note:** Original single seed `42` (`60.98` Macro-F1) is the highest single draw across the five seeds (`57.52–60.98`). Evaluating across all 5 matched seeds confirms that `S4`'s lift over `S0` remains large and statistically significant, while ValNLL prior de-biasing consistently cuts `−99.8` mean total errors and `−33.5%` mean Micro ECE relative to raw `S4a`.

### Paired Two-Sided t-Test (`S4 − S0`, `n = 5` matched seeds)

| Metric | Mean Δ ± Std | `t`-stat | `p`-value | Cohen's `d_z` |
| :--- | :---: | :---: | :---: | :---: |
| `macro_f1` | `+9.1560 ± 3.3424` | `6.125` | `3.5986e-03` | `2.74` |
| `micro_f1` | `+2.2440 ± 1.1343` | `4.423` | `1.1480e-02` | `1.98` |
| `tail7_f1` | `+15.8240 ± 4.6327` | `7.638` | `1.5784e-03` | `3.42` |
| `exact_match_pct` | `+1.4520 ± 1.0452` | `3.107` | `3.5995e-02` | `1.39` |
| `micro_ece` | `+0.0050 ± 0.0032` | `3.536` | `2.4103e-02` | `1.58` |

### Per-Seed Breakdown (`test_2021`, `@0.5`)

| Stage | Seed | Best Ep | `β*` (`val_2020`) | Macro-F1 | Micro-F1 | Tail-7 F1 | Exact Match | Micro ECE | FP |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S0` | `42` | 5 | — | 46.72 | 69.50 | 33.50 | 47.59% | 0.0056 | 372 |
| `S0` | `101` | 5 | — | 49.01 | 70.60 | 30.70 | 47.59% | 0.0087 | 464 |
| `S0` | `202` | 7 | — | 52.62 | 71.17 | 39.57 | 46.93% | 0.0122 | 546 |
| `S0` | `303` | 5 | — | 49.05 | 70.25 | 32.99 | 47.77% | 0.0088 | 447 |
| `S0` | `404` | 6 | — | 49.89 | 70.11 | 35.36 | 45.98% | 0.0083 | 481 |
| `S4` | `42` | 3 | `0.6570` | 60.98 | 73.46 | 55.47 | 50.09% | 0.0116 | 495 |
| `S4` | `101` | 3 | `0.6802` | 57.55 | 72.44 | 47.81 | 48.54% | 0.0124 | 543 |
| `S4` | `202` | 3 | `0.6813` | 57.52 | 71.99 | 48.74 | 47.83% | 0.0123 | 533 |
| `S4` | `303` | 4 | `0.5219` | 58.33 | 72.50 | 49.38 | 48.06% | 0.0164 | 565 |
| `S4` | `404` | 4 | `0.5370` | 58.69 | 72.46 | 49.84 | 48.60% | 0.0160 | 561 |

---

## 2. ONNX Runtime FP32 vs Dynamic INT8 Benchmark (`S4` seed `42`, `test_2021`, `max_len = 128`)

### A. Same-Host Export Benchmark (Kaggle T4 VM · 4-thread `x86_64` CPU & Tesla T4 GPU)

Source: [`onnx_benchmark_report.json`](./onnx_benchmark_report.json)

| Runtime | Size (MB) | Macro-F1 | Micro-F1 | Tail-7 F1 | Exact Match | Micro ECE | `b=1` Mean (p95) ms/tw | `b=32` (tw/s) | Gate (`ΔMa ≥ −1.0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 (CPU, 4t) | — | 60.98 | 73.46 | 55.47 | 50.09% | 0.0116 | 144.78 (152.89) | 8.7 | Baseline |
| **ONNX Runtime FP32 (CPU, 4t)** | **416.4** | **60.98** | **73.46** | **55.47** | **50.09%** | **0.0116** | **120.96 (126.50)** | **8.3** | **PASS (Selected)** |
| ONNX INT8 — naive `QInt8` (CPU, 4t) | 173.0 (−58.5%) | 37.50 | 65.68 | 26.25 | 44.55% | 0.0098 | 90.05 (97.53) | 11.4 | **REJECT (−23.48)** |
| PyTorch FP32 (Tesla T4 GPU) | — | 60.98 | 73.46 | 55.47 | 50.09% | 0.0116 | — | 116.9 (`8.55 ms/tw`) | Reference |
| PyTorch FP16 AMP (Tesla T4 GPU) | — | — | — | — | — | — | — | 474.8 (`2.11 ms/tw`) | Reference |

- **`ONNX FP32` numerical parity:** `max |Δlogit| = 1.3e-05` (`mean = 1.0e-06`) vs PyTorch FP32; **`1.20×` faster CPU `b=1`** (`144.78 → 120.96 ms`) with no PyTorch runtime dependency.
- **Naive `QInt8` failure:** `mean |Δlogit| = 1.1847` (`max = 5.5255`), `label_flip_rate = 2.70%`, Macro-Recall collapsed `55.49% → 28.65%`, and empty predictions surged `47 → 335`.

### B. Root-Cause Dynamic INT8 Follow-Up Ablation (`onnxruntime 1.32.0`, 64-Tweet Probe + Full Eval)

Source: [`quantization_ablation_report.json`](./quantization_ablation_report.json) (separate Kaggle CPU-only VM, 4 threads; graph contains 99 `MatMul`/`Gemm` ops: 24 dynamic activation×activation, 3 `ResidualHybridPooling`/head projections, 72 encoder linear ops).

| Candidate (`MatMulConstBOnly=True` except v1) | Size (MB) | Probe64 Signed Shift | Probe64 Mean `\|Δlogit\|` | Probe64 Max `\|Δlogit\|` | Probe64 Flip % | Full `test_2021` Ma-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `int8_quint8_perchannel_rr` *(v1, full graph)* | 173.3 (−58.4%) | +0.5174 *(t21)* | 1.0222 *(t21)* | 5.8428 *(t21)* | 2.60% *(t21)* | `35.93` *(recal `β*=0.069` → `45.63`)* |
| `int8_quint8_constb_pt_no_head` | 173.6 (−58.3%) | +0.6969 | 1.1746 | 4.5758 | 2.63% | — *(rejected)* |
| `int8_quint8_constb_no_head` | 174.0 (−58.2%) | +0.5152 | 1.0222 | 4.5609 | 2.47% | — *(rejected)* |
| `int8_quint8_constb_with_head` | 173.4 (−58.4%) | +0.5146 | 1.0219 | 4.5633 | 2.47% | — *(rejected)* |
| `int8_qint8_constb_no_head` | 174.0 (−58.2%) | +0.5109 | 1.0057 | 4.8720 | 2.63% | — *(rejected)* |
| `int8_qint8_constb_sym_no_head` | 174.0 (−58.2%) | +0.5109 | 1.0057 | 4.8720 | 2.63% | — *(rejected)* |
| `int8_quint8_ffn_only` | 254.8 (−38.8%) | +0.4911 | 1.0059 | 4.6421 | 2.63% | — *(rejected)* |
| `int8_qint8_ffn_only` *(excl. attn, pool/head, L11)* | 268.2 (−35.6%) | +0.4682 | 0.9793 | 4.5831 | 2.55% | **`37.56`** *(−23.42; `FP=155`, `FN=1241`)* |

*(On this CPU-only VM, `int8_qint8_ffn_only` ran `179.92 ms` vs `ONNX FP32` `223.37 ms` at `b=1`, `1.24×` speedup.)*

**Engineering decision:** Even isolating quantization strictly to encoder FFN weights (`layers 0–10`) yields an almost identical `+0.47` signed shift / `0.98` mean `|Δlogit|` drop — consistent with per-tensor dynamic activation quantization collapsing around high-magnitude BERT FFN activation outliers (Bondarenko et al., EMNLP 2021). Refitting `β*` on `validation_2020` recovers less than half the loss (`35.93 → 45.63`). Rather than ship a silently degraded INT8 checkpoint, the local FastAPI API and `Dockerfile` default strictly to numerically faithful **`MODEL_PRECISION=fp32`** (`max |Δlogit| = 1.3e-5`, `defer_uncertainty_threshold_fp32 = 0.830232` fit on `validation_2020` for 80% target coverage); `int8` remains an explicit opt-in pending **Quantization-Aware Training (QAT)** or **SmoothQuant / percentile-clipped static PTQ**.
