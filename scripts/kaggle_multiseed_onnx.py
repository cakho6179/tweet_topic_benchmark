"""Kaggle GPU runner for multi-seed S0/S4 verification and ONNX FP32/INT8 export.

Strictly enforces execution inside a Kaggle kernel runtime (never trains locally).
Produces per-seed canonical metrics (@0.5), validation-fitted ValNLL Bayes prior
logit de-biasing (for S4), compact probability Parquet dumps for offline 5-seed
ensembling, and an optional ONNX FP32 vs INT8 dynamic-quantization benchmark bundle.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_REPO_URL = "https://github.com/cakho6179/tweet_topic_benchmark.git"
STAGE_CONFIGS = {
    "s0": "configs/s0_baseline.yaml",
    "s4": "configs/s4_ema_debias.yaml",
}
TAIL7_INDICES = [0, 4, 5, 8, 10, 17, 18]  # arts, family, fashion, food, learning, travel, youth


def _enforce_kaggle_runtime() -> None:
    in_kaggle = os.name == "posix" and bool(
        os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
        or os.environ.get("KAGGLE_URL_BASE")
        or Path("/kaggle/working").exists()
    )
    if not in_kaggle:
        raise RuntimeError(
            "LOCAL TRAINING IS FORBIDDEN! Run scripts/kaggle_multiseed_onnx.py exclusively on Kaggle GPU."
        )


def _ensure_repo(repo_dir: Path, repo_url: str, rev: Optional[str]) -> Path:
    if (repo_dir / "tweet_topic").is_dir() and (repo_dir / "configs").is_dir():
        return repo_dir
    for attempt in range(1, 4):
        if repo_dir.exists():
            shutil.rmtree(repo_dir, ignore_errors=True)
        cmd = ["git", "clone", "--depth", "1", repo_url, str(repo_dir)]
        if rev:
            cmd = ["git", "clone", repo_url, str(repo_dir)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            if rev:
                subprocess.check_call(["git", "checkout", rev], cwd=str(repo_dir))
            return repo_dir
        print(f"[warn] git clone attempt {attempt}/3 failed: {res.stderr.strip()}", flush=True)
        time.sleep(3 * attempt)
    raise RuntimeError(f"Failed to clone {repo_url} after 3 attempts.")


def _ensure_onnx_packages() -> None:
    missing = []
    for mod, pkg in [("onnx", "onnx"), ("onnxruntime", "onnxruntime"), ("onnxscript", "onnxscript")]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[setup] Installing ONNX packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _compute_tail7_f1(y_true, y_pred) -> float:
    from sklearn.metrics import f1_score

    per_cls = f1_score(y_true, y_pred, average=None, zero_division=0)
    return round(float(per_cls[TAIL7_INDICES].mean()), 6)


def _evaluate_split(y_true, probs, threshold: float = 0.5) -> Dict[str, Any]:
    import numpy as np
    from tweet_topic.evaluation.calibration import expected_calibration_error
    from tweet_topic.evaluation.metrics import compute_metrics

    y_t = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    y_p = (p >= threshold).astype(int)
    m = compute_metrics(y_t, y_p)
    ece = expected_calibration_error(y_t, p)
    fp = int(((y_p == 1) & (y_t == 0)).sum())
    fn = int(((y_p == 0) & (y_t == 1)).sum())
    empty = int((y_p.sum(axis=1) == 0).sum())
    return {
        "macro_f1": round(float(m["macro_f1"]) * 100.0, 4),
        "micro_f1": round(float(m["micro_f1"]) * 100.0, 4),
        "tail7_f1": round(_compute_tail7_f1(y_t, y_p) * 100.0, 4),
        "exact_match_pct": round(float(m["exact_match_ratio"]) * 100.0, 4),
        "macro_precision": round(float(m["macro_precision"]) * 100.0, 4),
        "macro_recall": round(float(m["macro_recall"]) * 100.0, 4),
        "micro_precision": round(float(m["micro_precision"]) * 100.0, 4),
        "micro_recall": round(float(m["micro_recall"]) * 100.0, 4),
        "micro_ece": round(float(ece["micro_ece"]), 6),
        "macro_ece": round(float(ece["macro_ece"]), 6),
        "fp": fp,
        "fn": fn,
        "total_errors": fp + fn,
        "empty_preds": empty,
    }


def _save_probs_parquet(out_path: Path, split_map: Dict[str, tuple], topic_classes: List[str]) -> None:
    import pandas as pd

    frames = []
    for split_name, (ids, y_true, probs) in split_map.items():
        data: Dict[str, Any] = {"split": split_name, "id": [str(i) for i in ids]}
        for idx, cls_name in enumerate(topic_classes):
            data[f"y_{idx}"] = y_true[:, idx].astype("int8")
            data[f"p_{idx}"] = probs[:, idx].astype("float32")
        frames.append(pd.DataFrame(data))
    pd.concat(frames, ignore_index=True).to_parquet(out_path, index=False)


def _calibrate_defer_threshold(val_probs, target_coverage: float = 0.80) -> float:
    """Fits margin uncertainty cutoff on validation_2020 so <= target_coverage tweets auto-route."""
    import numpy as np
    from tweet_topic.evaluation.selective import uncertainty_scores

    scores = np.sort(uncertainty_scores(val_probs, thresholds=0.5, mode="margin"))
    idx = int(round(np.clip(target_coverage, 0.0, 1.0) * len(scores))) - 1
    idx = max(0, min(len(scores) - 1, idx))
    return float(scores[idx])


def _latency_stats(samples_sec: List[float], batch_size: int) -> Dict[str, float]:
    import numpy as np

    ms_per_batch = np.asarray(samples_sec, dtype=np.float64) * 1000.0
    ms_per_tweet = ms_per_batch / float(batch_size)
    return {
        "batch_size": int(batch_size),
        "mean_ms_per_batch": round(float(ms_per_batch.mean()), 4),
        "p50_ms_per_tweet": round(float(np.percentile(ms_per_tweet, 50)), 4),
        "p95_ms_per_tweet": round(float(np.percentile(ms_per_tweet, 95)), 4),
        "mean_ms_per_tweet": round(float(ms_per_tweet.mean()), 4),
        "throughput_tweets_per_sec": round(float(1000.0 / max(1e-9, ms_per_tweet.mean())), 2),
    }


def _export_and_benchmark_onnx(
    clf,
    artifact_dir: Path,
    report_path: Path,
    val_texts: List[str],
    y_val,
    test_splits_data: Dict[str, tuple],
    beta_star: Optional[float],
    log_pos_weight: Optional[List[float]],
    defer_threshold: float,
    target_coverage: float,
    preprocessor_name: Optional[str],
    stage: str,
    seed: int,
    warmup: int,
    iters_b1: int,
    iters_b32: int,
) -> Dict[str, Any]:
    _ensure_onnx_packages()

    import numpy as np
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from tweet_topic.data.taxonomy import TOPIC_CLASSES
    from tweet_topic.evaluation.calibration import apply_prior_debias

    artifact_dir.mkdir(parents=True, exist_ok=True)

    class _LogitsWrapper(nn.Module):
        def __init__(self, inner: nn.Module):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            out = self.inner(input_ids=input_ids, attention_mask=attention_mask)
            return out if torch.is_tensor(out) else out.logits

    max_len = int(clf.max_length)
    tokenizer = clf.tokenizer
    tokenizer.save_pretrained(artifact_dir / "tokenizer")

    wrapped_cpu = _LogitsWrapper(clf.model.to("cpu").eval())
    dummy = tokenizer(
        ["Breaking news: OpenAI releases a smaller reasoning model for developers."],
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    fp32_path = artifact_dir / "model_fp32.onnx"
    int8_path = artifact_dir / "model_int8.onnx"

    export_kwargs: Dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    print(f"[onnx] Exporting FP32 ONNX graph -> {fp32_path}", flush=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapped_cpu,
            (dummy["input_ids"].long(), dummy["attention_mask"].long()),
            str(fp32_path),
            **export_kwargs,
        )

    print(f"[onnx] Quantizing dynamic INT8 (MatMul, Gemm) -> {int8_path}", flush=True)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
    )

    def _to_probs(logits_arr: np.ndarray) -> np.ndarray:
        if beta_star is not None and log_pos_weight is not None:
            return apply_prior_debias(logits_arr, np.asarray(log_pos_weight, dtype=np.float64), beta_star)
        z = np.clip(logits_arr.astype(np.float64), -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-z))

    def _encode(texts: List[str]) -> Dict[str, np.ndarray]:
        enc = tokenizer(
            [str(t) for t in texts],
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="np",
        )
        return {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }

    def _make_ort_cpu(model_path: Path, threads: int) -> ort.InferenceSession:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def _predict_ort(sess: ort.InferenceSession, enc: Dict[str, np.ndarray], batch_size: int = 64) -> np.ndarray:
        chunks = []
        n = len(enc["input_ids"])
        for i in range(0, n, batch_size):
            feed = {
                "input_ids": enc["input_ids"][i : i + batch_size],
                "attention_mask": enc["attention_mask"][i : i + batch_size],
            }
            chunks.append(sess.run(["logits"], feed)[0])
        return np.vstack(chunks)

    def _predict_torch(model_mod: nn.Module, enc: Dict[str, np.ndarray], device: str, batch_size: int = 64) -> np.ndarray:
        model_mod.to(device).eval()
        chunks = []
        n = len(enc["input_ids"])
        with torch.no_grad():
            for i in range(0, n, batch_size):
                ids_t = torch.from_numpy(enc["input_ids"][i : i + batch_size]).to(device)
                mask_t = torch.from_numpy(enc["attention_mask"][i : i + batch_size]).to(device)
                chunks.append(model_mod(ids_t, mask_t).float().cpu().numpy())
        return np.vstack(chunks)

    cpu_threads = max(1, os.cpu_count() or 2)
    sess_fp32_mt = _make_ort_cpu(fp32_path, cpu_threads)
    sess_int8_mt = _make_ort_cpu(int8_path, cpu_threads)
    sess_fp32_1t = _make_ort_cpu(fp32_path, 1)
    sess_int8_1t = _make_ort_cpu(int8_path, 1)

    eval_device = "cuda" if torch.cuda.is_available() else "cpu"
    quality: Dict[str, Any] = {}
    fidelity: Dict[str, Any] = {}
    for split_name, (texts, y_true, _) in [("validation_2020", (val_texts, y_val, None)), *test_splits_data.items()]:
        enc = _encode(texts)
        z_pt = _predict_torch(wrapped_cpu, enc, eval_device)
        z_fp32 = _predict_ort(sess_fp32_mt, enc)
        z_int8 = _predict_ort(sess_int8_mt, enc)

        p_pt, p_fp32, p_int8 = _to_probs(z_pt), _to_probs(z_fp32), _to_probs(z_int8)
        m_pt = _evaluate_split(y_true, p_pt)
        m_fp32 = _evaluate_split(y_true, p_fp32)
        m_int8 = _evaluate_split(y_true, p_int8)
        quality[split_name] = {
            "pytorch_fp32": m_pt,
            "onnx_fp32": m_fp32,
            "onnx_int8": m_int8,
            "delta_onnx_fp32_vs_pt": {
                "macro_f1": round(m_fp32["macro_f1"] - m_pt["macro_f1"], 4),
                "micro_f1": round(m_fp32["micro_f1"] - m_pt["micro_f1"], 4),
                "tail7_f1": round(m_fp32["tail7_f1"] - m_pt["tail7_f1"], 4),
                "exact_match_pct": round(m_fp32["exact_match_pct"] - m_pt["exact_match_pct"], 4),
                "micro_ece": round(m_fp32["micro_ece"] - m_pt["micro_ece"], 6),
            },
            "delta_onnx_int8_vs_fp32": {
                "macro_f1": round(m_int8["macro_f1"] - m_fp32["macro_f1"], 4),
                "micro_f1": round(m_int8["micro_f1"] - m_fp32["micro_f1"], 4),
                "tail7_f1": round(m_int8["tail7_f1"] - m_fp32["tail7_f1"], 4),
                "exact_match_pct": round(m_int8["exact_match_pct"] - m_fp32["exact_match_pct"], 4),
                "micro_ece": round(m_int8["micro_ece"] - m_fp32["micro_ece"], 6),
            },
        }
        pred_fp32 = (p_fp32 >= 0.5).astype(int)
        pred_int8 = (p_int8 >= 0.5).astype(int)
        fidelity[split_name] = {
            "fp32_vs_pt_max_abs_logit": round(float(np.max(np.abs(z_fp32 - z_pt))), 6),
            "fp32_vs_pt_mean_abs_logit": round(float(np.mean(np.abs(z_fp32 - z_pt))), 6),
            "int8_vs_fp32_max_abs_logit": round(float(np.max(np.abs(z_int8 - z_fp32))), 6),
            "int8_vs_fp32_mean_abs_logit": round(float(np.mean(np.abs(z_int8 - z_fp32))), 6),
            "int8_vs_fp32_label_flip_rate_pct": round(float((pred_int8 != pred_fp32).mean() * 100.0), 4),
        }

    # Recompute validation-fitted defer threshold specifically for ONNX INT8 probs too
    enc_val = _encode(val_texts)
    defer_int8 = _calibrate_defer_threshold(_to_probs(_predict_ort(sess_int8_mt, enc_val)), target_coverage)

    # Latency benchmark on real test_2021 tweets (padded to max_length=128)
    bench_texts = test_splits_data["test_2021"][0][:32]
    enc_b1 = _encode(bench_texts[:1])
    enc_b32 = _encode(bench_texts[:32])

    def _bench_ort(sess: ort.InferenceSession, feed: Dict[str, np.ndarray], n_warm: int, n_run: int) -> Dict[str, float]:
        for _ in range(n_warm):
            sess.run(["logits"], feed)
        times = []
        for _ in range(n_run):
            t0 = time.perf_counter()
            sess.run(["logits"], feed)
            times.append(time.perf_counter() - t0)
        return _latency_stats(times, len(feed["input_ids"]))

    def _bench_torch_cpu(model_mod: nn.Module, enc: Dict[str, np.ndarray], threads: int, n_warm: int, n_run: int) -> Dict[str, float]:
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(threads)
        model_mod.to("cpu").eval()
        ids_t = torch.from_numpy(enc["input_ids"])
        mask_t = torch.from_numpy(enc["attention_mask"])
        with torch.no_grad():
            for _ in range(n_warm):
                model_mod(ids_t, mask_t)
            times = []
            for _ in range(n_run):
                t0 = time.perf_counter()
                model_mod(ids_t, mask_t)
                times.append(time.perf_counter() - t0)
        torch.set_num_threads(prev_threads)
        return _latency_stats(times, len(enc["input_ids"]))

    cpu_mt_pt_b1 = _bench_torch_cpu(wrapped_cpu, enc_b1, cpu_threads, min(10, warmup), max(30, iters_b1 // 2))
    cpu_mt_fp32_b1 = _bench_ort(sess_fp32_mt, enc_b1, warmup, iters_b1)
    cpu_mt_int8_b1 = _bench_ort(sess_int8_mt, enc_b1, warmup, iters_b1)
    cpu_1t_fp32_b1 = _bench_ort(sess_fp32_1t, enc_b1, min(10, warmup), max(30, iters_b1 // 2))
    cpu_1t_int8_b1 = _bench_ort(sess_int8_1t, enc_b1, min(10, warmup), max(30, iters_b1 // 2))

    cpu_mt_pt_b32 = _bench_torch_cpu(wrapped_cpu, enc_b32, cpu_threads, 5, max(8, iters_b32 // 3))
    cpu_mt_fp32_b32 = _bench_ort(sess_fp32_mt, enc_b32, 8, iters_b32)
    cpu_mt_int8_b32 = _bench_ort(sess_int8_mt, enc_b32, 8, iters_b32)

    latency: Dict[str, Any] = {
        "cpu_threads_mt": cpu_threads,
        "cpu_model": platform.processor() or platform.machine(),
        "max_length": max_len,
        "batch_1": {
            "pytorch_fp32_mt": cpu_mt_pt_b1,
            "onnx_fp32_mt": cpu_mt_fp32_b1,
            "onnx_int8_mt": cpu_mt_int8_b1,
            "onnx_fp32_1t": cpu_1t_fp32_b1,
            "onnx_int8_1t": cpu_1t_int8_b1,
            "speedup_int8_vs_pytorch_fp32_mt": round(cpu_mt_pt_b1["mean_ms_per_tweet"] / max(1e-9, cpu_mt_int8_b1["mean_ms_per_tweet"]), 2),
            "speedup_int8_vs_onnx_fp32_mt": round(cpu_mt_fp32_b1["mean_ms_per_tweet"] / max(1e-9, cpu_mt_int8_b1["mean_ms_per_tweet"]), 2),
            "speedup_int8_vs_onnx_fp32_1t": round(cpu_1t_fp32_b1["mean_ms_per_tweet"] / max(1e-9, cpu_1t_int8_b1["mean_ms_per_tweet"]), 2),
        },
        "batch_32": {
            "pytorch_fp32_mt": cpu_mt_pt_b32,
            "onnx_fp32_mt": cpu_mt_fp32_b32,
            "onnx_int8_mt": cpu_mt_int8_b32,
            "speedup_int8_vs_pytorch_fp32_mt": round(cpu_mt_pt_b32["mean_ms_per_tweet"] / max(1e-9, cpu_mt_int8_b32["mean_ms_per_tweet"]), 2),
            "speedup_int8_vs_onnx_fp32_mt": round(cpu_mt_fp32_b32["mean_ms_per_tweet"] / max(1e-9, cpu_mt_int8_b32["mean_ms_per_tweet"]), 2),
        },
    }

    if torch.cuda.is_available():
        wrapped_gpu = wrapped_cpu.to("cuda").eval()
        ids_g = torch.from_numpy(enc_b32["input_ids"]).to("cuda")
        mask_g = torch.from_numpy(enc_b32["attention_mask"]).to("cuda")
        gpu_res = {}
        for mode_name, use_amp in [("pytorch_fp32_cuda_b32", False), ("pytorch_fp16_amp_cuda_b32", True)]:
            with torch.no_grad():
                for _ in range(15):
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        wrapped_gpu(ids_g, mask_g)
                torch.cuda.synchronize()
                times = []
                for _ in range(60):
                    t0 = time.perf_counter()
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        wrapped_gpu(ids_g, mask_g)
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
            gpu_res[mode_name] = _latency_stats(times, 32)
        gpu_res["gpu_name"] = torch.cuda.get_device_name(0)
        latency["gpu"] = gpu_res

    fp32_mb = round(fp32_path.stat().st_size / (1024 ** 2), 2)
    int8_mb = round(int8_path.stat().st_size / (1024 ** 2), 2)
    sizes = {
        "onnx_fp32_mb": fp32_mb,
        "onnx_int8_mb": int8_mb,
        "size_reduction_pct": round((1.0 - int8_mb / max(1e-9, fp32_mb)) * 100.0, 2),
    }

    metadata = {
        "model_id": f"{stage}_seed{seed}",
        "backbone": clf.model_name,
        "stage": stage,
        "seed": seed,
        "max_length": max_len,
        "preprocessor": preprocessor_name,
        "labels": list(TOPIC_CLASSES),
        "threshold": 0.5,
        "beta_star": None if beta_star is None else round(float(beta_star), 6),
        "log_pos_weight": None if log_pos_weight is None else [round(float(x), 6) for x in log_pos_weight],
        "selective": {
            "mode": "margin",
            "target_coverage": target_coverage,
            "defer_uncertainty_threshold_fp32": round(float(defer_threshold), 6),
            "defer_uncertainty_threshold_int8": round(float(defer_int8), 6),
        },
        "files": {
            "fp32": "model_fp32.onnx",
            "int8": "model_int8.onnx",
            "tokenizer_dir": "tokenizer",
        },
        "sizes_mb": sizes,
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    report = {
        "stage": stage,
        "seed": seed,
        "onnxruntime_version": ort.__version__,
        "torch_version": torch.__version__,
        "sizes": sizes,
        "fidelity": fidelity,
        "quality": quality,
        "latency": latency,
        "metadata": metadata,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[onnx] Benchmark saved -> {report_path}", flush=True)
    print(
        f"[onnx] Size: {fp32_mb} MB -> {int8_mb} MB (-{sizes['size_reduction_pct']}%) | "
        f"test_2021 Ma-F1 PT={quality['test_2021']['pytorch_fp32']['macro_f1']:.2f} "
        f"FP32={quality['test_2021']['onnx_fp32']['macro_f1']:.2f} "
        f"INT8={quality['test_2021']['onnx_int8']['macro_f1']:.2f} | "
        f"CPU b=1 INT8={cpu_mt_int8_b1['mean_ms_per_tweet']:.2f} ms "
        f"({latency['batch_1']['speedup_int8_vs_pytorch_fp32_mt']}x vs PT)",
        flush=True,
    )
    return report


def main() -> int:
    _enforce_kaggle_runtime()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=sorted(STAGE_CONFIGS), required=True)
    parser.add_argument("--seeds", required=True, help="Comma-separated integer seeds, e.g. 42,101,202")
    parser.add_argument("--out-dir", default="/kaggle/working")
    parser.add_argument("--repo-dir", default="/tmp/tweet_topic_benchmark")
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    parser.add_argument("--rev", default=None, help="Optional git SHA/branch to checkout")
    parser.add_argument("--export-onnx-seed", type=int, default=None)
    parser.add_argument("--target-coverage", type=float, default=0.80)
    parser.add_argument("--bench-warmup", type=int, default=20)
    parser.add_argument("--bench-iters-b1", type=int, default=120)
    parser.add_argument("--bench-iters-b32", type=int, default=30)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = _ensure_repo(Path(args.repo_dir), args.repo_url, args.rev)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    import numpy as np
    import torch
    import yaml
    from tweet_topic.core.factory import ModelFactory
    from tweet_topic.core.registry import get_preprocessor
    from tweet_topic.data.dataset import TweetTopicDataModule
    from tweet_topic.data.taxonomy import TOPIC_CLASSES
    from tweet_topic.evaluation.calibration import apply_prior_debias, fit_prior_debias, probs_to_logits
    from tweet_topic.evaluation.selective import coverage_curve

    cfg_path = repo_dir / STAGE_CONFIGS[args.stage]
    base_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    print(
        f"[init] stage={args.stage} seeds={seeds} cuda={torch.cuda.is_available()} "
        f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
        flush=True,
    )

    data_cfg = base_cfg.get("data", {})
    dm = TweetTopicDataModule(
        dataset_name=data_cfg.get("dataset_name", "cardiffnlp/tweet_topic_multi"),
        train_split=data_cfg.get("train_split", "train_2020"),
        val_split=data_cfg.get("val_split", "validation_2020"),
        test_splits=data_cfg.get("test_splits", ["test_2020", "test_2021"]),
    ).setup()

    train_texts, y_train = dm.get_train_data()
    val_texts, y_val = dm.get_val_data()
    val_ids = [str(i) for i in range(len(val_texts))]
    test_splits_data = dm.get_test_splits()

    prep_name = base_cfg.get("preprocessor")
    if prep_name:
        prep = get_preprocessor(prep_name)(base_cfg.get("preprocessor_config"))
        train_texts = prep.transform(train_texts)
        val_texts = prep.transform(val_texts)
        test_splits_data = {k: (prep.transform(t), y, ids) for k, (t, y, ids) in test_splits_data.items()}
        print(f"[data] Applied preprocessor: {prep_name}", flush=True)

    loss_cfg = base_cfg.get("model", {})
    log_pos_weight = None
    if loss_cfg.get("loss_type") == "weighted_bce":
        lp = loss_cfg.get("loss_params") or {}
        power = float(lp.get("power", 1.0))
        pw_max = float(lp.get("pos_weight_max", 30.0))
        pos = y_train.sum(axis=0)
        neg = len(y_train) - pos
        w_c = np.clip(np.power(np.maximum(neg / np.maximum(pos, 1.0), 1.0), power), 1.0, pw_max)
        log_pos_weight = np.log(w_c)

    if args.export_onnx_seed is not None:
        _ensure_onnx_packages()

    shard_runs = []
    for seed in seeds:
        print(f"\n========== STAGE={args.stage.upper()} | SEED={seed} ==========", flush=True)
        model_cfg = dict(base_cfg["model"])
        model_cfg["seed"] = seed
        clf = ModelFactory.create(model_cfg)
        clf.fit(train_texts, y_train, val_texts, y_val)

        val_probs_raw = clf.predict_proba(val_texts)
        test_probs_raw = {}
        infer_sec = {}
        for s_name, (texts, _, _) in test_splits_data.items():
            test_probs_raw[s_name] = clf.predict_proba(texts)
            if clf.last_infer_sec is not None:
                infer_sec[s_name] = float(clf.last_infer_sec)

        raw_metrics = {"validation_2020": _evaluate_split(y_val, val_probs_raw)}
        for s_name, (_, y_t, _) in test_splits_data.items():
            raw_metrics[s_name] = _evaluate_split(y_t, test_probs_raw[s_name])

        beta_star: Optional[float] = None
        deb_metrics: Optional[Dict[str, Any]] = None
        active_val_probs = val_probs_raw
        active_t21_probs = test_probs_raw["test_2021"]

        if log_pos_weight is not None:
            z_val = probs_to_logits(val_probs_raw)
            beta_star = float(fit_prior_debias(z_val, y_val, log_pos_weight, bounds=(0.0, 1.2)))
            val_probs_deb = apply_prior_debias(z_val, log_pos_weight, beta_star)
            deb_metrics = {"validation_2020": _evaluate_split(y_val, val_probs_deb)}
            for s_name, (_, y_t, _) in test_splits_data.items():
                p_deb = apply_prior_debias(probs_to_logits(test_probs_raw[s_name]), log_pos_weight, beta_star)
                deb_metrics[s_name] = _evaluate_split(y_t, p_deb)
                if s_name == "test_2021":
                    active_t21_probs = p_deb
            active_val_probs = val_probs_deb

        defer_thr = _calibrate_defer_threshold(active_val_probs, args.target_coverage)
        sel_t21 = coverage_curve(
            test_splits_data["test_2021"][1],
            active_t21_probs,
            thresholds=0.5,
            mode="margin",
            coverages=[1.0, 0.9, 0.8, 0.7],
        )

        record = {
            "stage": args.stage,
            "seed": seed,
            "best_epoch": clf.best_epoch,
            "beta_star": None if beta_star is None else round(beta_star, 6),
            "log_pos_weight": None if log_pos_weight is None else [round(float(x), 6) for x in log_pos_weight.tolist()],
            "defer_uncertainty_threshold_cov80": round(defer_thr, 6),
            "raw_metrics": raw_metrics,
            "debiased_metrics": deb_metrics,
            "selective_test_2021": sel_t21,
            "efficiency": dict(clf.efficiency_stats or {}),
            "split_infer_sec": infer_sec,
        }
        summary_file = out_dir / f"{args.stage}_seed{seed}_summary.json"
        summary_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
        shard_runs.append(record)

        split_dump = {"validation_2020": (val_ids, y_val, val_probs_raw)}
        for s_name, (_, y_t, ids) in test_splits_data.items():
            split_dump[s_name] = (ids, y_t, test_probs_raw[s_name])
        _save_probs_parquet(out_dir / f"probs_{args.stage}_seed{seed}.parquet", split_dump, TOPIC_CLASSES)

        hl = deb_metrics["test_2021"] if deb_metrics is not None else raw_metrics["test_2021"]
        print(
            f"[done] {args.stage} seed={seed} ep={clf.best_epoch} beta={record['beta_star']} | "
            f"test_2021 @0.5: Ma-F1={hl['macro_f1']:.2f} Mi-F1={hl['micro_f1']:.2f} "
            f"Tail7={hl['tail7_f1']:.2f} EM={hl['exact_match_pct']:.2f}% ECE={hl['micro_ece']:.4f} "
            f"FP={hl['fp']}",
            flush=True,
        )

        if args.export_onnx_seed is not None and seed == args.export_onnx_seed:
            _export_and_benchmark_onnx(
                clf=clf,
                artifact_dir=out_dir / "artifacts" / f"{args.stage}_seed{seed}",
                report_path=out_dir / "onnx_benchmark_report.json",
                val_texts=val_texts,
                y_val=y_val,
                test_splits_data=test_splits_data,
                beta_star=beta_star,
                log_pos_weight=None if log_pos_weight is None else log_pos_weight.tolist(),
                defer_threshold=defer_thr,
                target_coverage=args.target_coverage,
                preprocessor_name=prep_name,
                stage=args.stage,
                seed=seed,
                warmup=args.bench_warmup,
                iters_b1=args.bench_iters_b1,
                iters_b32=args.bench_iters_b32,
            )

        del clf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (out_dir / f"shard_{args.stage}_manifest.json").write_text(
        json.dumps({"stage": args.stage, "seeds": seeds, "n_completed": len(shard_runs)}, indent=2),
        encoding="utf-8",
    )
    print(f"[complete] Finished {len(shard_runs)} seed(s) for stage={args.stage}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
