"""Kaggle CPU post-training dynamic INT8 quantization root-cause ablation (v2).

Fixes read-only /kaggle/input/ path issue by staging FP32 inside /kaggle/tmp/,
isolates MatMulConstBOnly + head/pool exclusion via a fast 64-tweet fidelity probe,
and runs full validation_2020 + test_2021 + latency evaluation on the best candidate.
"""

from __future__ import annotations

import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_REPO_URL = "https://github.com/cakho6179/tweet_topic_benchmark.git"
TAIL7_INDICES = [0, 4, 5, 8, 10, 17, 18]


def _ensure_pkgs() -> None:
    missing = [pkg for pkg in ("onnx", "onnxruntime") if __import__("importlib").util.find_spec(pkg) is None]
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def _ensure_repo(repo_dir: Path, rev: str = "096319e") -> Path:
    if (repo_dir / "tweet_topic").is_dir():
        return repo_dir
    for attempt in range(1, 4):
        if repo_dir.exists():
            shutil.rmtree(repo_dir, ignore_errors=True)
        r = subprocess.run(["git", "clone", DEFAULT_REPO_URL, str(repo_dir)], capture_output=True, text=True)
        if r.returncode == 0:
            subprocess.check_call(["git", "checkout", rev], cwd=str(repo_dir))
            return repo_dir
        time.sleep(2 * attempt)
    raise RuntimeError("Failed to clone tweet_topic_benchmark")


def _find_input_file(filename: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{filename}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input/")
    return Path(hits[0])


def _eval_split(y_true, probs) -> Dict[str, Any]:
    import numpy as np
    from sklearn.metrics import f1_score
    from tweet_topic.evaluation.calibration import expected_calibration_error
    from tweet_topic.evaluation.metrics import compute_metrics

    y_t = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    y_p = (p >= 0.5).astype(int)
    m = compute_metrics(y_t, y_p)
    per_cls = f1_score(y_t, y_p, average=None, zero_division=0)
    ece = expected_calibration_error(y_t, p)
    fp = int(((y_p == 1) & (y_t == 0)).sum())
    fn = int(((y_p == 0) & (y_t == 1)).sum())
    return {
        "macro_f1": round(float(m["macro_f1"]) * 100.0, 2),
        "micro_f1": round(float(m["micro_f1"]) * 100.0, 2),
        "tail7_f1": round(float(per_cls[TAIL7_INDICES].mean()) * 100.0, 2),
        "exact_match_pct": round(float(m["exact_match_ratio"]) * 100.0, 2),
        "micro_ece": round(float(ece["micro_ece"]), 4),
        "fp": fp,
        "fn": fn,
        "total_errors": fp + fn,
    }


def _latency_stats(times_sec: List[float], batch_size: int) -> Dict[str, float]:
    import numpy as np

    ms_b = np.asarray(times_sec, dtype=np.float64) * 1000.0
    ms_t = ms_b / float(batch_size)
    return {
        "batch_size": batch_size,
        "p50_ms_per_tweet": round(float(np.percentile(ms_t, 50)), 2),
        "p95_ms_per_tweet": round(float(np.percentile(ms_t, 95)), 2),
        "mean_ms_per_tweet": round(float(ms_t.mean()), 2),
        "throughput_tweets_per_sec": round(float(1000.0 / max(1e-9, ms_t.mean())), 1),
    }


def main() -> int:
    if os.name != "posix":
        raise RuntimeError("Run on Kaggle Linux runtime.")

    _ensure_pkgs()
    repo_dir = _ensure_repo(Path("/tmp/tweet_topic_benchmark"))
    sys.path.insert(0, str(repo_dir))

    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoTokenizer
    from tweet_topic.core.registry import get_preprocessor
    from tweet_topic.data.dataset import TweetTopicDataModule
    from tweet_topic.evaluation.calibration import apply_prior_debias
    from tweet_topic.evaluation.selective import uncertainty_scores

    out_dir = Path("/kaggle/working")
    tmp_dir = Path("/kaggle/tmp/quant")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    fp32_in = _find_input_file("model_fp32.onnx")
    fp32_local = tmp_dir / "model_fp32.onnx"
    shutil.copy2(fp32_in, fp32_local)

    meta = json.loads(_find_input_file("metadata.json").read_text(encoding="utf-8"))
    tok_src = _find_input_file("tokenizer.json").parent
    prev_report = json.loads(_find_input_file("onnx_benchmark_report.json").read_text(encoding="utf-8"))

    # Inspect MatMul/Gemm graph nodes
    model_proto = onnx.load(str(fp32_local), load_external_data=False)
    init_names = {init.name for init in model_proto.graph.initializer}
    mm_nodes = [n for n in model_proto.graph.node if n.op_type in ("MatMul", "Gemm")]
    head_pool = [n.name for n in mm_nodes if any(k in n.name.lower() for k in ("pool", "head", "classifier", "/fc"))]
    act_mm = [n.name for n in mm_nodes if n.op_type == "MatMul" and not any(inp in init_names for inp in n.input)]
    attn_mm = [n.name for n in mm_nodes if "attention" in n.name.lower()]
    layer11_mm = [n.name for n in mm_nodes if "layer.11" in n.name.lower() or "layer/11" in n.name.lower()]
    print(f"[graph] total={len(mm_nodes)} head_pool={head_pool} act_mm={len(act_mm)} attn_mm={len(attn_mm)}", flush=True)

    # Disable internal shape-inference file emit where needed via writable fp32_local
    tokenizer = AutoTokenizer.from_pretrained(str(tok_src))
    max_len = int(meta.get("max_length", 128))
    beta_star = float(meta["beta_star"])
    log_w = np.asarray(meta["log_pos_weight"], dtype=np.float64)

    dm = TweetTopicDataModule().setup()
    val_texts, y_val = dm.get_val_data()
    t21_texts, y_t21, _ = dm.get_test_splits()["test_2021"]
    prep = get_preprocessor(meta["preprocessor"])()
    val_texts = prep.transform(val_texts)
    t21_texts = prep.transform(t21_texts)

    def _encode(texts: List[str]) -> Dict[str, np.ndarray]:
        enc = tokenizer(texts, truncation=True, padding="max_length", max_length=max_len, return_tensors="np")
        return {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}

    enc_probe = _encode(t21_texts[:64])
    enc_b1 = _encode(t21_texts[:1])
    enc_b32 = _encode(t21_texts[:32])
    cpu_threads = max(1, os.cpu_count() or 4)

    def _make_sess(path: Path) -> ort.InferenceSession:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = cpu_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])

    def _infer(sess: ort.InferenceSession, enc: Dict[str, np.ndarray], bs: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(enc["input_ids"]), bs):
            out.append(sess.run(["logits"], {"input_ids": enc["input_ids"][i:i+bs], "attention_mask": enc["attention_mask"][i:i+bs]})[0])
        return np.vstack(out).astype(np.float64)

    def _bench(sess: ort.InferenceSession, feed: Dict[str, np.ndarray], warm: int, iters: int) -> Dict[str, float]:
        for _ in range(warm):
            sess.run(["logits"], feed)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            sess.run(["logits"], feed)
            ts.append(time.perf_counter() - t0)
        return _latency_stats(ts, len(feed["input_ids"]))

    fp32_mb = round(fp32_local.stat().st_size / (1024 ** 2), 2)
    sess_ref = _make_sess(fp32_local)
    z_ref_p = _infer(sess_ref, enc_probe)
    p_ref_p = (apply_prior_debias(z_ref_p, log_w, beta_star) >= 0.5).astype(int)

    # Also test quantizing weight matrices directly per-layer via weight_type & MatMulConstBOnly
    # plus QInt8/QUInt8 with ActivationSymmetric and MatMul-excluding-attention (FFN only)
    candidates = [
        ("int8_quint8_constb_no_head", dict(weight_type=QuantType.QUInt8, per_channel=True, reduce_range=True, op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=sorted(set(head_pool + act_mm)), extra_options={"MatMulConstBOnly": True})),
        ("int8_quint8_constb_pt_no_head", dict(weight_type=QuantType.QUInt8, per_channel=False, reduce_range=True, op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=sorted(set(head_pool + act_mm)), extra_options={"MatMulConstBOnly": True})),
        ("int8_qint8_constb_no_head", dict(weight_type=QuantType.QInt8, per_channel=True, reduce_range=True, op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=sorted(set(head_pool + act_mm)), extra_options={"MatMulConstBOnly": True})),
        ("int8_qint8_constb_sym_no_head", dict(weight_type=QuantType.QInt8, per_channel=True, reduce_range=True, op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=sorted(set(head_pool + act_mm)), extra_options={"MatMulConstBOnly": True, "ActivationSymmetric": True, "WeightSymmetric": True})),
        ("int8_quint8_constb_with_head", dict(weight_type=QuantType.QUInt8, per_channel=True, reduce_range=True, op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=sorted(set(act_mm)), extra_options={"MatMulConstBOnly": True})),
        ("int8_quint8_ffn_only", dict(weight_type=QuantType.QUInt8, per_channel=True, reduce_range=True, op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=sorted(set(head_pool + attn_mm + act_mm)), extra_options={"MatMulConstBOnly": True})),
        ("int8_qint8_ffn_only", dict(weight_type=QuantType.QInt8, per_channel=True, reduce_range=True, op_types_to_quantize=["MatMul", "Gemm"], nodes_to_exclude=sorted(set(head_pool + attn_mm + act_mm + layer11_mm)), extra_options={"MatMulConstBOnly": True})),
    ]

    # Phase 1: fast 64-tweet fidelity probe across all 7 candidates
    probes: List[Dict[str, Any]] = []
    qpaths: Dict[str, Path] = {}
    for name, qkwargs in candidates:
        qpath = tmp_dir / f"{name}.onnx"
        try:
            quantize_dynamic(model_input=str(fp32_local), model_output=str(qpath), **qkwargs)
            sess = _make_sess(qpath)
            zq = _infer(sess, enc_probe)
            diff = zq - z_ref_p
            pq = (apply_prior_debias(zq, log_w, beta_star) >= 0.5).astype(int)
            mad = float(np.abs(diff).mean())
            maxd = float(np.abs(diff).max())
            shift = float(diff.mean())
            flip = float((pq != p_ref_p).mean() * 100.0)
            sz = round(qpath.stat().st_size / (1024 ** 2), 2)
            row = {
                "name": name,
                "size_mb": sz,
                "size_reduction_pct": round((1.0 - sz / fp32_mb) * 100.0, 1),
                "probe64_mean_signed_shift": round(shift, 4),
                "probe64_mean_abs_logit_diff": round(mad, 4),
                "probe64_max_abs_logit_diff": round(maxd, 4),
                "probe64_label_flip_pct": round(flip, 2),
                "probe_status": "OK",
            }
            probes.append(row)
            qpaths[name] = qpath
            print(f"[probe] {name:34s} | {sz:5.1f} MB | mad={mad:.4f} max={maxd:.4f} shift={shift:+.4f} flip={flip:.2f}%", flush=True)
            del sess
        except Exception as exc:
            print(f"[probe-err] {name}: {exc}", flush=True)
            probes.append({"name": name, "error": str(exc), "probe_status": "ERROR"})

    # Also test ORT 4-bit / 8-bit MatMulNBitsQuantizer weight-only quantization if available
    try:
        from onnxruntime.quantization import matmul_nbits_quantizer

        qpath = tmp_dir / "int8_weight_only_default.onnx"
        quant = matmul_nbits_quantizer.MatMulNBitsQuantizer(str(fp32_local), bits=8, block_size=32, is_symmetric=True, nodes_to_exclude=head_pool)
        quant.process()
        quant.model.save_model_to_file(str(qpath), use_external_data_format=False)
        sess = _make_sess(qpath)
        zq = _infer(sess, enc_probe)
        diff = zq - z_ref_p
        pq = (apply_prior_debias(zq, log_w, beta_star) >= 0.5).astype(int)
        sz = round(qpath.stat().st_size / (1024 ** 2), 2)
        row = {
            "name": "int8_weight_only_block32",
            "size_mb": sz,
            "size_reduction_pct": round((1.0 - sz / fp32_mb) * 100.0, 1),
            "probe64_mean_signed_shift": round(float(diff.mean()), 4),
            "probe64_mean_abs_logit_diff": round(float(np.abs(diff).mean()), 4),
            "probe64_max_abs_logit_diff": round(float(np.abs(diff).max()), 4),
            "probe64_label_flip_pct": round(float((pq != p_ref_p).mean() * 100.0), 2),
            "probe_status": "OK",
        }
        probes.append(row)
        qpaths["int8_weight_only_block32"] = qpath
        print(f"[probe] {'int8_weight_only_block32':34s} | {sz:5.1f} MB | mad={row['probe64_mean_abs_logit_diff']:.4f} max={row['probe64_max_abs_logit_diff']:.4f} flip={row['probe64_label_flip_pct']:.2f}%", flush=True)
        del sess
    except Exception as exc:
        print(f"[probe-info] matmul_nbits_quantizer skipped: {exc}", flush=True)

    # Also test excluding embeddings/LayerNorm? Already excluded. Rank OK probes by lowest probe64_mean_abs_logit_diff
    ok_probes = sorted([p for p in probes if p["probe_status"] == "OK"], key=lambda x: x["probe64_mean_abs_logit_diff"])
    winner_name = ok_probes[0]["name"] if ok_probes else None
    full_eval = None
    b1_ref = _bench(sess_ref, enc_b1, 10, 40)
    b32_ref = _bench(sess_ref, enc_b32, 3, 10)

    if winner_name:
        wpath = qpaths[winner_name]
        print(f"\n[full-eval] Running full val_2020 + test_2021 + latency on winner: {winner_name}", flush=True)
        enc_val = _encode(val_texts)
        enc_t21 = _encode(t21_texts)
        sess_w = _make_sess(wpath)
        z_ref_t21 = _infer(sess_ref, enc_t21)
        p_ref_t21 = apply_prior_debias(z_ref_t21, log_w, beta_star)
        m_ref = _eval_split(y_t21, p_ref_t21)

        z_val = _infer(sess_w, enc_val)
        z_t21 = _infer(sess_w, enc_t21)
        p_val = apply_prior_debias(z_val, log_w, beta_star)
        p_t21 = apply_prior_debias(z_t21, log_w, beta_star)
        m_w = _eval_split(y_t21, p_t21)
        diff_t21 = z_t21 - z_ref_t21
        flip_t21 = float(((p_t21 >= 0.5) != (p_ref_t21 >= 0.5)).mean() * 100.0)
        b1_w = _bench(sess_w, enc_b1, 10, 40)
        b32_w = _bench(sess_w, enc_b32, 3, 10)

        delta_ma = round(m_w["macro_f1"] - m_ref["macro_f1"], 2)
        status = "PASS" if delta_ma >= -1.0 else "REJECT"
        full_eval = {
            "name": winner_name,
            "size_mb": ok_probes[0]["size_mb"],
            "size_reduction_pct": ok_probes[0]["size_reduction_pct"],
            "status": status,
            "onnx_fp32_test_2021": m_ref,
            "candidate_test_2021": m_w,
            "delta_macro_f1": delta_ma,
            "delta_micro_f1": round(m_w["micro_f1"] - m_ref["micro_f1"], 2),
            "delta_tail7_f1": round(m_w["tail7_f1"] - m_ref["tail7_f1"], 2),
            "delta_exact_match_pct": round(m_w["exact_match_pct"] - m_ref["exact_match_pct"], 2),
            "delta_micro_ece": round(m_w["micro_ece"] - m_ref["micro_ece"], 4),
            "fidelity_t21": {
                "mean_signed_logit_shift": round(float(diff_t21.mean()), 4),
                "mean_abs_logit_diff": round(float(np.abs(diff_t21).mean()), 4),
                "max_abs_logit_diff": round(float(np.abs(diff_t21).max()), 4),
                "label_flip_rate_pct": round(flip_t21, 3),
            },
            "latency_b1_fp32": b1_ref,
            "latency_b1_int8": b1_w,
            "latency_b32_fp32": b32_ref,
            "latency_b32_int8": b32_w,
            "speedup_b1_vs_onnx_fp32": round(b1_ref["mean_ms_per_tweet"] / max(1e-9, b1_w["mean_ms_per_tweet"]), 2),
            "speedup_b32_vs_onnx_fp32": round(b32_ref["mean_ms_per_tweet"] / max(1e-9, b32_w["mean_ms_per_tweet"]), 2),
        }
        print(
            f"[{status}] {winner_name}: {full_eval['size_mb']} MB (-{full_eval['size_reduction_pct']}%) | "
            f"t21 Ma={m_w['macro_f1']} ({delta_ma:+.2f}) Mi={m_w['micro_f1']} Tail7={m_w['tail7_f1']} EM={m_w['exact_match_pct']}% ECE={m_w['micro_ece']} | "
            f"mad={full_eval['fidelity_t21']['mean_abs_logit_diff']} flip={flip_t21:.3f}% | "
            f"b1 {b1_ref['mean_ms_per_tweet']} -> {b1_w['mean_ms_per_tweet']} ms ({full_eval['speedup_b1_vs_onnx_fp32']}x)",
            flush=True,
        )

        art_dir = out_dir / "artifacts" / "s4_seed42"
        art_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(tok_src, art_dir / "tokenizer", dirs_exist_ok=True)
        shutil.copy2(wpath, art_dir / "model_int8.onnx")
        scores = np.sort(uncertainty_scores(p_val, thresholds=0.5, mode="margin"))
        idx80 = max(0, min(len(scores) - 1, int(round(0.80 * len(scores))) - 1))
        meta["selective"]["defer_uncertainty_threshold_int8"] = round(float(scores[idx80]), 6)
        meta["int8_variant"] = winner_name
        meta["int8_status"] = status
        meta["sizes_mb"]["onnx_int8_mb"] = ok_probes[0]["size_mb"]
        meta["sizes_mb"]["size_reduction_pct"] = ok_probes[0]["size_reduction_pct"]
        (art_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Also save GPU-VM naive QInt8 record inline for single-file reference
    report = {
        "onnxruntime_version": ort.__version__,
        "cpu_model": platform.processor() or platform.machine(),
        "cpu_threads": cpu_threads,
        "fp32_size_mb": fp32_mb,
        "graph_info": {
            "total_matmul_gemm": len(mm_nodes),
            "head_pool_nodes": head_pool,
            "dynamic_act_matmuls": len(act_mm),
            "attention_matmuls": len(attn_mm),
        },
        "naive_qint8_baseline_from_export": {
            "size_mb": prev_report["sizes"]["onnx_int8_mb"],
            "test_2021": prev_report["quality"]["test_2021"]["onnx_int8"],
            "fidelity_t21": prev_report["fidelity"]["test_2021"],
            "latency_b1_gpu_vm_4t": prev_report["latency"]["batch_1"]["onnx_int8_mt"],
            "latency_b1_fp32_gpu_vm_4t": prev_report["latency"]["batch_1"]["onnx_fp32_mt"],
            "latency_b1_pytorch_gpu_vm_4t": prev_report["latency"]["batch_1"]["pytorch_fp32_mt"],
        },
        "probe64_candidates": probes,
        "full_eval_winner": full_eval,
        "recommended_serving_precision": "int8" if (full_eval and full_eval["status"] == "PASS") else "fp32",
    }
    (out_dir / "quantization_ablation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[done] recommended={report['recommended_serving_precision']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
