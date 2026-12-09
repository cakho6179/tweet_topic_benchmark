"""Aggregate pulled Kaggle multi-seed S0/S4 outputs, 5-seed ensemble, and ONNX benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from sklearn.metrics import f1_score
from tweet_topic.data.taxonomy import NUM_CLASSES
from tweet_topic.evaluation.calibration import apply_prior_debias, expected_calibration_error, fit_prior_debias, probs_to_logits
from tweet_topic.evaluation.metrics import compute_metrics
from tweet_topic.evaluation.selective import coverage_curve

TAIL7_INDICES = [0, 4, 5, 8, 10, 17, 18]
METRIC_KEYS = [
    "macro_f1",
    "micro_f1",
    "tail7_f1",
    "exact_match_pct",
    "micro_ece",
    "fp",
    "fn",
    "total_errors",
]


def _summarize(values: List[float], digits: int = 2) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    ci95 = float(stats.t.ppf(0.975, df=n - 1) * std / np.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, digits),
        "std": round(std, digits),
        "ci95": round(ci95, digits),
        "min": round(float(arr.min()), digits),
        "max": round(float(arr.max()), digits),
    }


def _eval_probs(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    y_pred = (probs >= 0.5).astype(int)
    m = compute_metrics(y_true, y_pred)
    per_cls = f1_score(y_true, y_pred, average=None, zero_division=0)
    ece = expected_calibration_error(y_true, probs)
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return {
        "macro_f1": round(m["macro_f1"] * 100.0, 2),
        "micro_f1": round(m["micro_f1"] * 100.0, 2),
        "tail7_f1": round(float(per_cls[TAIL7_INDICES].mean()) * 100.0, 2),
        "exact_match_pct": round(m["exact_match_ratio"] * 100.0, 2),
        "micro_ece": round(float(ece["micro_ece"]), 4),
        "fp": fp,
        "fn": fn,
        "total_errors": fp + fn,
    }


def _load_parquet_probs(path: Path) -> Dict[str, tuple[np.ndarray, np.ndarray]]:
    df = pd.read_parquet(path)
    p_cols = [f"p_{i}" for i in range(NUM_CLASSES)]
    y_cols = [f"y_{i}" for i in range(NUM_CLASSES)]
    out = {}
    for split, sub in df.groupby("split", sort=False):
        out[str(split)] = (sub[y_cols].to_numpy(dtype=int), sub[p_cols].to_numpy(dtype=np.float64))
    return out


def _fmt_pm(stat: Dict[str, float], digits: int = 2, suffix: str = "") -> str:
    return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}{suffix}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", default="results/multiseed/raw", help="Folder containing pulled Kaggle kernel outputs")
    parser.add_argument("--out-dir", default="results/multiseed", help="Output folder for aggregated JSON/CSV/Markdown")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries: Dict[str, Dict[int, Dict[str, Any]]] = {"s0": {}, "s4": {}}
    for p in sorted(in_dir.rglob("*_seed*_summary.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        st = rec["stage"]
        if st in summaries:
            summaries[st][int(rec["seed"])] = rec

    s0_seeds = sorted(summaries["s0"])
    s4_seeds = sorted(summaries["s4"])
    if not s0_seeds and not s4_seeds:
        raise SystemExit(f"No *_seed*_summary.json files found under {in_dir}")

    groups = [
        ("S0 (Baseline, raw)", "s0", "raw_metrics"),
        ("S4a (EMA, raw)", "s4", "raw_metrics"),
        ("S4 (EMA + De-bias)", "s4", "debiased_metrics"),
    ]
    splits = ["validation_2020", "test_2020", "test_2021"]

    agg: Dict[str, Any] = {"seeds": {"s0": s0_seeds, "s4": s4_seeds}, "groups": {}}
    csv_rows = []
    for label, stage, field in groups:
        seed_map = summaries[stage]
        if not seed_map:
            continue
        agg["groups"][label] = {}
        for split in splits:
            stats_map = {}
            for k in METRIC_KEYS:
                digits = 4 if "ece" in k else (1 if k in ("fp", "fn", "total_errors") else 2)
                vals = [float(seed_map[s][field][split][k]) for s in sorted(seed_map)]
                stats_map[k] = _summarize(vals, digits=digits)
            if field == "debiased_metrics":
                betas = [float(seed_map[s]["beta_star"]) for s in sorted(seed_map)]
                stats_map["beta_star"] = _summarize(betas, digits=4)
            agg["groups"][label][split] = stats_map
            csv_rows.append(
                {
                    "group": label,
                    "split": split,
                    "n_seeds": len(seed_map),
                    **{f"{k}_mean": stats_map[k]["mean"] for k in METRIC_KEYS},
                    **{f"{k}_std": stats_map[k]["std"] for k in METRIC_KEYS},
                }
            )

    # Paired significance test (S4 vs S0 on matched seeds)
    matched = sorted(set(s0_seeds) & set(s4_seeds))
    paired: Dict[str, Any] = {"matched_seeds": matched, "test_2021": {}}
    if len(matched) >= 2:
        for k in ["macro_f1", "micro_f1", "tail7_f1", "exact_match_pct", "micro_ece"]:
            a = np.array([summaries["s4"][s]["debiased_metrics"]["test_2021"][k] for s in matched], dtype=np.float64)
            b = np.array([summaries["s0"][s]["raw_metrics"]["test_2021"][k] for s in matched], dtype=np.float64)
            diff = a - b
            t_stat, p_val = stats.ttest_rel(a, b)
            d_cohen = float(diff.mean() / max(1e-12, diff.std(ddof=1)))
            paired["test_2021"][k] = {
                "mean_diff": round(float(diff.mean()), 4),
                "std_diff": round(float(diff.std(ddof=1)), 4),
                "t_stat": round(float(t_stat), 4),
                "p_value": float(f"{p_val:.4e}"),
                "cohens_dz": round(d_cohen, 3),
            }
    agg["paired_s4_vs_s0"] = paired

    # Homogeneous multi-seed S4 ensemble (logit-averaged + prob-averaged, beta* refit on val_2020)
    s4_parquets = {}
    for p in sorted(in_dir.rglob("probs_s4_seed*.parquet")):
        seed_num = int(p.stem.split("seed")[-1])
        s4_parquets[seed_num] = _load_parquet_probs(p)

    ensemble: Dict[str, Any] = {}
    if len(s4_parquets) >= 2 and s4_seeds:
        ens_seeds = sorted(s4_parquets)
        log_w = np.asarray(summaries["s4"][s4_seeds[0]]["log_pos_weight"], dtype=np.float64)
        y_val = s4_parquets[ens_seeds[0]]["validation_2020"][0]
        raw_val_list = [s4_parquets[s]["validation_2020"][1] for s in ens_seeds]

        for mode_name in ("logit_avg", "prob_avg"):
            if mode_name == "logit_avg":
                z_val = np.mean([probs_to_logits(p) for p in raw_val_list], axis=0)
            else:
                z_val = probs_to_logits(np.mean(raw_val_list, axis=0))
            beta_ens = float(fit_prior_debias(z_val, y_val, log_w, bounds=(0.0, 1.2)))
            mode_out: Dict[str, Any] = {"seeds": ens_seeds, "beta_star": round(beta_ens, 4)}
            for sp in splits:
                y_sp = s4_parquets[ens_seeds[0]][sp][0]
                p_list = [s4_parquets[s][sp][1] for s in ens_seeds]
                z_sp = np.mean([probs_to_logits(p) for p in p_list], axis=0) if mode_name == "logit_avg" else probs_to_logits(np.mean(p_list, axis=0))
                p_deb = apply_prior_debias(z_sp, log_w, beta_ens)
                mode_out[sp] = _eval_probs(y_sp, p_deb)
                if sp == "test_2021":
                    mode_out["test_2021_selective"] = coverage_curve(y_sp, p_deb, 0.5, mode="margin", coverages=[1.0, 0.9, 0.8, 0.7])
            ensemble[mode_name] = mode_out
    agg["s4_ensemble"] = ensemble

    # Optional ONNX report
    onnx_files = sorted(in_dir.rglob("onnx_benchmark_report.json"))
    onnx_report = None
    if onnx_files:
        onnx_report = json.loads(onnx_files[0].read_text(encoding="utf-8"))
        agg["onnx_benchmark"] = onnx_report

    agg["per_seed"] = {
        stage: [summaries[stage][s] for s in sorted(summaries[stage])]
        for stage in ("s0", "s4")
    }

    (out_dir / "multiseed_summary.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    if csv_rows:
        with open(out_dir / "multiseed_summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    # Render concise Markdown report
    lines = [
        "# Multi-Seed Verification & ONNX Deployment Benchmark",
        "",
        f"- **S0 seeds ({len(s0_seeds)}):** `{s0_seeds}`",
        f"- **S4 seeds ({len(s4_seeds)}):** `{s4_seeds}`",
        "",
        "## 1. `test_2021` Multi-Seed Stability (`@0.5`, Mean ± Std)",
        "",
        "| Model | Macro-F1 | Micro-F1 | Tail-7 F1 | Exact Match | Micro ECE | Total Errors |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label in agg["groups"]:
        g = agg["groups"][label]["test_2021"]
        lines.append(
            f"| **{label}** | {_fmt_pm(g['macro_f1'])} | {_fmt_pm(g['micro_f1'])} | "
            f"{_fmt_pm(g['tail7_f1'])} | {_fmt_pm(g['exact_match_pct'], 2, '%')} | "
            f"{_fmt_pm(g['micro_ece'], 4)} | {_fmt_pm(g['total_errors'], 1)} |"
        )
    if "logit_avg" in ensemble:
        e = ensemble["logit_avg"]["test_2021"]
        n_e = len(ensemble["logit_avg"]["seeds"])
        lines.append(
            f"| **S4 {n_e}-Seed Ensemble (logit avg, β*={ensemble['logit_avg']['beta_star']})** | "
            f"**{e['macro_f1']:.2f}** | **{e['micro_f1']:.2f}** | **{e['tail7_f1']:.2f}** | "
            f"**{e['exact_match_pct']:.2f}%** | **{e['micro_ece']:.4f}** | **{e['total_errors']}** |"
        )

    if paired["test_2021"]:
        lines += [
            "",
            f"### Paired Two-Sided t-Test (`S4 − S0`, n={len(matched)} matched seeds)",
            "",
            "| Metric | Mean Δ ± Std | t-stat | p-value | Cohen's d_z |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for k, v in paired["test_2021"].items():
            lines.append(f"| `{k}` | {v['mean_diff']:+.4f} ± {v['std_diff']:.4f} | {v['t_stat']:.3f} | `{v['p_value']:.4e}` | {v['cohens_dz']:.2f} |")

    if onnx_report:
        sz = onnx_report["sizes"]
        q = onnx_report["quality"]["test_2021"]
        lb1 = onnx_report["latency"]["batch_1"]
        lb32 = onnx_report["latency"]["batch_32"]
        fid = onnx_report["fidelity"]["test_2021"]
        lines += [
            "",
            f"## 2. ONNX FP32 vs Dynamic INT8 Benchmark (`{onnx_report['stage']}` seed `{onnx_report['seed']}`, `test_2021`, `max_len=128`)",
            "",
            "| Runtime | Size (MB) | Macro-F1 | Micro-F1 | Tail-7 F1 | Micro ECE | CPU b=1 Mean (ms/tw) | CPU b=1 p95 (ms/tw) | CPU b=32 (tw/s) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| PyTorch FP32 | — | {q['pytorch_fp32']['macro_f1']:.2f} | {q['pytorch_fp32']['micro_f1']:.2f} | {q['pytorch_fp32']['tail7_f1']:.2f} | {q['pytorch_fp32']['micro_ece']:.4f} | {lb1['pytorch_fp32_mt']['mean_ms_per_tweet']:.2f} | {lb1['pytorch_fp32_mt']['p95_ms_per_tweet']:.2f} | {lb32['pytorch_fp32_mt']['throughput_tweets_per_sec']:.1f} |",
            f"| ONNX Runtime FP32 | {sz['onnx_fp32_mb']:.1f} | {q['onnx_fp32']['macro_f1']:.2f} | {q['onnx_fp32']['micro_f1']:.2f} | {q['onnx_fp32']['tail7_f1']:.2f} | {q['onnx_fp32']['micro_ece']:.4f} | {lb1['onnx_fp32_mt']['mean_ms_per_tweet']:.2f} | {lb1['onnx_fp32_mt']['p95_ms_per_tweet']:.2f} | {lb32['onnx_fp32_mt']['throughput_tweets_per_sec']:.1f} |",
            f"| ONNX Runtime INT8 | **{sz['onnx_int8_mb']:.1f}** (−{sz['size_reduction_pct']:.1f}%) | {q['onnx_int8']['macro_f1']:.2f} | {q['onnx_int8']['micro_f1']:.2f} | {q['onnx_int8']['tail7_f1']:.2f} | {q['onnx_int8']['micro_ece']:.4f} | **{lb1['onnx_int8_mt']['mean_ms_per_tweet']:.2f}** | **{lb1['onnx_int8_mt']['p95_ms_per_tweet']:.2f}** | **{lb32['onnx_int8_mt']['throughput_tweets_per_sec']:.1f}** |",
            "",
            f"- **Numerical fidelity (`test_2021`):** FP32 vs PyTorch max `|Δlogit|` = `{fid['fp32_vs_pt_max_abs_logit']}`; INT8 vs FP32 mean `|Δlogit|` = `{fid['int8_vs_fp32_mean_abs_logit']}`, label flip rate = `{fid['int8_vs_fp32_label_flip_rate_pct']}%`.",
            f"- **CPU speedup (`{onnx_report['latency']['cpu_threads_mt']}` threads, `b=1`):** `{lb1['speedup_int8_vs_pytorch_fp32_mt']}×` vs PyTorch FP32, `{lb1['speedup_int8_vs_onnx_fp32_mt']}×` vs ONNX FP32.",
        ]

    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote aggregated results to {out_dir}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
