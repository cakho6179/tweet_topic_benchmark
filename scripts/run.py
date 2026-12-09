"""Unified CLI runner for the extensible tweet_topic benchmark.

Pipeline (every stage after ``model`` is optional and driven by the YAML config):

    data -> [preprocessor] -> model.fit -> val probs -> [temperature scaling] -> thresholds (global | per_class)
         -> test probs -> metrics -> [calibration report] -> [coverage curve] -> [LLM audit of ambiguous tweets]

Probabilities are computed **once per split** and thresholded as arrays. (The previous runner called
``predict_proba`` again inside ``model.predict`` for every split, which tripled the cost for LLM/d1 models.)

Run heavy configs on Kaggle (see ``scripts/build_package_notebooks.py``), not on a local machine.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict
import numpy as np
import yaml

# Add benchmark root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tweet_topic.core.factory import ModelFactory
from tweet_topic.core.registry import get_preprocessor
from tweet_topic.data.dataset import TweetTopicDataModule
from tweet_topic.evaluation.calibration import (
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
    probs_to_logits,
)
from tweet_topic.evaluation.metrics import compute_metrics
from tweet_topic.evaluation.selective import coverage_curve
from tweet_topic.evaluation.thresholding import (
    apply_empty_fallback,
    calibrate_global_threshold,
    calibrate_per_class_thresholds,
    calibrate_shrinkage_thresholds,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("tweet_topic_runner")


def _enforce_kaggle_only_training() -> None:
    """Aborts immediately if scripts/run.py is invoked outside a Kaggle runtime."""
    in_kaggle = os.name == "posix" and bool(
        os.environ.get("KAGGLE_KERNEL_RUN_TYPE")
        or os.environ.get("KAGGLE_URL_BASE")
        or Path("/kaggle/working").exists()
    )
    if not in_kaggle:
        raise RuntimeError(
            "LOCAL TRAINING IS FORBIDDEN! All model training MUST run exclusively on Kaggle."
        )


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def binarize(probs: np.ndarray, thresholds, empty_fallback: bool = False) -> np.ndarray:
    t = np.asarray(thresholds, dtype=float)
    preds = (probs >= (t[None, :] if t.ndim else t)).astype(int)
    if empty_fallback:
        preds = apply_empty_fallback(preds, probs)
    return preds


def main():
    parser = argparse.ArgumentParser(description="TweetTopic Benchmark Runner")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test mode")
    args = parser.parse_args()
    _enforce_kaggle_only_training()

    cfg = load_yaml(args.config)
    exp_name = cfg.get("experiment_name", "experiment")
    out_dir = Path(cfg.get("output_dir", f"./outputs/{exp_name}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg.get("data", {})
    max_train = 64 if args.smoke else data_cfg.get("max_train_samples")
    max_eval = 32 if args.smoke else data_cfg.get("max_eval_samples")

    logger.info("Initializing Data Module: %s...", data_cfg.get("dataset_name", "cardiffnlp/tweet_topic_multi"))
    data_mod = TweetTopicDataModule(
        dataset_name=data_cfg.get("dataset_name", "cardiffnlp/tweet_topic_multi"),
        train_split=data_cfg.get("train_split", "train_2020"),
        val_split=data_cfg.get("val_split", "validation_2020"),
        test_splits=data_cfg.get("test_splits", ["test_2020", "test_2021"]),
        max_train_samples=max_train,
        max_eval_samples=max_eval,
    ).setup()

    train_texts, y_train = data_mod.get_train_data()
    val_texts, y_val = data_mod.get_val_data()
    test_splits_data = data_mod.get_test_splits()

    # Optional text preprocessing (a registered add-on), applied identically to every split.
    prep_name = cfg.get("preprocessor")
    if prep_name:
        prep = get_preprocessor(prep_name)(cfg.get("preprocessor_config"))
        logger.info("Applying preprocessor '%s'.", prep_name)
        train_texts = prep.transform(train_texts)
        val_texts = prep.transform(val_texts)
        test_splits_data = {k: (prep.transform(t), y, ids) for k, (t, y, ids) in test_splits_data.items()}

    model_cfg = cfg.get("model", {})
    model = ModelFactory.create(model_cfg)

    logger.info("Training model '%s'...", model_cfg.get("model_type"))
    model.fit(train_texts, y_train, val_texts, y_val)

    # ---- probabilities: one pass per split --------------------------------------------------------------
    val_probs_raw = model.predict_proba(val_texts)
    split_infer_sec: Dict[str, float] = {}
    test_probs_raw: Dict[str, np.ndarray] = {}
    for name, (texts, _, _) in test_splits_data.items():
        test_probs_raw[name] = model.predict_proba(texts)
        t_inf = getattr(model, "last_infer_sec", None)
        if t_inf is not None:
            split_infer_sec[name] = float(t_inf)

    # ---- optional temperature scaling (fit on validation only) -------------------------------------------
    # Monotone per class => per-class-threshold F1 is unchanged; it improves probability quality (ECE) and
    # helps shared-threshold settings. See tweet_topic/evaluation/calibration.py.
    temp_mode = cfg.get("temperature", "none")  # none | per_class | global
    temperature = None
    val_probs, test_probs = val_probs_raw, dict(test_probs_raw)
    if temp_mode in ("per_class", "global"):
        temperature = fit_temperature(probs_to_logits(val_probs_raw), y_val, per_class=(temp_mode == "per_class"))
        val_probs = apply_temperature(probs_to_logits(val_probs_raw), temperature)
        test_probs = {k: apply_temperature(probs_to_logits(v), temperature) for k, v in test_probs_raw.items()}
        logger.info("Temperature scaling (%s) fitted on validation.", temp_mode)

    # ---- thresholds ------------------------------------------------------------------------------------
    calib_mode = cfg.get("threshold_mode", "global")  # "fixed_05" | "global" | "per_class" | "shrinkage"
    shrinkage_k = float(cfg.get("shrinkage_k", 20.0))
    if calib_mode == "fixed_05":
        thresholds = 0.5
        model.set_thresholds(global_threshold=0.5)
        logger.info("Fixed threshold 0.50 applied.")
    elif calib_mode == "per_class":
        thresholds = calibrate_per_class_thresholds(y_val, val_probs)
        model.set_thresholds(per_class_thresholds=thresholds)
        logger.info("Per-class threshold calibration applied.")
    elif calib_mode == "shrinkage":
        thresholds = calibrate_shrinkage_thresholds(
            y_val,
            val_probs,
            shrinkage_k=shrinkage_k,
            global_criterion=cfg.get("criterion", "micro_f1"),
        )
        model.set_thresholds(per_class_thresholds=thresholds)
        logger.info("Support-regularized shrinkage threshold calibration (k=%.1f) applied.", shrinkage_k)
    else:
        thresholds, _ = calibrate_global_threshold(y_val, val_probs, criterion=cfg.get("criterion", "micro_f1"))
        model.set_thresholds(global_threshold=thresholds)
        logger.info("Optimal global threshold: %.2f", thresholds)

    empty_fallback = bool(cfg.get("empty_fallback", False))
    val_metrics = compute_metrics(y_val, binarize(val_probs, thresholds, empty_fallback=empty_fallback))
    logger.info(
        "Validation -> Micro-F1: %.4f | Macro-F1: %.4f | Exact Match: %.4f",
        val_metrics["micro_f1"],
        val_metrics["macro_f1"],
        val_metrics["exact_match_ratio"],
    )

    # Side-by-side threshold comparison (0.5 vs global vs per-class vs shrinkage) from the same probabilities
    tau_global, _ = calibrate_global_threshold(y_val, val_probs, criterion=cfg.get("criterion", "micro_f1"))
    tau_per_class = calibrate_per_class_thresholds(y_val, val_probs)
    tau_shrinkage = calibrate_shrinkage_thresholds(
        y_val, val_probs, shrinkage_k=shrinkage_k, global_criterion=cfg.get("criterion", "micro_f1")
    )
    threshold_comparison: Dict[str, Any] = {
        "validation": {
            "default_0.5": compute_metrics(y_val, binarize(val_probs, 0.5, empty_fallback=empty_fallback)),
            "global_tuned": compute_metrics(y_val, binarize(val_probs, tau_global, empty_fallback=empty_fallback)),
            "per_class_tuned": compute_metrics(y_val, binarize(val_probs, tau_per_class, empty_fallback=empty_fallback)),
            "shrinkage_tuned": compute_metrics(y_val, binarize(val_probs, tau_shrinkage, empty_fallback=empty_fallback)),
        },
        "tau_global": round(float(tau_global), 4),
        "tau_per_class": np.atleast_1d(tau_per_class).round(4).tolist(),
        "tau_shrinkage": np.atleast_1d(tau_shrinkage).round(4).tolist(),
    }

    # ---- test evaluation -------------------------------------------------------------------------------
    test_results: Dict[str, Any] = {}
    test_preds_dict: Dict[str, Any] = {}
    for s_name, (test_texts, y_test, test_ids) in test_splits_data.items():
        probs = test_probs[s_name]
        preds = binarize(probs, thresholds, empty_fallback=empty_fallback)
        metrics = compute_metrics(y_test, preds)
        test_results[s_name] = metrics
        threshold_comparison[s_name] = {
            "default_0.5": compute_metrics(y_test, binarize(probs, 0.5, empty_fallback=empty_fallback)),
            "global_tuned": compute_metrics(y_test, binarize(probs, tau_global, empty_fallback=empty_fallback)),
            "per_class_tuned": compute_metrics(y_test, binarize(probs, tau_per_class, empty_fallback=empty_fallback)),
            "shrinkage_tuned": compute_metrics(y_test, binarize(probs, tau_shrinkage, empty_fallback=empty_fallback)),
        }
        test_preds_dict[s_name] = {
            "ids": test_ids,
            "y_probs": probs.tolist(),
            "y_probs_raw": test_probs_raw[s_name].tolist(),
            "y_pred": preds.tolist(),
            "y_true": y_test.tolist(),
        }
        logger.info(
            "Test [%s] -> Micro-F1: %.4f | Macro-F1: %.4f | Exact Match: %.4f",
            s_name,
            metrics["micro_f1"],
            metrics["macro_f1"],
            metrics["exact_match_ratio"],
        )

    history = getattr(model, "history", None) or []
    eff: Dict[str, Any] = dict(getattr(model, "efficiency_stats", {}) or {})
    if split_infer_sec:
        eff["split_infer_sec"] = {k: round(v, 4) for k, v in split_infer_sec.items()}
        target_split = "test_2021" if "test_2021" in split_infer_sec else next(iter(split_infer_sec))
        t_inf = split_infer_sec[target_split]
        n_inf = len(test_splits_data[target_split][0])
        eff["infer_split"] = target_split
        eff["test_2021_infer_sec"] = round(t_inf, 4) if "test_2021" in split_infer_sec else round(t_inf, 4)
        eff["infer_ms_per_tweet"] = round((t_inf * 1000.0) / max(1, n_inf), 4)
        eff["infer_tweets_per_sec"] = round(n_inf / max(1e-6, t_inf), 2)
    try:
        import torch

        if torch.cuda.is_available():
            eff["peak_gpu_mem_mb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    except Exception:
        pass

    summary: Dict[str, Any] = {
        "experiment_name": exp_name,
        "config": cfg,
        "best_epoch": getattr(model, "best_epoch", None),
        "validation_metrics": val_metrics,
        "test_metrics": test_results,
        "thresholds": np.atleast_1d(thresholds).round(4).tolist(),
        "threshold_comparison": threshold_comparison,
    }
    if eff:
        summary["efficiency"] = eff
    if history:
        summary["training_history"] = history

    # ---- optional: calibration report ------------------------------------------------------------------
    if cfg.get("calibration_report", temp_mode != "none"):
        calib: Dict[str, Any] = {
            "temperature_mode": temp_mode,
            "temperature": None if temperature is None else np.atleast_1d(temperature).round(4).tolist(),
            "val_raw": expected_calibration_error(y_val, val_probs_raw),
            "val_calibrated": expected_calibration_error(y_val, val_probs),
        }
        for s_name, (_, y_test, _) in test_splits_data.items():
            calib[f"{s_name}_raw"] = expected_calibration_error(y_test, test_probs_raw[s_name])
            calib[f"{s_name}_calibrated"] = expected_calibration_error(y_test, test_probs[s_name])
        summary["calibration"] = calib

    # ---- optional: selective classification (coverage-quality curve) ------------------------------------
    sel_cfg = cfg.get("selective")
    if sel_cfg:
        summary["selective"] = {
            s_name: coverage_curve(
                y_test,
                test_probs[s_name],
                thresholds,
                mode=sel_cfg.get("mode", "margin"),
                coverages=sel_cfg.get("coverages"),
            )
            for s_name, (_, y_test, _) in test_splits_data.items()
        }

    # ---- persist ---------------------------------------------------------------------------------------
    with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if history:
        with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    with open(out_dir / "test_predictions.json", "w", encoding="utf-8") as f:
        json.dump(test_preds_dict, f)

    with open(out_dir / "val_probabilities.json", "w", encoding="utf-8") as f:
        json.dump({"y_probs_raw": val_probs_raw.tolist(), "y_true": y_val.tolist()}, f)

    print("\n" + "=" * 65)
    print(f"BENCHMARK COMPLETE: {exp_name}")
    print("=" * 65)
    print(
        f"Val Micro-F1: {val_metrics['micro_f1']:.4f} (P={val_metrics['micro_precision']:.4f}, R={val_metrics['micro_recall']:.4f}) | "
        f"Macro-F1: {val_metrics['macro_f1']:.4f} (P={val_metrics['macro_precision']:.4f}, R={val_metrics['macro_recall']:.4f}) | "
        f"Exact: {val_metrics['exact_match_ratio']:.4f}"
    )
    for s_name, m in test_results.items():
        print(
            f"[{s_name.upper()}] Micro-F1: {m['micro_f1']:.4f} (P={m['micro_precision']:.4f}, R={m['micro_recall']:.4f}) | "
            f"Macro-F1: {m['macro_f1']:.4f} (P={m['macro_precision']:.4f}, R={m['macro_recall']:.4f}) | "
            f"Exact Match: {m['exact_match_ratio']:.4f}"
        )
    if eff:
        print(
            f"[SPEED] Train={eff.get('total_train_sec')}s ({eff.get('avg_epoch_sec')}s/ep, {eff.get('train_samples_per_sec')} samp/s) | "
            f"Infer={eff.get('infer_ms_per_tweet')} ms/tweet ({eff.get('infer_tweets_per_sec')} tw/s) | "
            f"Peak VRAM={eff.get('peak_gpu_mem_mb')} MB"
        )
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
