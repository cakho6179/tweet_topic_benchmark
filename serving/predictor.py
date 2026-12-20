"""ONNX Runtime backend and calibrated margin-deferral predictor (no PyTorch runtime dependency)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

import numpy as np

from tweet_topic.core.registry import get_preprocessor
from tweet_topic.data.taxonomy import TOPIC_CLASSES


class LogitBackend(Protocol):
    """Minimal contract returning raw logits of shape [batch_size, num_classes]."""

    provider: str

    def predict_logits(self, texts: Sequence[str]) -> np.ndarray: ...


def sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(logits, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def calibrate_logits(
    logits: np.ndarray,
    beta_star: Optional[float],
    log_pos_weight: Optional[np.ndarray],
) -> np.ndarray:
    """Applies closed-form ValNLL Bayes prior logit de-biasing: sigmoid(z - beta* * log(w_c))."""
    z = np.asarray(logits, dtype=np.float64)
    if beta_star is not None and log_pos_weight is not None:
        z = z - float(beta_star) * np.asarray(log_pos_weight, dtype=np.float64).reshape(1, -1)
    return sigmoid(z)


def compute_min_margin(probs: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Normalized minimum distance to decision threshold in [0, 1]; uncertainty = 1 - min_margin."""
    p = np.asarray(probs, dtype=np.float64)
    tau = float(threshold)
    span = max(tau, 1.0 - tau)
    margins = np.abs(p - tau) / span
    return np.clip(margins.min(axis=1), 0.0, 1.0)


class OnnxTopicBackend:
    """Runs padded WordPiece tokenization and ONNX Runtime forward passes on CPU."""

    def __init__(
        self,
        model_path: Path,
        tokenizer: Any,
        max_length: int = 128,
        intra_op_threads: int = 0,
    ) -> None:
        import onnxruntime as ort

        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        opts = ort.SessionOptions()
        if intra_op_threads > 0:
            opts.intra_op_num_threads = int(intra_op_threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.provider = self.session.get_providers()[0] if self.session.get_providers() else "CPUExecutionProvider"
        self.input_names = {inp.name for inp in self.session.get_inputs()}
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def predict_logits(self, texts: Sequence[str]) -> np.ndarray:
        enc = self.tokenizer(
            [str(t) for t in texts],
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="np",
        )
        feed = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        if "token_type_ids" in self.input_names and "token_type_ids" in enc:
            feed["token_type_ids"] = enc["token_type_ids"].astype(np.int64)
        logits = self.session.run(["logits"], feed)[0]
        return np.asarray(logits, dtype=np.float64)


class SelectiveTopicPredictor:
    """Preprocesses tweets, scores de-biased multi-label probabilities, and routes ambiguous inputs."""

    def __init__(
        self,
        backend: LogitBackend,
        *,
        labels: Sequence[str] = TOPIC_CLASSES,
        threshold: float = 0.5,
        beta_star: Optional[float] = None,
        log_pos_weight: Optional[Sequence[float]] = None,
        defer_uncertainty_threshold: float = 0.85,
        preprocessor_name: Optional[str] = "tweet_error_fix_cleaner",
        model_id: str = "s4_seed42",
        precision: str = "fp32",
        max_length: int = 128,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.backend = backend
        self.labels = list(labels)
        self.threshold = float(threshold)
        self.beta_star = None if beta_star is None else float(beta_star)
        self.log_pos_weight = (
            None if log_pos_weight is None else np.asarray(log_pos_weight, dtype=np.float64)
        )
        if self.log_pos_weight is not None and len(self.log_pos_weight) != len(self.labels):
            raise ValueError(
                f"log_pos_weight length ({len(self.log_pos_weight)}) does not match labels ({len(self.labels)})"
            )
        self.defer_uncertainty_threshold = float(defer_uncertainty_threshold)
        self.preprocessor_name = preprocessor_name
        self._transform: Optional[Callable[[List[str]], List[str]]] = (
            get_preprocessor(preprocessor_name)().transform if preprocessor_name else None
        )
        self.model_id = model_id
        self.precision = precision
        self.max_length = int(max_length)
        self.metadata = dict(metadata or {})

    @classmethod
    def from_artifact_dir(
        cls,
        artifact_dir: Path | str,
        *,
        precision: str = "fp32",
        defer_threshold_override: Optional[float] = None,
        intra_op_threads: int = 0,
    ) -> SelectiveTopicPredictor:
        from transformers import AutoTokenizer

        root = Path(artifact_dir)
        meta_path = root / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing artifact metadata: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        prec = precision.lower().strip()
        files = meta.get("files", {})
        if prec not in ("int8", "fp32"):
            raise ValueError(f"Unsupported precision '{precision}'. Choose 'int8' or 'fp32'.")
        model_file = root / files.get(prec, f"model_{prec}.onnx")
        tok_dir = root / files.get("tokenizer_dir", "tokenizer")
        tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))

        max_len = int(meta.get("max_length", 128))
        backend = OnnxTopicBackend(model_file, tokenizer, max_length=max_len, intra_op_threads=intra_op_threads)
        sel = meta.get("selective", {})
        default_defer = sel.get(f"defer_uncertainty_threshold_{prec}")
        if default_defer is None:
            default_defer = sel.get("defer_uncertainty_threshold_fp32", 0.85)
        defer_thr = float(default_defer) if defer_threshold_override is None else float(defer_threshold_override)

        return cls(
            backend=backend,
            labels=meta.get("labels", TOPIC_CLASSES),
            threshold=float(meta.get("threshold", 0.5)),
            beta_star=meta.get("beta_star"),
            log_pos_weight=meta.get("log_pos_weight"),
            defer_uncertainty_threshold=defer_thr,
            preprocessor_name=meta.get("preprocessor", "tweet_error_fix_cleaner"),
            model_id=str(meta.get("model_id", root.name)),
            precision=prec,
            max_length=max_len,
            metadata=meta,
        )

    def predict_batch(self, texts: Sequence[str], *, return_all_scores: bool = True) -> tuple[List[Dict[str, Any]], float]:
        t0 = time.perf_counter()
        raw_list = [str(t) for t in texts]
        cleaned = self._transform(raw_list) if self._transform is not None else raw_list
        logits = self.backend.predict_logits(cleaned)
        if logits.ndim != 2 or logits.shape[1] != len(self.labels):
            raise RuntimeError(f"Expected logits shape [B, {len(self.labels)}], got {tuple(logits.shape)}")

        probs = calibrate_logits(logits, self.beta_star, self.log_pos_weight)
        margins = compute_min_margin(probs, threshold=self.threshold)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = round(batch_ms / max(1, len(raw_list)), 4)

        results: List[Dict[str, Any]] = []
        for idx in range(len(raw_list)):
            row_p = probs[idx]
            order = np.argsort(-row_p, kind="stable")
            active_labels = [self.labels[i] for i in order if row_p[i] >= self.threshold]
            top_label = self.labels[int(order[0])]
            if return_all_scores:
                score_indices = order
            else:
                score_indices = [i for i in order if row_p[i] >= self.threshold] or list(order[:3])
            score_map = {self.labels[int(i)]: round(float(row_p[int(i)]), 4) for i in score_indices}
            min_margin = round(float(margins[idx]), 4)
            uncertainty = round(float(1.0 - margins[idx]), 4)
            route = "defer_to_llm" if float(1.0 - margins[idx]) > self.defer_uncertainty_threshold else "auto"
            results.append(
                {
                    "labels": active_labels,
                    "calibrated_probs": score_map,
                    "top_label": top_label,
                    "min_margin": min_margin,
                    "uncertainty": uncertainty,
                    "route": route,
                    "cleaned_text": cleaned[idx],
                    "latency_ms": per_item_ms,
                }
            )
        return results, round(batch_ms, 4)

    def info(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "precision": self.precision,
            "provider": self.backend.provider,
            "max_length": self.max_length,
            "preprocessor": self.preprocessor_name,
            "threshold": self.threshold,
            "beta_star": self.beta_star,
            "defer_uncertainty_threshold": self.defer_uncertainty_threshold,
            "min_margin_cutoff": round(1.0 - self.defer_uncertainty_threshold, 6),
            "num_labels": len(self.labels),
            "labels": self.labels,
            "sizes_mb": self.metadata.get("sizes_mb"),
        }
