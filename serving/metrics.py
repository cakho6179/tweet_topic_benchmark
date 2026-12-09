"""Thread-safe Prometheus text-format metrics for inference and selective routing."""

from __future__ import annotations

import threading
from typing import Dict, List, Optional, Tuple

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
_LATENCY_BUCKETS_MS: Tuple[float, ...] = (1.0, 2.5, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 200.0, 500.0, 1000.0)


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class ServiceMetrics:
    """In-process registry emitting valid Prometheus 0.0.4 exposition output."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ready = 0
        self._defer_threshold = 0.0
        self._requests: Dict[Tuple[str, str], int] = {}
        self._routes: Dict[str, int] = {"auto": 0, "defer_to_llm": 0}
        self._labels: Dict[str, int] = {}
        self._bucket_counts: List[int] = [0] * (len(_LATENCY_BUCKETS_MS) + 1)
        self._latency_sum_ms: float = 0.0
        self._latency_count: int = 0
        self._margin_sum: float = 0.0
        self._margin_count: int = 0

    def set_model_state(self, ready: bool, defer_threshold: Optional[float] = None) -> None:
        with self._lock:
            self._ready = 1 if ready else 0
            if defer_threshold is not None:
                self._defer_threshold = float(defer_threshold)

    def observe_batch(self, endpoint: str, status: str, latency_ms: float, predictions: List[dict]) -> None:
        with self._lock:
            key = (endpoint, status)
            self._requests[key] = self._requests.get(key, 0) + 1
            self._latency_sum_ms += float(latency_ms)
            self._latency_count += 1
            for i, bound in enumerate(_LATENCY_BUCKETS_MS):
                if latency_ms <= bound:
                    self._bucket_counts[i] += 1
            self._bucket_counts[-1] += 1
            for pred in predictions:
                route = pred["route"]
                self._routes[route] = self._routes.get(route, 0) + 1
                self._margin_sum += float(pred["min_margin"])
                self._margin_count += 1
                for lbl in pred["labels"]:
                    self._labels[lbl] = self._labels.get(lbl, 0) + 1

    def observe_error(self, endpoint: str, status: str) -> None:
        with self._lock:
            key = (endpoint, status)
            self._requests[key] = self._requests.get(key, 0) + 1

    def render(self) -> str:
        with self._lock:
            lines = [
                "# HELP tweet_topic_model_ready Whether the ONNX topic classifier artifact is loaded (1=ready, 0=not ready).",
                "# TYPE tweet_topic_model_ready gauge",
                f"tweet_topic_model_ready {self._ready}",
                "# HELP tweet_topic_defer_uncertainty_threshold Margin-uncertainty cutoff above which tweets route to defer_to_llm.",
                "# TYPE tweet_topic_defer_uncertainty_threshold gauge",
                f"tweet_topic_defer_uncertainty_threshold {self._defer_threshold:.6f}",
                "# HELP tweet_topic_requests_total Total inference HTTP requests by endpoint and status.",
                "# TYPE tweet_topic_requests_total counter",
            ]
            for (ep, st), cnt in sorted(self._requests.items()):
                lines.append(f'tweet_topic_requests_total{{endpoint="{_escape_label(ep)}",status="{_escape_label(st)}"}} {cnt}')

            lines += [
                "# HELP tweet_topic_predictions_total Total scored tweets by selective routing decision.",
                "# TYPE tweet_topic_predictions_total counter",
            ]
            for route, cnt in sorted(self._routes.items()):
                lines.append(f'tweet_topic_predictions_total{{route="{_escape_label(route)}"}} {cnt}')

            lines += [
                "# HELP tweet_topic_label_predictions_total Total positive topic emissions by taxonomy class.",
                "# TYPE tweet_topic_label_predictions_total counter",
            ]
            for lbl, cnt in sorted(self._labels.items()):
                lines.append(f'tweet_topic_label_predictions_total{{label="{_escape_label(lbl)}"}} {cnt}')

            lines += [
                "# HELP tweet_topic_inference_latency_ms Inference request wall-clock latency in milliseconds.",
                "# TYPE tweet_topic_inference_latency_ms histogram",
            ]
            for i, bound in enumerate(_LATENCY_BUCKETS_MS):
                lines.append(f'tweet_topic_inference_latency_ms_bucket{{le="{bound:g}"}} {self._bucket_counts[i]}')
            lines.append(f'tweet_topic_inference_latency_ms_bucket{{le="+Inf"}} {self._bucket_counts[-1]}')
            lines.append(f"tweet_topic_inference_latency_ms_sum {self._latency_sum_ms:.4f}")
            lines.append(f"tweet_topic_inference_latency_ms_count {self._latency_count}")

            lines += [
                "# HELP tweet_topic_min_margin_sum Cumulative normalized minimum decision margin across scored tweets.",
                "# TYPE tweet_topic_min_margin_sum counter",
                f"tweet_topic_min_margin_sum {self._margin_sum:.6f}",
                "# HELP tweet_topic_min_margin_count Total tweets included in tweet_topic_min_margin_sum.",
                "# TYPE tweet_topic_min_margin_count counter",
                f"tweet_topic_min_margin_count {self._margin_count}",
            ]
            return "\n".join(lines) + "\n"
