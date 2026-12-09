"""FastAPI application exposing selective tweet-topic inference and Prometheus /metrics."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Response

from serving.metrics import PROMETHEUS_CONTENT_TYPE, ServiceMetrics
from serving.predictor import SelectiveTopicPredictor
from serving.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    TopicPrediction,
)

logger = logging.getLogger("tweet_topic_serving")


def _load_predictor_from_env() -> tuple[Optional[SelectiveTopicPredictor], Optional[str]]:
    artifact_dir = os.environ.get("ARTIFACT_DIR", "artifacts/s4_seed42")
    precision = os.environ.get("MODEL_PRECISION", "fp32")
    threads = int(os.environ.get("ORT_INTRA_THREADS", "0"))
    defer_env = os.environ.get("DEFER_THRESHOLD")
    defer_override = float(defer_env) if defer_env not in (None, "") else None
    try:
        predictor = SelectiveTopicPredictor.from_artifact_dir(
            artifact_dir,
            precision=precision,
            defer_threshold_override=defer_override,
            intra_op_threads=threads,
        )
        logger.info("Loaded ONNX artifact '%s' (%s) on %s", predictor.model_id, predictor.precision, predictor.backend.provider)
        return predictor, None
    except Exception as exc:  # noqa: BLE001 - expose clear readiness degradation on /health and 503 on /predict
        msg = f"Model artifact unavailable at '{artifact_dir}' (precision={precision}): {exc}"
        logger.warning(msg)
        return None, msg


def create_app(predictor: Optional[SelectiveTopicPredictor] = None) -> FastAPI:
    """Build the FastAPI service; accepts an injected predictor for deterministic unit tests."""
    metrics = ServiceMetrics()
    state: Dict[str, Any] = {"predictor": predictor, "load_error": None}
    if predictor is not None:
        metrics.set_model_state(True, predictor.defer_uncertainty_threshold)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["predictor"] is None:
            loaded, err = _load_predictor_from_env()
            state["predictor"] = loaded
            state["load_error"] = err
            metrics.set_model_state(loaded is not None, loaded.defer_uncertainty_threshold if loaded else None)
        yield

    app = FastAPI(
        title="TweetTopic S4 Selective-Prediction Service",
        version="1.0.0",
        description="Calibrated Pure-BERT (S4, ONNX Runtime) multi-label topic router emitting auto vs defer_to_llm decisions.",
        lifespan=lifespan,
    )

    def _require_predictor(endpoint: str) -> SelectiveTopicPredictor:
        pred = state["predictor"]
        if pred is None:
            metrics.observe_error(endpoint, "503")
            raise HTTPException(
                status_code=503,
                detail=state["load_error"] or "Model artifact is not loaded. Mount exported ONNX files under ARTIFACT_DIR.",
            )
        return pred

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        pred = state["predictor"]
        if pred is None:
            return HealthResponse(status="degraded", ready=False, detail=state["load_error"])
        return HealthResponse(
            status="ok",
            ready=True,
            model_id=pred.model_id,
            precision=pred.precision,
            defer_uncertainty_threshold=pred.defer_uncertainty_threshold,
            provider=pred.backend.provider,
        )

    @app.get("/model-info")
    def model_info() -> Dict[str, Any]:
        return _require_predictor("/model-info").info()

    @app.post("/predict", response_model=TopicPrediction)
    def predict(req: PredictRequest) -> TopicPrediction:
        pred = _require_predictor("/predict")
        items, batch_ms = pred.predict_batch([req.text], return_all_scores=req.return_all_scores)
        metrics.observe_batch("/predict", "200", batch_ms, items)
        return TopicPrediction(**items[0])

    @app.post("/predict/batch", response_model=BatchPredictResponse)
    def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
        pred = _require_predictor("/predict/batch")
        items, batch_ms = pred.predict_batch(req.texts, return_all_scores=req.return_all_scores)
        metrics.observe_batch("/predict/batch", "200", batch_ms, items)
        deferred = sum(1 for x in items if x["route"] == "defer_to_llm")
        return BatchPredictResponse(
            predictions=[TopicPrediction(**x) for x in items],
            model_id=pred.model_id,
            precision=pred.precision,
            batch_latency_ms=batch_ms,
            auto_count=len(items) - deferred,
            deferred_count=deferred,
        )

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(content=metrics.render(), media_type=PROMETHEUS_CONTENT_TYPE)

    return app


app = create_app()
