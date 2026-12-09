"""Pure-CPU unit and contract tests for the ONNX selective-prediction FastAPI service."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import onnx
from fastapi.testclient import TestClient
from onnx import TensorProto, helper, numpy_helper

from serving.app import create_app
from serving.predictor import OnnxTopicBackend, SelectiveTopicPredictor, calibrate_logits, compute_min_margin
from tweet_topic.data.taxonomy import NUM_CLASSES, TOPIC_CLASSES
from tweet_topic.evaluation.calibration import apply_prior_debias
from tweet_topic.evaluation.selective import uncertainty_scores


class _StubBackend:
    provider = "StubExecutionProvider"

    def __init__(self, logits_by_text: Dict[str, np.ndarray]):
        self.logits_by_text = logits_by_text
        self.seen_texts: List[str] = []

    def predict_logits(self, texts: Sequence[str]) -> np.ndarray:
        self.seen_texts.extend(texts)
        rows = [self.logits_by_text[t] for t in texts]
        return np.vstack(rows)


def _confident_sports_logits() -> np.ndarray:
    z = np.full(NUM_CLASSES, -4.5, dtype=np.float64)
    z[TOPIC_CLASSES.index("sports")] = 4.5
    return z


def _ambiguous_tech_logits() -> np.ndarray:
    z = np.full(NUM_CLASSES, -4.5, dtype=np.float64)
    z[TOPIC_CLASSES.index("science_&_technology")] = 0.08  # sigmoid ~ 0.52 (near 0.5 boundary)
    return z


def test_calibration_and_margin_match_evaluation_module():
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 2.0, size=(12, NUM_CLASSES))
    log_w = rng.uniform(0.0, 1.4, size=(NUM_CLASSES,))
    beta = 0.657

    p_srv = calibrate_logits(logits, beta_star=beta, log_pos_weight=log_w)
    p_ref = apply_prior_debias(logits, log_w, beta)
    np.testing.assert_allclose(p_srv, p_ref, atol=1e-7)

    margins = compute_min_margin(p_srv, threshold=0.5)
    unc_ref = uncertainty_scores(p_ref, thresholds=0.5, mode="margin")
    np.testing.assert_allclose(1.0 - margins, unc_ref, atol=1e-7)


def test_predict_routes_auto_vs_defer_and_cleans_text():
    raw_auto = "What a goal by {@Arsenal@} #PremierLeague"
    raw_defer = "Interesting new startup update today"

    from tweet_topic.core.registry import get_preprocessor

    cleaner = get_preprocessor("tweet_error_fix_cleaner")()
    cleaned_auto, cleaned_defer = cleaner.transform([raw_auto, raw_defer])
    assert "{@" not in cleaned_auto

    backend = _StubBackend(
        {
            cleaned_auto: _confident_sports_logits(),
            cleaned_defer: _ambiguous_tech_logits(),
        }
    )
    predictor = SelectiveTopicPredictor(
        backend,
        defer_uncertainty_threshold=0.80,  # defer when min_margin < 0.20
        beta_star=0.0,
        log_pos_weight=np.zeros(NUM_CLASSES),
    )
    client = TestClient(create_app(predictor=predictor))

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["ready"] is True
    assert h.json()["status"] == "ok"

    info = client.get("/model-info")
    assert info.status_code == 200
    assert info.json()["num_labels"] == NUM_CLASSES

    r_auto = client.post("/predict", json={"text": raw_auto})
    assert r_auto.status_code == 200
    body_auto = r_auto.json()
    assert body_auto["labels"] == ["sports"]
    assert body_auto["top_label"] == "sports"
    assert body_auto["route"] == "auto"
    assert body_auto["min_margin"] > 0.90
    assert len(body_auto["calibrated_probs"]) == NUM_CLASSES

    r_defer = client.post("/predict", json={"text": raw_defer, "return_all_scores": False})
    assert r_defer.status_code == 200
    body_defer = r_defer.json()
    assert body_defer["route"] == "defer_to_llm"
    assert body_defer["min_margin"] < 0.10
    assert "science_&_technology" in body_defer["calibrated_probs"]

    r_batch = client.post("/predict/batch", json={"texts": [raw_auto, raw_defer]})
    assert r_batch.status_code == 200
    batch = r_batch.json()
    assert batch["auto_count"] == 1
    assert batch["deferred_count"] == 1
    assert len(batch["predictions"]) == 2

    m = client.get("/metrics")
    assert m.status_code == 200
    text = m.text
    assert "tweet_topic_model_ready 1" in text
    assert 'tweet_topic_requests_total{endpoint="/predict",status="200"} 2' in text
    assert 'tweet_topic_requests_total{endpoint="/predict/batch",status="200"} 1' in text
    assert 'tweet_topic_predictions_total{route="auto"} 2' in text
    assert 'tweet_topic_predictions_total{route="defer_to_llm"} 2' in text
    assert "tweet_topic_inference_latency_ms_count 3" in text


def test_validation_and_unready_service(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path / "missing"))
    with TestClient(create_app()) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["ready"] is False
        assert h.json()["status"] == "degraded"

        bad = client.post("/predict", json={"text": "   "})
        assert bad.status_code == 422

        unready = client.post("/predict", json={"text": "Valid tweet text"})
        assert unready.status_code == 503

        metrics_txt = client.get("/metrics").text
        assert "tweet_topic_model_ready 0" in metrics_txt
        assert 'tweet_topic_requests_total{endpoint="/predict",status="503"} 1' in metrics_txt


def test_onnx_topic_backend_executes_synthetic_graph(tmp_path: Path):
    """End-to-end CPU check of OnnxTopicBackend with a tiny synthetic ONNX graph (no training)."""
    seq_len = 4
    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", seq_len])
    attention_mask = helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", seq_len])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", NUM_CLASSES])

    weight = np.zeros((seq_len, NUM_CLASSES), dtype=np.float32)
    weight[0, 16] = 2.0  # column 16 = sports
    bias = np.full((NUM_CLASSES,), -3.0, dtype=np.float32)
    w_init = numpy_helper.from_array(weight, name="W")
    b_init = numpy_helper.from_array(bias, name="B")

    nodes = [
        helper.make_node("Cast", ["input_ids"], ["ids_f"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["attention_mask"], ["mask_f"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["ids_f", "mask_f"], ["masked"]),
        helper.make_node("MatMul", ["masked", "W"], ["mm"]),
        helper.make_node("Add", ["mm", "B"], ["logits"]),
    ]
    graph = helper.make_graph(nodes, "tiny_topic_graph", [input_ids, attention_mask], [logits], [w_init, b_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx_path = tmp_path / "tiny.onnx"
    onnx.save(model, str(onnx_path))

    class _FakeTokenizer:
        def __call__(self, texts, **_kwargs):
            n = len(texts)
            ids = np.array([[3, 1, 0, 0] for _ in range(n)], dtype=np.int64)
            mask = np.array([[1, 1, 0, 0] for _ in range(n)], dtype=np.int64)
            return {"input_ids": ids, "attention_mask": mask}

    backend = OnnxTopicBackend(onnx_path, _FakeTokenizer(), max_length=seq_len, intra_op_threads=1)
    predictor = SelectiveTopicPredictor(backend, preprocessor_name=None, defer_uncertainty_threshold=0.80)
    preds, _ = predictor.predict_batch(["goal!"])
    assert preds[0]["labels"] == ["sports"]
    assert preds[0]["route"] == "auto"
