"""Pydantic request and response contracts for the selective-prediction API."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="Raw tweet text.")
    return_all_scores: bool = Field(
        default=True,
        description="When true, return all 19 calibrated probabilities sorted descending; otherwise return active labels (or top 3).",
    )

    @field_validator("text")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("text must not be empty or whitespace-only")
        return cleaned


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=64, description="Batch of raw tweet texts (1-64).")
    return_all_scores: bool = Field(default=True)

    @field_validator("texts")
    @classmethod
    def _strip_items(cls, items: List[str]) -> List[str]:
        out = []
        for idx, raw in enumerate(items):
            s = raw.strip()
            if not s:
                raise ValueError(f"texts[{idx}] must not be empty or whitespace-only")
            if len(s) > 2000:
                raise ValueError(f"texts[{idx}] exceeds max length of 2000 characters")
            out.append(s)
        return out


class TopicPrediction(BaseModel):
    labels: List[str]
    calibrated_probs: Dict[str, float]
    top_label: str
    min_margin: float = Field(..., ge=0.0, le=1.0, description="Normalized distance of the closest label to threshold.")
    uncertainty: float = Field(..., ge=0.0, le=1.0, description="1 - min_margin; deferred when strictly greater than defer_uncertainty_threshold.")
    route: Literal["auto", "defer_to_llm"]
    cleaned_text: str
    latency_ms: float = Field(..., ge=0.0)


class BatchPredictResponse(BaseModel):
    predictions: List[TopicPrediction]
    model_id: str
    precision: str
    batch_latency_ms: float = Field(..., ge=0.0)
    auto_count: int = Field(..., ge=0)
    deferred_count: int = Field(..., ge=0)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    ready: bool
    model_id: Optional[str] = None
    precision: Optional[str] = None
    defer_uncertainty_threshold: Optional[float] = None
    provider: Optional[str] = None
    detail: Optional[str] = None
