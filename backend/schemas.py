"""Pydantic schemas for CEP NIDS API requests and responses."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    explainer_loaded: bool
    model_name: str
    feature_count: int
    version: str = "1.0.0"
    startup_error: str | None = None


class SinglePredictionRequest(BaseModel):
    features: dict[str, Any] = Field(
        ..., description="Mapping of exact Top-10 feature names to numeric values."
    )


class FlowPredictionRecord(BaseModel):
    row_index: int
    predicted_class: int
    predicted_label: str
    probability_benign: float | None = None
    probability_malicious: float | None = None
    confidence: float | None = None
    features: dict[str, float]
    ground_truth_label: str | None = None
    ground_truth_binary: int | None = None


class PredictionSummary(BaseModel):
    total_flows: int
    benign_flows: int
    malicious_flows: int
    benign_percentage: float
    malicious_percentage: float
    imputed_cells: int = 0


class ValidationStatus(BaseModel):
    valid: bool
    missing_features: list[str] = Field(default_factory=list)
    extra_columns: list[str] = Field(default_factory=list)
    detected_columns: list[str] = Field(default_factory=list)
    has_ground_truth_labels: bool = False
    message: str


class OptionalEvaluationMetrics(BaseModel):
    evaluated_rows: int
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: dict[str, int]


class BatchPredictionResponse(BaseModel):
    validation: ValidationStatus
    summary: PredictionSummary | None = None
    evaluation: OptionalEvaluationMetrics | None = None
    predictions: list[FlowPredictionRecord] = Field(default_factory=list)
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)
    total_uploaded_rows: int = 0
    truncated_for_display: bool = False


class LocalExplainRequest(BaseModel):
    features: dict[str, float]
    predicted_class: int | None = None


class ShapFeatureContribution(BaseModel):
    feature: str
    value: float
    shap_value: float
    abs_shap_value: float
    direction: str  # "toward_malicious" | "toward_benign" | "neutral"


class LocalExplainResponse(BaseModel):
    predicted_class: int
    predicted_label: str
    probability_benign: float
    probability_malicious: float
    base_value: float
    output_value: float
    contributions: list[ShapFeatureContribution]
    narrative: list[str]


class ReplayStartRequest(BaseModel):
    speed_flows_per_sec: float = Field(default=15.0, ge=1.0, le=200.0)
    batch_size: int = Field(default=5, ge=1, le=50)
    start_offset: int = Field(default=0, ge=0)
    max_flows: int = Field(default=500, ge=10, le=5000)
