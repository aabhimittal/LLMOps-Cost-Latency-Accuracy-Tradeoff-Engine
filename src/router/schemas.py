"""Pydantic schemas shared across the routing engine and the HTTP API."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class ComplexityTier(str, Enum):
    """Coarse-grained prompt complexity buckets used for model matching."""

    TRIVIAL = "trivial"
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class RetrievalDepth(str, Enum):
    """How much retrieval-augmented context to attach to a request."""

    NONE = "none"
    SHALLOW = "shallow"  # top-3 chunks
    STANDARD = "standard"  # top-6 chunks
    DEEP = "deep"  # top-12 chunks + reranking

    @property
    def top_k(self) -> int:
        return {"none": 0, "shallow": 3, "standard": 6, "deep": 12}[self.value]


class ModelSpec(BaseModel):
    """Static profile of a servable model.

    Prices are expressed in USD per 1K tokens to match common provider billing.
    Latency figures are milliseconds measured at p50 under nominal load.
    """

    name: str
    provider: str = "self-hosted"
    # Billing
    input_cost_per_1k: float = Field(ge=0)
    output_cost_per_1k: float = Field(ge=0)
    # Performance profile
    base_latency_ms: float = Field(ge=0, description="Fixed per-request overhead")
    ms_per_output_token: float = Field(ge=0)
    context_window: int = Field(gt=0)
    # Quality: benchmark accuracy in [0, 1], typically sourced from MLflow runs
    quality_score: float = Field(ge=0, le=1)
    # The lowest complexity tier this model is a sensible choice for. A tiny
    # model is fine for trivial prompts but under-serves complex ones; a
    # frontier model is capable everywhere but wasteful on trivial prompts.
    min_tier: ComplexityTier = ComplexityTier.TRIVIAL
    max_tier: ComplexityTier = ComplexityTier.COMPLEX
    enabled: bool = True

    def estimated_cost(self, input_tokens: int, output_tokens: int) -> float:
        """Expected request cost in USD."""
        return (
            input_tokens / 1000.0 * self.input_cost_per_1k
            + output_tokens / 1000.0 * self.output_cost_per_1k
        )

    def estimated_latency_ms(self, output_tokens: int) -> float:
        """Expected p50 latency in milliseconds for a given output length."""
        return self.base_latency_ms + output_tokens * self.ms_per_output_token


class SLO(BaseModel):
    """Per-request service level objectives and cost constraints."""

    max_latency_ms: float | None = Field(default=None, ge=0)
    max_cost_usd: float | None = Field(default=None, ge=0)
    min_accuracy: float | None = Field(default=None, ge=0, le=1)
    # Optimisation weights. Higher accuracy weight favours quality; higher cost
    # weight favours frugality. Normalised internally, so relative size matters.
    accuracy_weight: float = Field(default=1.0, ge=0)
    cost_weight: float = Field(default=1.0, ge=0)
    latency_weight: float = Field(default=0.5, ge=0)

    @field_validator("accuracy_weight", "cost_weight", "latency_weight")
    @classmethod
    def _finite(cls, v: float) -> float:
        if v != v:  # NaN guard
            raise ValueError("weights must be finite numbers")
        return v


class RoutingRequest(BaseModel):
    """Inbound request the engine must route."""

    prompt: str
    # Caller may override the estimated output length; otherwise it is inferred.
    max_output_tokens: int = Field(default=512, gt=0)
    slo: SLO = Field(default_factory=SLO)
    # Optional caller hint: force retrieval on/off regardless of the policy.
    require_retrieval: bool | None = None

    @field_validator("prompt")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("prompt must not be empty")
        return v


class CandidateEvaluation(BaseModel):
    """A model considered by the engine, with its projected metrics."""

    model: str
    estimated_cost_usd: float
    estimated_latency_ms: float
    estimated_accuracy: float
    utility: float
    feasible: bool
    reason: str = ""


class RoutingDecision(BaseModel):
    """The engine's final choice plus the rationale behind it."""

    selected_model: str
    complexity_tier: ComplexityTier
    complexity_score: float
    retrieval_depth: RetrievalDepth
    estimated_cost_usd: float
    estimated_latency_ms: float
    estimated_accuracy: float
    slo_met: bool
    rationale: str
    # Present when a BudgetGovernor is attached: normal|elevated|critical|exhausted.
    budget_pressure: str | None = None
    candidates: list[CandidateEvaluation] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    """Observed outcome of a request served by a previously routed model.

    Feeds the circuit breaker (success/failure) and, when both latency figures
    are provided, the latency calibrator.
    """

    model: str
    success: bool
    observed_latency_ms: float | None = Field(default=None, ge=0)
    predicted_latency_ms: float | None = Field(default=None, gt=0)
