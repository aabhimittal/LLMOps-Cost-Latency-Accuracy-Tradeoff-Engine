import pytest

from router.catalog import ModelCatalog
from router.engine import RoutingEngine
from router.schemas import ComplexityTier, ModelSpec


@pytest.fixture
def catalog() -> ModelCatalog:
    return ModelCatalog(
        [
            ModelSpec(
                name="cheap",
                input_cost_per_1k=0.0001,
                output_cost_per_1k=0.0002,
                base_latency_ms=40,
                ms_per_output_token=0.5,
                context_window=8192,
                quality_score=0.60,
                min_tier=ComplexityTier.TRIVIAL,
                max_tier=ComplexityTier.SIMPLE,
            ),
            ModelSpec(
                name="mid",
                input_cost_per_1k=0.001,
                output_cost_per_1k=0.002,
                base_latency_ms=120,
                ms_per_output_token=1.5,
                context_window=32768,
                quality_score=0.82,
                min_tier=ComplexityTier.SIMPLE,
                max_tier=ComplexityTier.COMPLEX,
            ),
            ModelSpec(
                name="frontier",
                input_cost_per_1k=0.005,
                output_cost_per_1k=0.015,
                base_latency_ms=250,
                ms_per_output_token=3.2,
                context_window=200000,
                quality_score=0.94,
                min_tier=ComplexityTier.MODERATE,
                max_tier=ComplexityTier.COMPLEX,
            ),
        ]
    )


@pytest.fixture
def engine(catalog: ModelCatalog) -> RoutingEngine:
    return RoutingEngine(catalog)
