import pytest

from router.catalog import ModelCatalog
from router.schemas import ComplexityTier, ModelSpec


def _spec(name, **kw):
    base = dict(
        input_cost_per_1k=0.001,
        output_cost_per_1k=0.002,
        base_latency_ms=100,
        ms_per_output_token=1.0,
        context_window=8192,
        quality_score=0.8,
    )
    base.update(kw)
    return ModelSpec(name=name, **base)


def test_rejects_empty_catalog():
    with pytest.raises(ValueError):
        ModelCatalog([])


def test_rejects_duplicate_names():
    with pytest.raises(ValueError):
        ModelCatalog([_spec("a"), _spec("a")])


def test_eligible_for_tier_filters_by_band():
    T = ComplexityTier
    cat = ModelCatalog(
        [
            _spec("tiny", min_tier=T.TRIVIAL, max_tier=T.SIMPLE),
            _spec("big", min_tier=T.MODERATE, max_tier=T.COMPLEX),
        ]
    )
    trivial = {m.name for m in cat.eligible_for_tier(ComplexityTier.TRIVIAL)}
    complex_ = {m.name for m in cat.eligible_for_tier(ComplexityTier.COMPLEX)}
    assert trivial == {"tiny"}
    assert complex_ == {"big"}


def test_disabled_models_excluded():
    cat = ModelCatalog([_spec("on"), _spec("off", enabled=False)])
    assert {m.name for m in cat.enabled()} == {"on"}


def test_default_catalog_loads_from_yaml():
    cat = ModelCatalog.default()
    assert len(cat) >= 1
    # Spot-check a known model from the packaged config.
    names = {m.name for m in cat}
    assert "frontier-pro" in names


def test_estimated_cost_and_latency_math():
    m = _spec("m", input_cost_per_1k=0.002, output_cost_per_1k=0.004,
              base_latency_ms=100, ms_per_output_token=2.0)
    assert m.estimated_cost(1000, 500) == pytest.approx(0.002 + 0.002)
    assert m.estimated_latency_ms(50) == pytest.approx(200.0)
