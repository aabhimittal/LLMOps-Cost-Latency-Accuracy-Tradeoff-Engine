"""Industrial edge cases: the failure modes that show up in production, not
in demos — context-window overflow, dead backends, budget exhaustion, hostile
inputs, degenerate SLOs, and concurrent load.
"""

from concurrent.futures import ThreadPoolExecutor

import pytest

from router.budget import BudgetGovernor
from router.calibration import LatencyCalibrator
from router.catalog import ModelCatalog
from router.engine import RoutingEngine
from router.health import CircuitBreaker
from router.schemas import SLO, ComplexityTier, ModelSpec, RoutingRequest


class FakeClock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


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


# --------------------------------------------------------------------- #
# Context-window overflow
# --------------------------------------------------------------------- #
class TestContextWindow:
    def test_overflowing_model_is_never_selected(self):
        catalog = ModelCatalog(
            [
                _spec("tiny-window", context_window=1024, input_cost_per_1k=0.0001),
                _spec("big-window", context_window=200_000, input_cost_per_1k=0.01),
            ]
        )
        engine = RoutingEngine(catalog)
        # ~4000 words -> ~5200 input tokens: only big-window fits, despite
        # tiny-window being 100x cheaper.
        prompt = "word " * 4000
        decision = engine.route(
            RoutingRequest(prompt=prompt, max_output_tokens=512)
        )
        assert decision.selected_model == "big-window"

    def test_nothing_fits_flags_largest_window(self):
        catalog = ModelCatalog(
            [
                _spec("a", context_window=512),
                _spec("b", context_window=2048),
            ]
        )
        engine = RoutingEngine(catalog)
        decision = engine.route(
            RoutingRequest(prompt="word " * 10_000, max_output_tokens=512)
        )
        assert decision.selected_model == "b"
        assert "exceeds every context window" in decision.rationale

    def test_huge_output_request_also_counts_against_window(self):
        catalog = ModelCatalog(
            [
                _spec("small", context_window=4096),
                _spec("large", context_window=1_000_000),
            ]
        )
        engine = RoutingEngine(catalog)
        decision = engine.route(
            RoutingRequest(prompt="short prompt", max_output_tokens=100_000)
        )
        assert decision.selected_model == "large"


# --------------------------------------------------------------------- #
# Fleet health / circuit breaking
# --------------------------------------------------------------------- #
class TestHealthAwareRouting:
    def _engine(self, clock):
        catalog = ModelCatalog(
            [
                _spec("primary", input_cost_per_1k=0.0001),
                _spec("backup", input_cost_per_1k=0.01),
            ]
        )
        cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=30, clock=clock)
        return RoutingEngine(catalog, health=cb), cb

    def test_tripped_model_is_routed_around(self):
        clock = FakeClock()
        engine, cb = self._engine(clock)
        # primary is cheapest so it wins by default
        assert engine.route(RoutingRequest(prompt="hi")).selected_model == "primary"
        cb.record_failure("primary")
        cb.record_failure("primary")
        decision = engine.route(RoutingRequest(prompt="hi"))
        assert decision.selected_model == "backup"
        assert "circuit breaker" in decision.rationale

    def test_recovered_model_returns_after_cooldown(self):
        clock = FakeClock()
        engine, cb = self._engine(clock)
        cb.record_failure("primary")
        cb.record_failure("primary")
        clock.advance(31)
        decision = engine.route(RoutingRequest(prompt="hi"))
        assert decision.selected_model == "primary"  # half-open probe allowed

    def test_all_circuits_open_serves_degraded_not_nothing(self):
        clock = FakeClock()
        engine, cb = self._engine(clock)
        for m in ("primary", "backup"):
            cb.record_failure(m)
            cb.record_failure(m)
        decision = engine.route(RoutingRequest(prompt="hi"))
        assert decision.selected_model in ("primary", "backup")
        assert "all circuits open" in decision.rationale

    def test_all_models_disabled_raises_cleanly(self):
        catalog = ModelCatalog([_spec("only", enabled=False)])
        engine = RoutingEngine(catalog)
        with pytest.raises(RuntimeError, match="no enabled models"):
            engine.route(RoutingRequest(prompt="hi"))


# --------------------------------------------------------------------- #
# Budget pressure
# --------------------------------------------------------------------- #
class TestBudgetAwareRouting:
    def test_exhausted_budget_downshifts_model_choice(self):
        catalog = ModelCatalog(
            [
                _spec(
                    "cheap",
                    input_cost_per_1k=0.0001,
                    output_cost_per_1k=0.0002,
                    quality_score=0.70,
                ),
                _spec(
                    "premium",
                    input_cost_per_1k=0.01,
                    output_cost_per_1k=0.03,
                    quality_score=0.95,
                ),
            ]
        )
        clock = FakeClock()
        gov = BudgetGovernor(budget_usd=0.10, clock=clock)
        engine = RoutingEngine(catalog, budget=gov)
        # Strongly quality-leaning weights: premium wins while budget is
        # healthy; the 4x cost-weight multiplier at exhaustion flips it.
        slo = SLO(accuracy_weight=5.0, cost_weight=0.5, latency_weight=0.1)
        req = RoutingRequest(
            prompt="Analyze and explain the design trade-offs step by step "
            "and compare the alternatives in depth.",
            slo=slo,
        )
        before = engine.route(req)
        assert before.selected_model == "premium"
        assert before.budget_pressure == "normal"

        gov.record(0.15)  # blow the window budget
        after = engine.route(req)
        assert after.budget_pressure == "exhausted"
        assert after.selected_model == "cheap"

    def test_budget_never_loosens_hard_constraints(self):
        catalog = ModelCatalog(
            [
                _spec("cheap", quality_score=0.60),
                _spec("strong", input_cost_per_1k=0.01, quality_score=0.95),
            ]
        )
        clock = FakeClock()
        gov = BudgetGovernor(budget_usd=0.01, clock=clock)
        gov.record(1.0)  # exhausted
        engine = RoutingEngine(catalog, budget=gov)
        decision = engine.route(
            RoutingRequest(prompt="hi", slo=SLO(min_accuracy=0.9))
        )
        # Even under exhausted pressure the accuracy floor holds.
        assert decision.selected_model == "strong"
        assert decision.slo_met

    def test_engine_records_spend_into_governor(self):
        catalog = ModelCatalog([_spec("m")])
        gov = BudgetGovernor(budget_usd=1.0, clock=FakeClock())
        engine = RoutingEngine(catalog, budget=gov)
        assert gov.spent() == 0.0
        engine.route(RoutingRequest(prompt="hello there"))
        assert gov.spent() > 0.0


# --------------------------------------------------------------------- #
# Latency calibration feedback loop
# --------------------------------------------------------------------- #
class TestCalibrationFeedbackLoop:
    def test_congested_model_priced_out_under_latency_slo(self):
        catalog = ModelCatalog(
            [
                _spec("fast-on-paper", base_latency_ms=50, ms_per_output_token=0.5),
                _spec("steady", base_latency_ms=200, ms_per_output_token=1.0),
            ]
        )
        cal = LatencyCalibrator(alpha=0.6)
        engine = RoutingEngine(catalog, calibration=cal)
        req = RoutingRequest(
            prompt="hi", max_output_tokens=100, slo=SLO(max_latency_ms=400)
        )
        assert engine.route(req).selected_model == "fast-on-paper"

        # Backend congestion: observed latency is 4x the profile.
        for _ in range(5):
            cal.record("fast-on-paper", predicted_ms=100, observed_ms=400)

        decision = engine.route(req)
        assert decision.selected_model == "steady"
        assert decision.slo_met


# --------------------------------------------------------------------- #
# Hostile / unusual inputs
# --------------------------------------------------------------------- #
class TestHostileInputs:
    @pytest.fixture
    def engine(self):
        return RoutingEngine(ModelCatalog([_spec("m", context_window=200_000)]))

    def test_unicode_cjk_emoji_prompt(self, engine):
        decision = engine.route(
            RoutingRequest(prompt="日本語で説明してください 🚀 نص عربي здесь")
        )
        assert decision.selected_model == "m"
        assert 0.0 <= decision.complexity_score <= 1.0

    def test_very_long_prompt_is_bounded_and_fast(self, engine):
        import time

        prompt = "analyze design optimize " * 20_000  # ~60k words
        start = time.perf_counter()
        decision = engine.route(RoutingRequest(prompt=prompt))
        elapsed = time.perf_counter() - start
        assert 0.0 <= decision.complexity_score <= 1.0
        assert elapsed < 1.0  # hot path stays fast even on megaprompts

    def test_whitespace_only_prompt_rejected(self):
        with pytest.raises(ValueError):
            RoutingRequest(prompt="\n\t  ")

    def test_null_bytes_and_control_chars(self, engine):
        decision = engine.route(RoutingRequest(prompt="hello\x00world\x1b[31m"))
        assert decision.selected_model == "m"

    def test_zero_and_negative_output_tokens_rejected(self):
        with pytest.raises(ValueError):
            RoutingRequest(prompt="hi", max_output_tokens=0)
        with pytest.raises(ValueError):
            RoutingRequest(prompt="hi", max_output_tokens=-5)


# --------------------------------------------------------------------- #
# Degenerate SLOs and catalogs
# --------------------------------------------------------------------- #
class TestDegenerateConfigs:
    def test_all_zero_weights_still_routes(self):
        engine = RoutingEngine(ModelCatalog([_spec("a"), _spec("b")]))
        decision = engine.route(
            RoutingRequest(
                prompt="hi",
                slo=SLO(accuracy_weight=0, cost_weight=0, latency_weight=0),
            )
        )
        assert decision.selected_model in ("a", "b")

    def test_single_model_catalog(self):
        engine = RoutingEngine(ModelCatalog([_spec("only")]))
        decision = engine.route(RoutingRequest(prompt="hi"))
        assert decision.selected_model == "only"
        assert decision.slo_met

    def test_identical_models_pick_deterministically(self):
        engine = RoutingEngine(ModelCatalog([_spec("twin-a"), _spec("twin-b")]))
        picks = {
            engine.route(RoutingRequest(prompt="same prompt")).selected_model
            for _ in range(20)
        }
        assert len(picks) == 1  # stable tie-breaking, no flapping

    def test_free_model_zero_cost_normalisation(self):
        # min == max cost across candidates must not divide by zero.
        engine = RoutingEngine(
            ModelCatalog(
                [
                    _spec("free-a", input_cost_per_1k=0, output_cost_per_1k=0),
                    _spec("free-b", input_cost_per_1k=0, output_cost_per_1k=0),
                ]
            )
        )
        decision = engine.route(RoutingRequest(prompt="hi"))
        assert decision.estimated_cost_usd == 0.0

    def test_nan_weight_rejected(self):
        with pytest.raises(ValueError):
            SLO(accuracy_weight=float("nan"))

    def test_min_tier_above_max_tier_yields_no_band_but_still_routes(self):
        # A misconfigured band (min > max) matches no tier; the engine must
        # fall back to the fleet rather than error out.
        engine = RoutingEngine(
            ModelCatalog(
                [
                    _spec(
                        "misconfigured",
                        min_tier=ComplexityTier.COMPLEX,
                        max_tier=ComplexityTier.TRIVIAL,
                    )
                ]
            )
        )
        decision = engine.route(RoutingRequest(prompt="hi"))
        assert decision.selected_model == "misconfigured"


# --------------------------------------------------------------------- #
# Concurrency
# --------------------------------------------------------------------- #
class TestConcurrency:
    def test_concurrent_routing_with_shared_state_is_safe(self):
        catalog = ModelCatalog([_spec("a"), _spec("b", input_cost_per_1k=0.01)])
        gov = BudgetGovernor(budget_usd=1000.0)
        cb = CircuitBreaker()
        cal = LatencyCalibrator()
        engine = RoutingEngine(catalog, health=cb, budget=gov, calibration=cal)

        def worker(i: int) -> str:
            decision = engine.route(
                RoutingRequest(prompt=f"request number {i} explain why")
            )
            cb.record_success(decision.selected_model)
            cal.record(decision.selected_model, 100, 100 + (i % 7))
            return decision.selected_model

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(worker, range(400)))

        assert len(results) == 400
        # Every routed request's spend landed in the ledger exactly once.
        assert len(gov._ledger) == 400
        assert gov.spent() > 0
