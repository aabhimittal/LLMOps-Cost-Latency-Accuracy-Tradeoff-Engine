import pytest

from router.budget import BudgetGovernor, BudgetPressure
from router.calibration import LatencyCalibrator
from router.health import CircuitBreaker, CircuitState
from router.schemas import SLO


class FakeClock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


# --------------------------------------------------------------------- #
# CircuitBreaker
# --------------------------------------------------------------------- #
class TestCircuitBreaker:
    def test_trips_open_after_threshold_failures(self):
        clock = FakeClock()
        cb = CircuitBreaker(failure_threshold=3, clock=clock)
        for _ in range(3):
            cb.record_failure("m")
        assert cb.state("m") == CircuitState.OPEN
        assert cb.allow("m") is False

    def test_failures_outside_window_do_not_trip(self):
        clock = FakeClock()
        cb = CircuitBreaker(failure_threshold=3, window_seconds=60, clock=clock)
        cb.record_failure("m")
        clock.advance(120)  # first failure ages out
        cb.record_failure("m")
        cb.record_failure("m")
        assert cb.state("m") == CircuitState.CLOSED

    def test_half_open_after_cooldown_then_success_closes(self):
        clock = FakeClock()
        cb = CircuitBreaker(failure_threshold=1, cooldown_seconds=30, clock=clock)
        cb.record_failure("m")
        assert cb.allow("m") is False
        clock.advance(31)
        assert cb.allow("m") is True  # half-open probe
        assert cb.state("m") == CircuitState.HALF_OPEN
        cb.record_success("m")
        assert cb.state("m") == CircuitState.CLOSED

    def test_half_open_probe_failure_reopens(self):
        clock = FakeClock()
        cb = CircuitBreaker(failure_threshold=1, cooldown_seconds=30, clock=clock)
        cb.record_failure("m")
        clock.advance(31)
        assert cb.allow("m") is True
        cb.record_failure("m")
        assert cb.state("m") == CircuitState.OPEN
        assert cb.allow("m") is False

    def test_unknown_model_is_allowed(self):
        cb = CircuitBreaker()
        assert cb.allow("never-seen") is True

    def test_rejects_zero_threshold(self):
        with pytest.raises(ValueError):
            CircuitBreaker(failure_threshold=0)


# --------------------------------------------------------------------- #
# BudgetGovernor
# --------------------------------------------------------------------- #
class TestBudgetGovernor:
    def test_pressure_levels(self):
        clock = FakeClock()
        gov = BudgetGovernor(budget_usd=1.0, clock=clock)
        assert gov.pressure() == BudgetPressure.NORMAL
        gov.record(0.55)
        assert gov.pressure() == BudgetPressure.ELEVATED
        gov.record(0.30)
        assert gov.pressure() == BudgetPressure.CRITICAL
        gov.record(0.20)
        assert gov.pressure() == BudgetPressure.EXHAUSTED

    def test_spend_ages_out_of_window(self):
        clock = FakeClock()
        gov = BudgetGovernor(budget_usd=1.0, window_seconds=3600, clock=clock)
        gov.record(0.9)
        assert gov.pressure() == BudgetPressure.CRITICAL
        clock.advance(3601)
        assert gov.spent() == 0.0
        assert gov.pressure() == BudgetPressure.NORMAL

    def test_adjust_scales_cost_weight_but_not_constraints(self):
        clock = FakeClock()
        gov = BudgetGovernor(budget_usd=1.0, clock=clock)
        gov.record(1.5)  # exhausted
        slo = SLO(max_latency_ms=1000, min_accuracy=0.8, cost_weight=1.0)
        adjusted = gov.adjust(slo)
        assert adjusted.cost_weight == 4.0
        assert adjusted.max_latency_ms == 1000
        assert adjusted.min_accuracy == 0.8

    def test_adjust_is_identity_under_normal_pressure(self):
        gov = BudgetGovernor(budget_usd=100.0)
        slo = SLO()
        assert gov.adjust(slo) is slo

    def test_rejects_bad_config_and_negative_cost(self):
        with pytest.raises(ValueError):
            BudgetGovernor(budget_usd=0)
        with pytest.raises(ValueError):
            BudgetGovernor(budget_usd=1, window_seconds=0)
        gov = BudgetGovernor(budget_usd=1)
        with pytest.raises(ValueError):
            gov.record(-0.1)


# --------------------------------------------------------------------- #
# LatencyCalibrator
# --------------------------------------------------------------------- #
class TestLatencyCalibrator:
    def test_default_factor_is_one(self):
        assert LatencyCalibrator().factor("m") == 1.0

    def test_slow_observations_raise_factor(self):
        cal = LatencyCalibrator(alpha=0.5)
        for _ in range(6):
            cal.record("m", predicted_ms=100, observed_ms=200)
        assert cal.factor("m") == pytest.approx(2.0, abs=0.05)

    def test_recovery_drifts_back_toward_one(self):
        cal = LatencyCalibrator(alpha=0.5)
        for _ in range(6):
            cal.record("m", 100, 300)
        high = cal.factor("m")
        for _ in range(6):
            cal.record("m", 100, 100)
        assert cal.factor("m") < high
        assert cal.factor("m") == pytest.approx(1.0, abs=0.1)

    def test_pathological_observation_is_clamped(self):
        cal = LatencyCalibrator(alpha=1.0)
        cal.record("m", predicted_ms=1, observed_ms=1_000_000)
        assert cal.factor("m") <= 4.0
        cal.record("m", predicted_ms=1_000_000, observed_ms=1)
        assert cal.factor("m") >= 0.25

    def test_rejects_invalid_inputs(self):
        cal = LatencyCalibrator()
        with pytest.raises(ValueError):
            cal.record("m", 0, 100)
        with pytest.raises(ValueError):
            cal.record("m", 100, -1)
        with pytest.raises(ValueError):
            LatencyCalibrator(alpha=0)
