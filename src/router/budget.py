"""Rolling-window budget governor.

Tracks estimated spend over a sliding window (default: one hour) against a hard
budget and translates burn-rate pressure into routing bias: as spend approaches
the cap, the effective ``cost_weight`` on every request is scaled up, shifting
traffic toward cheaper models *before* the budget is blown, instead of
discovering the overrun on the invoice.

The governor deliberately applies **soft pressure** (weight scaling) rather than
hard-rejecting requests — availability is preserved, the model mix degrades
gracefully, and the pressure level is exported to Prometheus/Datadog so finance
and ops see the squeeze in real time.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from enum import Enum

from .schemas import SLO


class BudgetPressure(str, Enum):
    NORMAL = "normal"  # < 50% of window budget spent
    ELEVATED = "elevated"  # 50–80%
    CRITICAL = "critical"  # 80–100%
    EXHAUSTED = "exhausted"  # >= 100%


# cost_weight multiplier applied per pressure level.
_MULTIPLIER = {
    BudgetPressure.NORMAL: 1.0,
    BudgetPressure.ELEVATED: 1.5,
    BudgetPressure.CRITICAL: 2.5,
    BudgetPressure.EXHAUSTED: 4.0,
}


class BudgetGovernor:
    def __init__(
        self,
        budget_usd: float,
        window_seconds: float = 3600.0,
        clock=time.monotonic,
    ):
        if budget_usd <= 0:
            raise ValueError("budget_usd must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.budget_usd = budget_usd
        self.window_seconds = window_seconds
        self._clock = clock
        self._ledger: deque[tuple[float, float]] = deque()  # (timestamp, usd)
        self._lock = threading.Lock()

    def _evict(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._ledger and self._ledger[0][0] < cutoff:
            self._ledger.popleft()

    def record(self, cost_usd: float) -> None:
        """Record the estimated cost of a served request."""
        if cost_usd < 0:
            raise ValueError("cost_usd must be non-negative")
        now = self._clock()
        with self._lock:
            self._evict(now)
            self._ledger.append((now, cost_usd))

    def spent(self) -> float:
        now = self._clock()
        with self._lock:
            self._evict(now)
            return sum(usd for _, usd in self._ledger)

    def utilization(self) -> float:
        """Fraction of the window budget consumed (can exceed 1.0)."""
        return self.spent() / self.budget_usd

    def pressure(self) -> BudgetPressure:
        u = self.utilization()
        if u >= 1.0:
            return BudgetPressure.EXHAUSTED
        if u >= 0.8:
            return BudgetPressure.CRITICAL
        if u >= 0.5:
            return BudgetPressure.ELEVATED
        return BudgetPressure.NORMAL

    def adjust(self, slo: SLO) -> SLO:
        """Return an SLO with cost pressure applied.

        Only the optimisation weight changes — hard constraints the caller set
        (latency, accuracy floors) are never loosened by the governor.
        """
        multiplier = _MULTIPLIER[self.pressure()]
        if multiplier == 1.0:
            return slo
        return slo.model_copy(
            update={"cost_weight": slo.cost_weight * multiplier}
        )

    def status(self) -> dict:
        u = self.utilization()
        return {
            "budget_usd": self.budget_usd,
            "window_seconds": self.window_seconds,
            "spent_usd": round(self.spent(), 6),
            "utilization": round(u, 4),
            "pressure": self.pressure().value,
        }
