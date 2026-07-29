"""Per-model circuit breaker for health-aware routing.

A model backend that is timing out or erroring should be routed around
immediately, then probed again after a cooldown — the classic
closed → open → half-open circuit. The router consults ``allow()`` in the hot
path; the serving layer reports outcomes via ``record_success`` /
``record_failure`` (wired to ``POST /feedback`` in the API).

The clock is injectable so state transitions are deterministically testable.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class CircuitState(str, Enum):
    CLOSED = "closed"  # healthy, serving normally
    OPEN = "open"  # tripped, excluded from routing
    HALF_OPEN = "half_open"  # cooldown elapsed, allowing probe traffic


@dataclass
class _Circuit:
    state: CircuitState = CircuitState.CLOSED
    failures: deque = field(default_factory=deque)  # failure timestamps
    opened_at: float = 0.0


class CircuitBreaker:
    """Tracks health per model name.

    Trips OPEN after ``failure_threshold`` failures within ``window_seconds``.
    After ``cooldown_seconds`` the circuit goes HALF_OPEN: the model is offered
    to the router again, and the next reported outcome decides — success closes
    the circuit, failure re-opens it for another cooldown.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        window_seconds: float = 60.0,
        cooldown_seconds: float = 30.0,
        clock=time.monotonic,
    ):
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.failure_threshold = failure_threshold
        self.window_seconds = window_seconds
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._circuits: dict[str, _Circuit] = {}
        self._lock = threading.Lock()

    def _circuit(self, model: str) -> _Circuit:
        return self._circuits.setdefault(model, _Circuit())

    def allow(self, model: str) -> bool:
        """Whether the router may send traffic to this model right now."""
        with self._lock:
            c = self._circuit(model)
            if c.state == CircuitState.OPEN:
                if self._clock() - c.opened_at >= self.cooldown_seconds:
                    c.state = CircuitState.HALF_OPEN
                    return True
                return False
            return True

    def record_success(self, model: str) -> None:
        with self._lock:
            c = self._circuit(model)
            c.failures.clear()
            c.state = CircuitState.CLOSED

    def record_failure(self, model: str) -> None:
        now = self._clock()
        with self._lock:
            c = self._circuit(model)
            if c.state == CircuitState.HALF_OPEN:
                # Probe failed: straight back to OPEN for another cooldown.
                c.state = CircuitState.OPEN
                c.opened_at = now
                return
            c.failures.append(now)
            cutoff = now - self.window_seconds
            while c.failures and c.failures[0] < cutoff:
                c.failures.popleft()
            if len(c.failures) >= self.failure_threshold:
                c.state = CircuitState.OPEN
                c.opened_at = now
                c.failures.clear()

    def state(self, model: str) -> CircuitState:
        with self._lock:
            return self._circuit(model).state

    def snapshot(self) -> dict[str, str]:
        with self._lock:
            return {name: c.state.value for name, c in self._circuits.items()}
