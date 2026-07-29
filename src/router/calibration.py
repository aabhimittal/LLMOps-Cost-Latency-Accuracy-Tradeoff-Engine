"""Online latency calibration from observed outcomes.

Static latency profiles in the catalog drift: a backend gets congested, a
provider changes hardware, a batch job steals GPU time. The calibrator keeps a
per-model EWMA of the ratio ``observed / predicted`` latency and the engine
multiplies its static estimate by this factor — so a model that is currently
running 2x slower than its profile is priced accordingly in routing decisions
within a handful of observations, and drifts back to 1.0 as it recovers.

Factors are clamped to a sane band so a single pathological observation cannot
blackball a model or make it look infinitely fast.
"""

from __future__ import annotations

import threading

_MIN_FACTOR = 0.25
_MAX_FACTOR = 4.0


class LatencyCalibrator:
    def __init__(self, alpha: float = 0.3):
        """``alpha`` is the EWMA smoothing weight for the newest observation."""
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self._factors: dict[str, float] = {}
        self._samples: dict[str, int] = {}
        self._lock = threading.Lock()

    def record(
        self, model: str, predicted_ms: float, observed_ms: float
    ) -> float:
        """Fold one observation in; returns the model's updated factor."""
        if predicted_ms <= 0 or observed_ms < 0:
            raise ValueError("latencies must be positive")
        ratio = observed_ms / predicted_ms
        ratio = max(_MIN_FACTOR, min(_MAX_FACTOR, ratio))
        with self._lock:
            prev = self._factors.get(model, 1.0)
            updated = (1 - self.alpha) * prev + self.alpha * ratio
            updated = max(_MIN_FACTOR, min(_MAX_FACTOR, updated))
            self._factors[model] = updated
            self._samples[model] = self._samples.get(model, 0) + 1
            return updated

    def factor(self, model: str) -> float:
        """Multiplier for the model's static latency estimate (default 1.0)."""
        with self._lock:
            return self._factors.get(model, 1.0)

    def snapshot(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {
                m: {"factor": round(f, 4), "samples": self._samples[m]}
                for m, f in self._factors.items()
            }
