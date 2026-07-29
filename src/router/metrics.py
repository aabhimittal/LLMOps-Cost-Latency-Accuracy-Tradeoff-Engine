"""Prometheus instrumentation for the router.

These metrics are the raw material for the Grafana latency/hallucination
dashboards and the Datadog cost-anomaly monitors. They are intentionally
low-cardinality (labelled by model / tier / depth only) so they stay cheap to
scrape at high request volume.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

ROUTING_REQUESTS = Counter(
    "router_requests_total",
    "Total routing decisions made.",
    labelnames=("selected_model", "complexity_tier", "retrieval_depth"),
)

SLO_BREACHES = Counter(
    "router_slo_breaches_total",
    "Routing decisions where no model could satisfy all SLO constraints.",
    labelnames=("complexity_tier",),
)

ESTIMATED_COST = Counter(
    "router_estimated_cost_usd_total",
    "Cumulative estimated request cost in USD, by model.",
    labelnames=("selected_model",),
)

DECISION_LATENCY = Histogram(
    "router_decision_latency_seconds",
    "Wall-clock time spent computing a routing decision.",
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1),
)

ESTIMATED_REQUEST_LATENCY = Histogram(
    "router_estimated_request_latency_ms",
    "Projected end-to-end request latency of the selected model (ms).",
    labelnames=("selected_model",),
    buckets=(50, 100, 250, 500, 1000, 2000, 5000, 10000),
)

HALLUCINATION_RISK = Gauge(
    "router_hallucination_risk",
    "Estimated hallucination risk (1 - projected accuracy) of the last "
    "decision, by model.",
    labelnames=("selected_model",),
)


BUDGET_UTILIZATION = Gauge(
    "router_budget_utilization",
    "Fraction of the rolling-window budget consumed (may exceed 1.0).",
)

CIRCUIT_OPEN = Gauge(
    "router_circuit_open",
    "1 when the model's circuit breaker is open (excluded from routing).",
    labelnames=("model",),
)

FEEDBACK_EVENTS = Counter(
    "router_feedback_total",
    "Outcome feedback events received.",
    labelnames=("model", "outcome"),
)


def observe_decision(decision, decision_seconds: float) -> None:
    """Record a completed routing decision across all metrics."""
    ROUTING_REQUESTS.labels(
        decision.selected_model,
        decision.complexity_tier.value,
        decision.retrieval_depth.value,
    ).inc()
    ESTIMATED_COST.labels(decision.selected_model).inc(decision.estimated_cost_usd)
    ESTIMATED_REQUEST_LATENCY.labels(decision.selected_model).observe(
        decision.estimated_latency_ms
    )
    HALLUCINATION_RISK.labels(decision.selected_model).set(
        1.0 - decision.estimated_accuracy
    )
    DECISION_LATENCY.observe(decision_seconds)
    if not decision.slo_met:
        SLO_BREACHES.labels(decision.complexity_tier.value).inc()
