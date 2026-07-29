"""FastAPI application exposing the routing engine.

Endpoints
---------
- ``POST /route``       : return a routing decision for a request.
- ``POST /feedback``    : report an observed outcome (circuit breaker + calibration).
- ``GET  /models``      : list the active model catalog.
- ``GET  /ops``         : budget, circuit and calibration state.
- ``GET  /healthz``     : liveness probe.
- ``GET  /readyz``      : readiness probe (catalog loaded).
- ``GET  /metrics``     : Prometheus exposition format.

Environment
-----------
- ``ROUTER_CATALOG_PATH``          : model catalog location (default config/models.yaml)
- ``ROUTER_BUDGET_USD_PER_WINDOW`` : enable the budget governor with this cap
- ``ROUTER_BUDGET_WINDOW_SECONDS`` : governor window (default 3600)
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import __version__
from .budget import BudgetGovernor
from .calibration import LatencyCalibrator
from .catalog import ModelCatalog
from .engine import RoutingEngine
from .health import CircuitBreaker, CircuitState
from .metrics import (
    BUDGET_UTILIZATION,
    CIRCUIT_OPEN,
    FEEDBACK_EVENTS,
    observe_decision,
)
from .schemas import FeedbackRequest, RoutingDecision, RoutingRequest

_state: dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    catalog = ModelCatalog.default()
    health = CircuitBreaker()
    calibration = LatencyCalibrator()

    budget = None
    budget_cap = os.environ.get("ROUTER_BUDGET_USD_PER_WINDOW")
    if budget_cap:
        budget = BudgetGovernor(
            budget_usd=float(budget_cap),
            window_seconds=float(
                os.environ.get("ROUTER_BUDGET_WINDOW_SECONDS", "3600")
            ),
        )

    _state["catalog"] = catalog
    _state["health"] = health
    _state["calibration"] = calibration
    _state["budget"] = budget
    _state["engine"] = RoutingEngine(
        catalog, health=health, budget=budget, calibration=calibration
    )
    yield
    _state.clear()


app = FastAPI(
    title="LLMOps Cost–Latency–Accuracy Tradeoff Engine",
    version=__version__,
    lifespan=lifespan,
)


def _engine() -> RoutingEngine:
    return _state["engine"]  # type: ignore[return-value]


@app.post("/route", response_model=RoutingDecision)
def route(request: RoutingRequest) -> RoutingDecision:
    start = time.perf_counter()
    decision = _engine().route(request)
    observe_decision(decision, time.perf_counter() - start)
    budget: BudgetGovernor | None = _state.get("budget")  # type: ignore[assignment]
    if budget is not None:
        BUDGET_UTILIZATION.set(budget.utilization())
    return decision


@app.post("/feedback")
def feedback(fb: FeedbackRequest):
    catalog: ModelCatalog = _state["catalog"]  # type: ignore[assignment]
    try:
        catalog.get(fb.model)
    except KeyError:
        raise HTTPException(404, f"unknown model '{fb.model}'") from None

    health: CircuitBreaker = _state["health"]  # type: ignore[assignment]
    calibration: LatencyCalibrator = _state["calibration"]  # type: ignore[assignment]

    if fb.success:
        health.record_success(fb.model)
    else:
        health.record_failure(fb.model)
    FEEDBACK_EVENTS.labels(fb.model, "success" if fb.success else "failure").inc()
    CIRCUIT_OPEN.labels(fb.model).set(
        1.0 if health.state(fb.model) == CircuitState.OPEN else 0.0
    )

    factor = None
    if fb.observed_latency_ms is not None and fb.predicted_latency_ms is not None:
        factor = calibration.record(
            fb.model, fb.predicted_latency_ms, fb.observed_latency_ms
        )

    return {
        "model": fb.model,
        "circuit_state": health.state(fb.model).value,
        "latency_factor": round(factor, 4) if factor is not None else None,
    }


@app.get("/models")
def models():
    catalog: ModelCatalog = _state["catalog"]  # type: ignore[assignment]
    return {"count": len(catalog), "models": [m.model_dump() for m in catalog]}


@app.get("/ops")
def ops():
    health: CircuitBreaker = _state["health"]  # type: ignore[assignment]
    calibration: LatencyCalibrator = _state["calibration"]  # type: ignore[assignment]
    budget: BudgetGovernor | None = _state.get("budget")  # type: ignore[assignment]
    return {
        "circuits": health.snapshot(),
        "latency_calibration": calibration.snapshot(),
        "budget": budget.status() if budget is not None else None,
    }


@app.get("/healthz")
def healthz():
    return {"status": "ok", "version": __version__}


@app.get("/readyz")
def readyz():
    ready = "engine" in _state
    return Response(
        content='{"ready": %s}' % ("true" if ready else "false"),
        media_type="application/json",
        status_code=200 if ready else 503,
    )


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
