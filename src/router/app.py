"""FastAPI application exposing the routing engine.

Endpoints
---------
- ``POST /route``       : return a routing decision for a request.
- ``GET  /models``      : list the active model catalog.
- ``GET  /healthz``     : liveness probe.
- ``GET  /readyz``      : readiness probe (catalog loaded).
- ``GET  /metrics``     : Prometheus exposition format.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import __version__
from .catalog import ModelCatalog
from .engine import RoutingEngine
from .metrics import observe_decision
from .schemas import RoutingDecision, RoutingRequest

_state: dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    catalog = ModelCatalog.default()
    _state["catalog"] = catalog
    _state["engine"] = RoutingEngine(catalog)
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
    return decision


@app.get("/models")
def models():
    catalog: ModelCatalog = _state["catalog"]  # type: ignore[assignment]
    return {"count": len(catalog), "models": [m.model_dump() for m in catalog]}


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
