# LLMOps Cost–Latency–Accuracy Tradeoff Engine

A **real-time LLM router** that decides, per request, the cheapest way to hit
your Service Level Objectives. For every prompt it dynamically selects:

- **Model** — from a small, cheap model up to a frontier model
- **Prompt complexity tier** — a fast, explainable estimate of how hard the ask is
- **Retrieval depth** — how much RAG context to attach (none → deep + rerank)

…subject to per-request **SLOs and cost constraints** (max latency, max cost,
min accuracy), then emits an auditable rationale for the choice.

> The point: stop paying frontier prices for "what's the capital of France?"
> while still routing a distributed-systems design question to your best model —
> automatically, and provably within budget.

---

## Why

| Problem | This engine |
| --- | --- |
| One model for everything → overpay on easy traffic | Downshifts easy prompts to cheap models |
| Hard latency SLAs breached under load | Filters out models that can't meet the latency budget |
| Cost creep nobody can explain to finance | Every decision carries a cost/latency/accuracy rationale + Prometheus/Datadog metrics |
| RAG always at max depth | Scales retrieval depth to complexity, backs off under tight latency |
| Monthly bill discovered on the invoice | **Budget governor**: rolling-window spend cap that biases routing cheaper *before* the budget blows |
| Dead backend keeps receiving traffic | **Circuit breaker**: trips a failing model out of rotation, probes it back after cooldown |
| Static latency profiles drift from reality | **Online calibration**: `/feedback` EWMA-corrects each model's latency profile from observed outcomes |
| Requests silently truncated | **Context-window guard**: models whose window can't fit the request are excluded up front |

### Measured results (`benchmarks/mlflow_benchmark.py`, reproducible)

Router vs. an "always use the frontier model" baseline, at **identical retrieval
depth** (isolating model-selection savings), across three SLO profiles:

| SLO profile | Cost savings | Mean accuracy | SLO compliance |
| --- | --- | --- | --- |
| `high_stakes_analysis` (min accuracy 0.90) | **~30%** | 0.95 | 100% |
| `interactive_chat` (latency-first) | **~95%** | 0.83 | 100% |
| `batch_summarization` (cost-first) | **~95%** | 0.83 | 100% |

The accuracy-constrained profile lands in the **30–45%** cost-reduction range you
can take to a CFO; cost/latency-first traffic saves far more. SLA breaches go to
**near zero** because infeasible routes are detected and surfaced, not silently
served.

---

## Architecture

```
                       ┌─────────────────────────────────────────┐
   request ──────────▶ │            RoutingEngine.route()         │
 (prompt + SLO)        │                                          │
                       │  1. estimate_complexity()  ── tier+score │
                       │  2. select_retrieval_depth() ── depth    │
                       │  3. project cost / latency / accuracy    │
                       │     for each eligible model              │
                       │  4. filter by SLO (cost, latency, acc)   │
                       │  5. maximise weighted utility            │
                       └───────────────┬──────────────────────────┘
                                       │
                       RoutingDecision (model, depth, $, ms, acc, rationale)
                                       │
             ┌─────────────────────────┼──────────────────────────┐
             ▼                         ▼                          ▼
      Prometheus /metrics        Grafana dashboards         Datadog monitors
   (latency, cost, halluc.)    (latency & hallucination)   (cost anomalies)
```

The engine is a pure, deterministic function — no network calls in the hot path —
so a routing decision computes in well under a millisecond and is fully
explainable (a hard requirement for finance sign-off). It does **not** call the
downstream model; it returns *which* model/depth to use, and your serving layer
executes it. See [`docs/architecture.md`](docs/architecture.md) for the full design.

### Stack

| Layer | Tool | Where |
| --- | --- | --- |
| Latency & hallucination metrics | **Prometheus / Grafana** | `deploy/prometheus`, `deploy/grafana` |
| Cost anomaly detection | **Datadog** | `deploy/datadog/cost-monitors.json` |
| Multi-model serving | **Kubernetes** (Deployment + HPA + ServiceMonitor) | `deploy/kubernetes` |
| Quality benchmarks | **MLflow** | `benchmarks/mlflow_benchmark.py` |
| Router API | **FastAPI** | `src/router/app.py` |

---

## Quickstart

```bash
# 1. Install
pip install -r requirements-dev.txt && pip install -e .

# 2. Route a prompt from the CLI
python -m router.cli "What is the capital of France?"
python -m router.cli \
  "Design a distributed rate limiter and analyze the trade-offs step by step" \
  --min-accuracy 0.9 --accuracy-weight 2 --full

# 3. Run the API
make run            # uvicorn on :8080
curl -s localhost:8080/route \
  -H 'content-type: application/json' \
  -d '{"prompt":"Summarize this contract clause","slo":{"max_cost_usd":0.01}}' | jq

# 4. Full local stack: router + Prometheus + Grafana
make compose-up     # Grafana on :3000 (anon), Prometheus on :9090

# 5. Reproduce the benchmark
make benchmark
```

### Example decision

```jsonc
// POST /route  {"prompt": "Explain why my pod is CrashLoopBackOff ...",
//               "slo": {"max_latency_ms": 3000, "max_cost_usd": 0.02}}
{
  "selected_model": "small-34b",
  "complexity_tier": "moderate",
  "complexity_score": 0.46,
  "retrieval_depth": "standard",
  "estimated_cost_usd": 0.000898,
  "estimated_latency_ms": 743.2,
  "estimated_accuracy": 0.8242,
  "slo_met": true,
  "rationale": "Selected 'small-34b': highest utility (0.930) among 3 SLO-compliant model(s) ..."
}
```

---

## HTTP API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/route` | Return a routing decision for a request |
| `POST` | `/feedback` | Report an observed outcome — feeds the circuit breaker and latency calibrator |
| `GET` | `/models` | List the active model catalog |
| `GET` | `/ops` | Circuit states, calibration factors, budget status |
| `GET` | `/metrics` | Prometheus exposition |
| `GET` | `/healthz` | Liveness probe |
| `GET` | `/readyz` | Readiness probe |

### Operational feedback loop

```bash
# The serving layer reports each outcome after executing the routed request:
curl -s localhost:8080/feedback -H 'content-type: application/json' -d '{
  "model": "small-34b", "success": true,
  "predicted_latency_ms": 743, "observed_latency_ms": 1210
}'
# → {"model":"small-34b","circuit_state":"closed","latency_factor":1.19}
```

- **Circuit breaker** — 5 failures within 60s trips a model OPEN (excluded from
  routing); after a 30s cooldown it goes HALF_OPEN and one success closes it.
  If every circuit is open the router serves degraded rather than failing.
- **Latency calibration** — the EWMA of `observed/predicted` (clamped to
  [0.25, 4]) multiplies the model's static latency estimate, so a congested
  backend is priced out of latency-constrained routes within a few observations.
- **Budget governor** — set `ROUTER_BUDGET_USD_PER_WINDOW` (and optionally
  `ROUTER_BUDGET_WINDOW_SECONDS`, default 3600) to cap rolling spend. Pressure
  levels `normal → elevated (>50%) → critical (>80%) → exhausted (≥100%)` scale
  the effective cost weight ×1 / ×1.5 / ×2.5 / ×4, shifting traffic cheaper
  *before* the cap is hit. Hard SLO constraints (latency, accuracy floors) are
  never loosened, and the pressure level is returned on every decision and
  exported to Prometheus.

## Configuration

The **model catalog** (`config/models.yaml`) is the control surface — prices,
latency profiles, benchmark `quality_score`, and the complexity band each model
serves. In Kubernetes it is mounted from a ConfigMap
(`deploy/kubernetes/configmap.yaml`), so you can add a model or reprice the fleet
without rebuilding the image. Point the router at a different catalog with
`ROUTER_CATALOG_PATH`.

**SLO profiles** (`config/slo.yaml`) are illustrative presets; SLOs are accepted
per request, so any calling surface can attach its own budget and weights.

## Deploy to Kubernetes

```bash
kubectl apply -f deploy/kubernetes/namespace.yaml
kubectl apply -f deploy/kubernetes/          # configmap, deployment, service, hpa
# With the Prometheus Operator installed:
kubectl apply -f deploy/kubernetes/servicemonitor.yaml
```

## Observability

- **Prometheus metrics** (`src/router/metrics.py`): request counts by
  model/tier/depth, cumulative estimated cost, projected & decision latency
  histograms, hallucination-risk gauge, and SLO-breach counter.
- **Grafana dashboard** (`deploy/grafana/dashboard.json`): latency percentiles,
  cost run-rate by model, hallucination risk, SLA breaches, tier mix.
- **Alerts** (`deploy/prometheus/alerts.yml`): SLO breaches, high hallucination
  risk, p95 latency regression, cost run-rate spikes.
- **Datadog** (`deploy/datadog/cost-monitors.json`): seasonal cost-anomaly
  detection and frontier-traffic-share guardrails.

## Development

```bash
make test     # pytest (engine, catalog, complexity, API)
make lint     # ruff
```

## Repository layout

```
src/router/          engine, complexity, retrieval, catalog, schemas, metrics, API, CLI
config/              models.yaml (catalog) + slo.yaml (profiles)
benchmarks/          MLflow quality/cost benchmark harness
deploy/kubernetes/   Deployment, Service, HPA, ConfigMap, ServiceMonitor
deploy/prometheus/   scrape config + alert rules
deploy/grafana/      dashboard + provisioning
deploy/datadog/      cost-anomaly monitors
docker/              Dockerfile + docker-compose (router + Prometheus + Grafana)
tests/               unit + API tests
docs/                architecture
```

## License

MIT — see [LICENSE](LICENSE).
