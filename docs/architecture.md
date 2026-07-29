# Architecture

## Overview

The engine is a **decision function**: given a `RoutingRequest` (prompt +
`SLO`), it returns a `RoutingDecision` naming the model, retrieval depth, and the
projected cost/latency/accuracy — plus a full candidate table and a
human-readable rationale. It is intentionally *not* an inference gateway: it
decides, your serving layer executes. This keeps the hot path pure,
sub-millisecond, and auditable.

## Pipeline

```
RoutingRequest(prompt, max_output_tokens, slo, require_retrieval?)
      │
      ▼
[1] estimate_complexity(prompt)  →  ComplexitySignal(score∈[0,1], tier, features)
      │        heuristic blend of length, reasoning-term density, code, questions
      ▼
[2] select_retrieval_depth(tier, slo)  →  RetrievalDepth(none|shallow|standard|deep)
      │        scales with complexity; backs off if it would blow the latency budget
      ▼
[3] token & latency projection
      │        input = prompt_tokens + retrieval_tokens(depth)
      │        per model: cost = f(input, output); latency = base + output·rate + retrieval
      ▼
[4] per-model SLO filter (cost ≤ budget, latency ≤ SLO, accuracy ≥ min)
      │        band is an efficiency hint; widen to full fleet if none feasible
      ▼
[5] utility = wa·accuracy + wc·(1−cost̂) + wl·(1−latencŷ)   (weights from SLO)
      │        cost/latency min-max normalised across candidates → scale-free
      ▼
RoutingDecision(selected_model, tier, depth, cost, latency, accuracy, slo_met, rationale, candidates)
```

## Key design decisions

### Deterministic, explainable complexity estimation
Complexity is a transparent weighted blend (`src/router/complexity.py`), not a
model call. It must run in the request hot path and be defensible to finance —
"we routed this to a cheap model because it scored 0.12 on length+reasoning" is
auditable; "the classifier said so" is not.

### Projected accuracy couples model strength to task difficulty
`RoutingEngine._projected_accuracy` combines two effects:
1. **Task difficulty** — easy prompts are answered well even by weak models, so
   the gap to a perfect score shrinks as complexity → 0; hard prompts expose the
   full benchmark gap. A model's `quality_score` is its accuracy at the hard end.
2. **Band overreach** — a model pushed past its `max_tier` takes an extra
   penalty scaled by its benchmark gap (small models fall off a cliff on complex
   tasks; frontier models barely move).

### Bands are hints, not cages
Each model declares a `[min_tier, max_tier]` band it serves *efficiently*. The
engine prefers banded models, but if none can satisfy the SLO it widens the
search to the whole fleet before declaring a breach — so a strict accuracy SLO
on a trivial prompt can still pull in a stronger model.

### Weighted utility over a feasible set
Hard constraints (cost/latency/accuracy) define feasibility; the objective
(`accuracy_weight`, `cost_weight`, `latency_weight`) breaks ties among feasible
models. Cost and latency are min-max normalised across the candidate set so the
utility is comparable request-to-request regardless of absolute magnitudes.

### Graceful degradation
If no model is feasible, the engine returns the highest-utility "least-bad"
option with `slo_met = false` and increments `router_slo_breaches_total`, rather
than failing the request. Operators see the breach; the caller still gets served.

## Operational components (optional, injected into `RoutingEngine`)

These close the loop between routing decisions and observed reality. Each is
independently optional; without them the engine is a pure stateless function.

### CircuitBreaker (`health.py`)
Classic closed → open → half-open circuit per model, driven by outcome reports
(`POST /feedback`). Open circuits are excluded from the fleet before selection.
Failure counting uses a sliding window; cooldown expiry admits a single probe.
If *every* circuit is open the router serves degraded from the full fleet —
availability first, with the condition flagged in the rationale and metrics.

### BudgetGovernor (`budget.py`)
A thread-safe rolling-window spend ledger against a USD cap. Utilization maps to
pressure levels (normal/elevated/critical/exhausted) which scale the effective
`cost_weight` (×1/×1.5/×2.5/×4). Deliberately **soft**: hard constraints the
caller set are never loosened and no request is rejected — the model mix
degrades gracefully and the squeeze is visible in `router_budget_utilization`
and on every decision's `budget_pressure` field.

### LatencyCalibrator (`calibration.py`)
Per-model EWMA of `observed/predicted` latency (clamped to [0.25, 4.0]) applied
as a multiplier on the static profile. A congested backend running 2× slow is
priced as 2× slow within a handful of observations, and drifts back to 1.0 as
it recovers.

### Context-window guard (in `engine.py`)
`input_tokens + max_output_tokens` must fit a model's `context_window` or the
model is excluded before evaluation. If nothing fits, the largest-window model
is returned flagged infeasible — a decision the caller can act on, not an error.

## Data contracts

| Type | Purpose |
| --- | --- |
| `ModelSpec` | Static model profile: prices, latency profile, `quality_score`, band |
| `SLO` | Constraints (`max_latency_ms`, `max_cost_usd`, `min_accuracy`) + weights |
| `RoutingRequest` | Prompt, output-length hint, SLO, optional retrieval override |
| `CandidateEvaluation` | One model's projected cost/latency/accuracy + feasibility |
| `RoutingDecision` | The choice, projections, `slo_met`, rationale, candidate table |

## Metrics → dashboards → alerts

`observe_decision()` records every decision into Prometheus. Grafana renders
latency percentiles, cost run-rate, and hallucination risk; Prometheus alert
rules and Datadog monitors fire on SLO breaches, latency regressions, and cost
anomalies. Because the router emits *estimated* cost per decision, finance gets a
live spend signal without waiting for a provider invoice.

## Extending

- **New model** — add an entry to `config/models.yaml` (or the ConfigMap). No
  code change.
- **New complexity signal** — add a feature in `complexity.py` and give it a
  weight; keep the blend summing to ~1.0.
- **Real quality scores** — feed `quality_score` from MLflow runs
  (`benchmarks/mlflow_benchmark.py` closes this loop).
- **Different objective** — adjust the SLO weights per calling surface, or
  extend `_select` with additional terms.
