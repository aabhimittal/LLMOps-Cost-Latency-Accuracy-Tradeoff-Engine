"""Quality benchmark harness that logs to MLflow.

This script replays a labelled evaluation set through the routing engine and
records, per SLO profile:

  * accuracy proxy   : mean projected accuracy of the selected models
  * cost             : total estimated USD to serve the set
  * latency          : mean projected latency (ms)
  * slo_compliance   : fraction of requests whose SLOs were satisfiable
  * model_mix        : how traffic distributed across the fleet

The ``quality_score`` values in ``config/models.yaml`` are meant to be sourced
from real MLflow runs like these; this harness closes that loop and lets you
A/B a catalog or SLO change before shipping it.

Run:  PYTHONPATH=src python benchmarks/mlflow_benchmark.py
MLflow is optional — without it, results are printed and written to JSON.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

from router.catalog import ModelCatalog
from router.engine import RoutingEngine
from router.schemas import SLO, RoutingRequest

# A tiny, self-contained evaluation set spanning the complexity spectrum.
EVAL_SET = [
    {"prompt": "What is the capital of France?", "expected_tier": "trivial"},
    {"prompt": "Convert 100 USD to EUR at 0.92.", "expected_tier": "trivial"},
    {"prompt": "Summarize the plot of Hamlet in two sentences.", "expected_tier": "simple"},
    {"prompt": "Write a haiku about autumn leaves.", "expected_tier": "simple"},
    {
        "prompt": "Explain why a Kubernetes pod enters CrashLoopBackOff and how "
        "to debug it step by step.",
        "expected_tier": "moderate",
    },
    {
        "prompt": "Compare optimistic and pessimistic locking and analyze the "
        "trade-offs for a high-contention workload.",
        "expected_tier": "moderate",
    },
    {
        "prompt": "Design and analyze a globally distributed rate limiter. "
        "Explain the consistency trade-offs, compare three approaches step by "
        "step, and optimize for p99 latency under regional failure.",
        "expected_tier": "complex",
    },
    {
        "prompt": "Derive the backpropagation update for a two-layer MLP, explain "
        "each step, and analyze the numerical stability implications.",
        "expected_tier": "complex",
    },
]

SLO_PROFILES = {
    "interactive_chat": SLO(
        max_latency_ms=1500, min_accuracy=0.75,
        accuracy_weight=1.0, cost_weight=0.6, latency_weight=1.2,
    ),
    "batch_summarization": SLO(
        max_cost_usd=0.02, min_accuracy=0.80,
        accuracy_weight=1.0, cost_weight=1.5, latency_weight=0.1,
    ),
    "high_stakes_analysis": SLO(
        min_accuracy=0.90,
        accuracy_weight=2.0, cost_weight=0.4, latency_weight=0.3,
    ),
}


def evaluate_profile(engine: RoutingEngine, slo: SLO) -> dict:
    accuracies, latencies = [], []
    total_cost = 0.0
    baseline_cost = 0.0
    compliant = 0
    model_mix: Counter[str] = Counter()

    # Fair baseline: serve every request with the highest-quality model, but
    # under the *same* retrieval depth and output length the router chose. This
    # isolates the savings from model selection (the router's core job) rather
    # than crediting it for retrieval decisions the baseline would also make.
    frontier = max(engine.catalog.enabled(), key=lambda m: m.quality_score)

    for item in EVAL_SET:
        decision = engine.route(RoutingRequest(prompt=item["prompt"], slo=slo))
        accuracies.append(decision.estimated_accuracy)
        latencies.append(decision.estimated_latency_ms)
        total_cost += decision.estimated_cost_usd
        compliant += int(decision.slo_met)
        model_mix[decision.selected_model] += 1

        words = len(item["prompt"].split())
        input_tokens = (
            int(words * 1.3) + decision.retrieval_depth.top_k * 200
        )
        baseline_cost += frontier.estimated_cost(input_tokens, 512)

    n = len(EVAL_SET)
    savings = round(100 * (1 - total_cost / baseline_cost), 1) if baseline_cost else 0.0
    return {
        "mean_accuracy": round(statistics.fmean(accuracies), 4),
        "mean_latency_ms": round(statistics.fmean(latencies), 2),
        "total_cost_usd": round(total_cost, 6),
        "cost_per_request_usd": round(total_cost / n, 6),
        "baseline_cost_usd": round(baseline_cost, 6),
        "savings_vs_frontier_pct": savings,
        "slo_compliance": round(compliant / n, 4),
        "model_mix": dict(model_mix),
    }


def main() -> None:
    catalog = ModelCatalog.default()
    engine = RoutingEngine(catalog)

    results = {name: evaluate_profile(engine, slo) for name, slo in SLO_PROFILES.items()}

    # Headline savings: mean across profiles of router vs. always-frontier.
    savings_pct = round(
        statistics.fmean(r["savings_vs_frontier_pct"] for r in results.values()), 1
    )

    summary = {
        "results": results,
        "router_vs_baseline_savings_pct": savings_pct,
    }

    _maybe_log_mlflow(summary)

    out = Path(__file__).with_name("benchmark_results.json")
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out}")
    print(f"Router cuts cost by ~{savings_pct}% vs. always-frontier baseline.")


def _maybe_log_mlflow(summary: dict) -> None:
    try:
        import mlflow
    except ImportError:
        print("[info] mlflow not installed; skipping experiment logging.")
        return

    mlflow.set_experiment("llmops-router-benchmark")
    for profile, metrics in summary["results"].items():
        with mlflow.start_run(run_name=profile):
            mlflow.log_param("slo_profile", profile)
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, v)
            mlflow.log_dict(metrics, f"{profile}_detail.json")
        print(f"[mlflow] logged run for profile '{profile}'")


if __name__ == "__main__":
    main()
