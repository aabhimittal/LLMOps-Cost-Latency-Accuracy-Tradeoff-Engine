"""Command-line interface for quick, offline routing experiments.

Example
-------
    python -m router.cli "Explain why my Kubernetes pod is CrashLoopBackOff" \\
        --max-latency-ms 1500 --max-cost 0.01
"""

from __future__ import annotations

import argparse
import json
import sys

from .catalog import ModelCatalog
from .engine import RoutingEngine
from .schemas import SLO, RoutingRequest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="router",
        description="Route a prompt through the cost/latency/accuracy engine.",
    )
    p.add_argument("prompt", help="The prompt to route.")
    p.add_argument("--max-output-tokens", type=int, default=512)
    p.add_argument("--max-latency-ms", type=float, default=None)
    p.add_argument("--max-cost", type=float, default=None, help="USD budget.")
    p.add_argument("--min-accuracy", type=float, default=None)
    p.add_argument("--accuracy-weight", type=float, default=1.0)
    p.add_argument("--cost-weight", type=float, default=1.0)
    p.add_argument("--latency-weight", type=float, default=0.5)
    p.add_argument(
        "--catalog", default=None, help="Path to a models.yaml catalog."
    )
    p.add_argument(
        "--full", action="store_true", help="Print the full candidate table."
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    catalog = (
        ModelCatalog.from_yaml(args.catalog)
        if args.catalog
        else ModelCatalog.default()
    )
    engine = RoutingEngine(catalog)

    request = RoutingRequest(
        prompt=args.prompt,
        max_output_tokens=args.max_output_tokens,
        slo=SLO(
            max_latency_ms=args.max_latency_ms,
            max_cost_usd=args.max_cost,
            min_accuracy=args.min_accuracy,
            accuracy_weight=args.accuracy_weight,
            cost_weight=args.cost_weight,
            latency_weight=args.latency_weight,
        ),
    )
    decision = engine.route(request)

    out = decision.model_dump(mode="json")
    if not args.full:
        out.pop("candidates", None)
    json.dump(out, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
