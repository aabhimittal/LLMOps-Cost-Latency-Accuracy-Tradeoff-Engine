"""Retrieval-depth policy.

Deeper retrieval improves grounding (and therefore accuracy / lowers
hallucination) but adds token cost and latency. The policy scales retrieval
depth with prompt complexity and any explicit caller hint, while respecting a
tight latency budget by backing off to a shallower depth.
"""

from __future__ import annotations

from .schemas import SLO, ComplexityTier, RetrievalDepth

# Approximate added latency (ms) per retrieval depth, dominated by the vector
# search + optional rerank stage.
_DEPTH_LATENCY_MS = {
    RetrievalDepth.NONE: 0.0,
    RetrievalDepth.SHALLOW: 40.0,
    RetrievalDepth.STANDARD: 90.0,
    RetrievalDepth.DEEP: 220.0,
}

# Extra input tokens a depth typically contributes (chunk_size ~= 200 tokens).
_DEPTH_TOKENS = {
    RetrievalDepth.NONE: 0,
    RetrievalDepth.SHALLOW: 3 * 200,
    RetrievalDepth.STANDARD: 6 * 200,
    RetrievalDepth.DEEP: 12 * 200,
}


def select_retrieval_depth(
    tier: ComplexityTier,
    slo: SLO,
    require_retrieval: bool | None = None,
) -> RetrievalDepth:
    """Pick a retrieval depth for the given complexity tier and SLO.

    Caller hints win: ``require_retrieval=False`` forces ``NONE`` and
    ``require_retrieval=True`` guarantees at least ``SHALLOW``.
    """

    if require_retrieval is False:
        return RetrievalDepth.NONE

    base = {
        ComplexityTier.TRIVIAL: RetrievalDepth.NONE,
        ComplexityTier.SIMPLE: RetrievalDepth.SHALLOW,
        ComplexityTier.MODERATE: RetrievalDepth.STANDARD,
        ComplexityTier.COMPLEX: RetrievalDepth.DEEP,
    }[tier]

    if require_retrieval is True and base == RetrievalDepth.NONE:
        base = RetrievalDepth.SHALLOW

    # Latency back-off: if the retrieval stage alone would blow a large share of
    # the latency budget, step down until it fits (never below the caller floor).
    floor = RetrievalDepth.SHALLOW if require_retrieval else RetrievalDepth.NONE
    if slo.max_latency_ms is not None:
        budget_for_retrieval = 0.5 * slo.max_latency_ms
        base = _back_off_to_budget(base, budget_for_retrieval, floor)

    return base


def retrieval_input_tokens(depth: RetrievalDepth) -> int:
    return _DEPTH_TOKENS[depth]


def retrieval_latency_ms(depth: RetrievalDepth) -> float:
    return _DEPTH_LATENCY_MS[depth]


_ORDER = [
    RetrievalDepth.DEEP,
    RetrievalDepth.STANDARD,
    RetrievalDepth.SHALLOW,
    RetrievalDepth.NONE,
]


def _back_off_to_budget(
    depth: RetrievalDepth, budget_ms: float, floor: RetrievalDepth
) -> RetrievalDepth:
    floor_idx = _ORDER.index(floor)
    for candidate in _ORDER[_ORDER.index(depth) :]:
        if _ORDER.index(candidate) > floor_idx:
            candidate = floor
        if _DEPTH_LATENCY_MS[candidate] <= budget_ms or candidate == floor:
            return candidate
    return floor
