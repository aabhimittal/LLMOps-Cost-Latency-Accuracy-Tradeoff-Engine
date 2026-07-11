"""Prompt complexity estimation.

The router needs a cheap, deterministic signal of how "hard" a prompt is so it
can avoid paying for a frontier model on a trivial lookup. This module uses a
transparent heuristic rather than a model call — it must run in the hot path in
well under a millisecond and be fully explainable to a CFO reviewing spend.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schemas import ComplexityTier

# Signals that a prompt requires multi-step reasoning or specialised capability.
_REASONING_TERMS = (
    "explain",
    "why",
    "prove",
    "derive",
    "analyze",
    "analyse",
    "compare",
    "trade-off",
    "tradeoff",
    "design",
    "architect",
    "optimize",
    "optimise",
    "debug",
    "refactor",
    "step by step",
    "step-by-step",
    "reason",
    "strategy",
    "implications",
)

_CODE_HINTS = re.compile(
    r"```|def\s+\w+\s*\(|class\s+\w+|import\s+\w+|SELECT\s+.+\s+FROM|</?\w+>",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ComplexitySignal:
    score: float  # continuous complexity in [0, 1]
    tier: ComplexityTier
    features: dict[str, float]


def _word_count(text: str) -> int:
    return len(re.findall(r"\w+", text))


def estimate_complexity(prompt: str) -> ComplexitySignal:
    """Return a continuous complexity score and the bucketed tier.

    The score is a weighted blend of length, reasoning-term density, presence of
    code, and the number of distinct questions. Each feature is normalised to
    [0, 1] so the weights are directly interpretable.
    """

    text = prompt.strip()
    lower = text.lower()
    words = _word_count(text)

    # Length: saturates around a long, detailed prompt (~400 words).
    length_feat = min(words / 400.0, 1.0)

    # Reasoning density: fraction of reasoning terms present, capped. Reasoning
    # intent is the strongest difficulty signal, so it saturates quickly (3
    # distinct terms is already a clearly reasoning-heavy prompt).
    hits = sum(1 for term in _REASONING_TERMS if term in lower)
    reasoning_feat = min(hits / 3.0, 1.0)

    # Code presence is a strong signal of a capability-sensitive task.
    code_feat = 1.0 if _CODE_HINTS.search(text) else 0.0

    # Multiple questions / imperative clauses raise complexity.
    question_feat = min(text.count("?") / 3.0, 1.0)

    features = {
        "length": length_feat,
        "reasoning": reasoning_feat,
        "code": code_feat,
        "questions": question_feat,
    }

    score = (
        0.25 * length_feat
        + 0.45 * reasoning_feat
        + 0.20 * code_feat
        + 0.10 * question_feat
    )
    score = max(0.0, min(1.0, score))

    return ComplexitySignal(score=score, tier=_score_to_tier(score), features=features)


def _score_to_tier(score: float) -> ComplexityTier:
    if score < 0.20:
        return ComplexityTier.TRIVIAL
    if score < 0.45:
        return ComplexityTier.SIMPLE
    if score < 0.68:
        return ComplexityTier.MODERATE
    return ComplexityTier.COMPLEX
