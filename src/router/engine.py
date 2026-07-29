"""The core cost–latency–accuracy tradeoff engine.

Given a request and its SLOs, the engine:

1. Estimates prompt complexity.
2. Chooses a retrieval depth.
3. Projects cost, latency and accuracy for every eligible model.
4. Filters out models that violate hard SLO constraints.
5. Maximises a normalised utility (accuracy up, cost + latency down) over the
   feasible set — falling back to the least-bad option if none are feasible.

Every decision carries a human-readable rationale and the full candidate table
so operators (and CFOs) can audit why a given model was chosen.
"""

from __future__ import annotations

from .catalog import ModelCatalog
from .complexity import estimate_complexity
from .retrieval import (
    retrieval_input_tokens,
    retrieval_latency_ms,
    select_retrieval_depth,
)
from .schemas import (
    SLO,
    CandidateEvaluation,
    ModelSpec,
    RoutingDecision,
    RoutingRequest,
)

# Rough token estimate: ~1.3 tokens per whitespace word for English text.
_TOKENS_PER_WORD = 1.3


class RoutingEngine:
    def __init__(
        self,
        catalog: ModelCatalog,
        health=None,
        budget=None,
        calibration=None,
    ):
        """``health``, ``budget`` and ``calibration`` are optional operational
        components (:class:`~router.health.CircuitBreaker`,
        :class:`~router.budget.BudgetGovernor`,
        :class:`~router.calibration.LatencyCalibrator`). Absent, the engine
        behaves as a pure stateless decision function.
        """
        self.catalog = catalog
        self.health = health
        self.budget = budget
        self.calibration = calibration

    def route(self, request: RoutingRequest) -> RoutingDecision:
        # Budget pressure biases the objective toward cheaper models but never
        # loosens caller-set hard constraints.
        slo = self.budget.adjust(request.slo) if self.budget else request.slo

        signal = estimate_complexity(request.prompt)
        depth = select_retrieval_depth(signal.tier, slo, request.require_retrieval)

        prompt_tokens = self._estimate_prompt_tokens(request.prompt)
        input_tokens = prompt_tokens + retrieval_input_tokens(depth)
        output_tokens = request.max_output_tokens
        retr_latency = retrieval_latency_ms(depth)

        fleet = self.catalog.enabled()
        if not fleet:
            raise RuntimeError(
                "model catalog has no enabled models; cannot route"
            )

        notes: list[str] = []

        # Health filter: skip models with a tripped circuit. If *every* circuit
        # is open, serve degraded from the full fleet rather than failing —
        # availability first, and the breach is visible in metrics.
        if self.health is not None:
            healthy = [m for m in fleet if self.health.allow(m.name)]
            if healthy:
                if len(healthy) < len(fleet):
                    notes.append(
                        f"{len(fleet) - len(healthy)} model(s) excluded by "
                        "circuit breaker"
                    )
                fleet = healthy
            else:
                notes.append(
                    "all circuits open; serving degraded from full fleet"
                )

        # Context-window guard: a model whose window cannot physically fit the
        # request must not be selected, however attractive its projections.
        total_tokens = input_tokens + output_tokens
        fits = [m for m in fleet if total_tokens <= m.context_window]
        if not fits:
            # Nothing fits: keep the largest-window model so the caller gets a
            # decision (flagged infeasible) instead of an error.
            fits = [max(fleet, key=lambda m: m.context_window)]
            notes.append(
                f"request of ~{total_tokens} tokens exceeds every context "
                "window; selected largest-window model"
            )
        fleet = fits

        eligible = [
            m for m in self.catalog.eligible_for_tier(signal.tier) if m in fleet
        ] or fleet

        def evaluate(models):
            return [
                self._evaluate(
                    model,
                    slo,
                    signal.score,
                    input_tokens,
                    output_tokens,
                    retr_latency,
                )
                for model in models
            ]

        candidates = evaluate(eligible)

        # The complexity band is an efficiency hint, not a hard cage. If no
        # banded model can satisfy the SLO, widen the search to the whole fleet
        # before declaring a breach — a strict accuracy SLO on a trivial prompt
        # should still be allowed to pull in a stronger (banded-out) model.
        if not any(c.feasible for c in candidates) and len(eligible) < len(fleet):
            candidates = evaluate(fleet)

        chosen, slo_met, rationale = self._select(candidates, slo)
        if notes:
            rationale += " [" + "; ".join(notes) + "]"

        if self.budget is not None:
            self.budget.record(chosen.estimated_cost_usd)

        return RoutingDecision(
            selected_model=chosen.model,
            complexity_tier=signal.tier,
            complexity_score=round(signal.score, 4),
            retrieval_depth=depth,
            estimated_cost_usd=round(chosen.estimated_cost_usd, 6),
            estimated_latency_ms=round(chosen.estimated_latency_ms, 2),
            estimated_accuracy=round(chosen.estimated_accuracy, 4),
            slo_met=slo_met,
            rationale=rationale,
            budget_pressure=(
                self.budget.pressure().value if self.budget else None
            ),
            candidates=sorted(candidates, key=lambda c: c.utility, reverse=True),
        )

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    @staticmethod
    def _estimate_prompt_tokens(prompt: str) -> int:
        words = len(prompt.split())
        return max(1, int(round(words * _TOKENS_PER_WORD)))

    def _evaluate(
        self,
        model: ModelSpec,
        slo: SLO,
        complexity_score: float,
        input_tokens: int,
        output_tokens: int,
        retrieval_latency_ms: float,
    ) -> CandidateEvaluation:
        cost = model.estimated_cost(input_tokens, output_tokens)
        # The calibration factor corrects the static profile toward observed
        # reality (a congested backend running 2x slow is priced as 2x slow).
        factor = (
            self.calibration.factor(model.name)
            if self.calibration is not None
            else 1.0
        )
        latency = (
            model.estimated_latency_ms(output_tokens) * factor
            + retrieval_latency_ms
        )
        accuracy = self._projected_accuracy(model, complexity_score)

        feasible = True
        reasons: list[str] = []
        if slo.max_cost_usd is not None and cost > slo.max_cost_usd:
            feasible = False
            reasons.append(f"cost ${cost:.4f} > budget ${slo.max_cost_usd:.4f}")
        if slo.max_latency_ms is not None and latency > slo.max_latency_ms:
            feasible = False
            reasons.append(
                f"latency {latency:.0f}ms > SLO {slo.max_latency_ms:.0f}ms"
            )
        if slo.min_accuracy is not None and accuracy < slo.min_accuracy:
            feasible = False
            reasons.append(
                f"accuracy {accuracy:.3f} < min {slo.min_accuracy:.3f}"
            )

        return CandidateEvaluation(
            model=model.name,
            estimated_cost_usd=cost,
            estimated_latency_ms=latency,
            estimated_accuracy=accuracy,
            utility=0.0,  # filled in during selection (needs the full set)
            feasible=feasible,
            reason="; ".join(reasons),
        )

    @staticmethod
    def _projected_accuracy(model: ModelSpec, complexity_score: float) -> float:
        """Effective accuracy of a model on a task of the given complexity.

        Two effects are combined:

        1. **Task difficulty.** Easy tasks are answered correctly even by weak
           models, so the gap to a perfect score shrinks as complexity → 0.
           Hard tasks expose the full benchmark gap. The model's
           ``quality_score`` is the accuracy at the hard end; on a trivial task
           the model does markedly better than its headline benchmark.
        2. **Band overreach.** A model asked to serve a tier beyond its
           ``max_tier`` band takes an additional penalty — small models degrade
           sharply past their comfort zone; frontier models barely move.
        """
        from .schemas import ComplexityTier

        gap = 1.0 - model.quality_score
        # Difficulty scaling in [0.4, 1.0]: even the easiest task exposes 40% of
        # the benchmark gap, the hardest exposes all of it.
        difficulty = 0.4 + 0.6 * complexity_score
        effective = 1.0 - gap * difficulty

        order = list(ComplexityTier)
        headroom = order.index(model.max_tier) / (len(order) - 1)
        overreach = max(0.0, complexity_score - headroom)
        effective -= overreach * gap * 0.8

        return max(0.0, min(1.0, effective))

    def _select(
        self, candidates: list[CandidateEvaluation], slo: SLO
    ) -> tuple[CandidateEvaluation, bool, str]:
        # Normalise cost & latency across the candidate set so the weighted
        # utility is scale-free and comparable request-to-request.
        costs = [c.estimated_cost_usd for c in candidates]
        lats = [c.estimated_latency_ms for c in candidates]
        cost_span = (min(costs), max(costs))
        lat_span = (min(lats), max(lats))

        w_sum = slo.accuracy_weight + slo.cost_weight + slo.latency_weight
        w_sum = w_sum or 1.0
        wa = slo.accuracy_weight / w_sum
        wc = slo.cost_weight / w_sum
        wl = slo.latency_weight / w_sum

        for c in candidates:
            cost_n = _norm(c.estimated_cost_usd, *cost_span)
            lat_n = _norm(c.estimated_latency_ms, *lat_span)
            # Accuracy up (good), cost & latency down (good).
            c.utility = round(
                wa * c.estimated_accuracy
                + wc * (1.0 - cost_n)
                + wl * (1.0 - lat_n),
                6,
            )

        feasible = [c for c in candidates if c.feasible]
        if feasible:
            best = max(feasible, key=lambda c: c.utility)
            rationale = (
                f"Selected '{best.model}': highest utility ({best.utility:.3f}) "
                f"among {len(feasible)} SLO-compliant model(s) "
                f"(est. ${best.estimated_cost_usd:.4f}, "
                f"{best.estimated_latency_ms:.0f}ms, "
                f"acc {best.estimated_accuracy:.3f})."
            )
            return best, True, rationale

        # No feasible model: pick the one that comes closest, prioritising the
        # highest utility. The caller is told the SLO could not be met.
        best = max(candidates, key=lambda c: c.utility)
        rationale = (
            f"No model met all SLO constraints; falling back to '{best.model}' "
            f"as the least-bad option ({best.reason})."
        )
        return best, False, rationale


def _norm(value: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return (value - lo) / (hi - lo)
