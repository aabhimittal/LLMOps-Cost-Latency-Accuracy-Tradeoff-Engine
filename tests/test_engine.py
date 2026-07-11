from router.schemas import SLO, RetrievalDepth, RoutingRequest


def test_trivial_prompt_prefers_cheap_model(engine):
    decision = engine.route(RoutingRequest(prompt="What is the capital of France?"))
    # A trivial lookup should not be routed to the frontier model.
    assert decision.selected_model in {"cheap", "mid"}
    assert decision.slo_met


def test_tight_latency_budget_excludes_slow_models(engine):
    decision = engine.route(
        RoutingRequest(
            prompt="Quick fact please",
            max_output_tokens=200,
            slo=SLO(max_latency_ms=200),
        )
    )
    assert decision.estimated_latency_ms <= 200
    assert decision.slo_met


def test_tight_cost_budget_is_respected(engine):
    decision = engine.route(
        RoutingRequest(
            prompt="Summarize this",
            max_output_tokens=500,
            slo=SLO(max_cost_usd=0.001),
        )
    )
    assert decision.estimated_cost_usd <= 0.001
    assert decision.slo_met


def test_high_accuracy_requirement_picks_stronger_model(engine):
    decision = engine.route(
        RoutingRequest(
            prompt=(
                "Design and analyze a distributed rate limiter, explain the "
                "trade-offs step by step and compare three approaches."
            ),
            slo=SLO(min_accuracy=0.90, accuracy_weight=2.0),
        )
    )
    assert decision.selected_model == "frontier"
    assert decision.estimated_accuracy >= 0.90


def test_infeasible_slo_returns_least_bad_and_flags_breach(engine):
    decision = engine.route(
        RoutingRequest(
            prompt="Anything",
            slo=SLO(max_cost_usd=0.0, max_latency_ms=1.0),  # impossible
        )
    )
    assert decision.slo_met is False
    assert "least-bad" in decision.rationale


def test_cost_weight_shifts_choice_cheaper(engine):
    prompt = "Explain the CAP theorem and its practical trade-offs."
    quality_first = engine.route(
        RoutingRequest(prompt=prompt, slo=SLO(accuracy_weight=3.0, cost_weight=0.1))
    )
    cost_first = engine.route(
        RoutingRequest(prompt=prompt, slo=SLO(accuracy_weight=0.1, cost_weight=3.0))
    )
    cheaper = {"cheap", "mid"}
    assert cost_first.estimated_cost_usd <= quality_first.estimated_cost_usd
    assert cost_first.selected_model in cheaper


def test_retrieval_depth_scales_with_complexity(engine):
    trivial = engine.route(RoutingRequest(prompt="hi"))
    complex_ = engine.route(
        RoutingRequest(
            prompt=(
                "Analyze and design an optimized retrieval strategy; explain "
                "why, and compare the trade-offs step by step in detail."
            )
        )
    )
    assert trivial.retrieval_depth == RetrievalDepth.NONE
    assert complex_.retrieval_depth in (
        RetrievalDepth.STANDARD,
        RetrievalDepth.DEEP,
    )


def test_candidates_are_sorted_by_utility(engine):
    decision = engine.route(RoutingRequest(prompt="Explain gradient descent"))
    utils = [c.utility for c in decision.candidates]
    assert utils == sorted(utils, reverse=True)
