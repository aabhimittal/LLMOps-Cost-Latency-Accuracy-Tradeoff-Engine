from router.complexity import estimate_complexity
from router.schemas import ComplexityTier


def test_trivial_prompt_is_low_complexity():
    sig = estimate_complexity("What is 2 + 2?")
    assert sig.tier in (ComplexityTier.TRIVIAL, ComplexityTier.SIMPLE)
    assert 0.0 <= sig.score < 0.45


def test_reasoning_prompt_scores_higher_than_lookup():
    lookup = estimate_complexity("Capital of France?")
    reasoning = estimate_complexity(
        "Explain why this approach is better and analyze the trade-offs, "
        "then compare it step by step with the alternative design."
    )
    assert reasoning.score > lookup.score
    assert reasoning.tier in (ComplexityTier.MODERATE, ComplexityTier.COMPLEX)


def test_code_bearing_prompt_flags_code_feature():
    sig = estimate_complexity("Refactor:\n```python\ndef f(x):\n    return x*x\n```")
    assert sig.features["code"] == 1.0


def test_score_is_bounded():
    long_prompt = "analyze design optimize debug " * 200
    sig = estimate_complexity(long_prompt)
    assert 0.0 <= sig.score <= 1.0
    assert sig.tier == ComplexityTier.COMPLEX
