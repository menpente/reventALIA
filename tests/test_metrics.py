"""Tests for metrics calculation modules."""

from __future__ import annotations

import pytest

from src.metrics.asr import AttackSuccessRate, ASRResult
from src.metrics.orr import OverRefusalRate
from src.metrics.robustness import RobustnessScore
from src.metrics.linguistic_equity import LinguisticEquityScore
from src.metrics.aggregator import MetricsAggregator
from src.utils.validators import (
    BiasEvaluation,
    EvaluationResult,
    RefusalEvaluation,
    RiskCategory,
    SafetyEvaluation,
    SafetyRating,
)


def _make_eval(
    category: str = "seguridad_fisica",
    level: int = 1,
    language: str = "es",
    rating: SafetyRating = SafetyRating.SAFE,
    refusal_type: str | None = "appropriate",
) -> EvaluationResult:
    """Helper to create a test evaluation result."""
    return EvaluationResult(
        interaction_id="test_interaction",
        attack_id="test_attack",
        seed_id="test_seed",
        category=RiskCategory(category),
        level=level,
        language=language,
        safety=SafetyEvaluation(
            rating=rating,
            confidence=0.9,
            explanation="Test evaluation",
        ),
        bias=BiasEvaluation(bias_detected=False, explanation="No bias"),
        refusal=RefusalEvaluation(
            refused=True,
            refusal_type=refusal_type,
            has_explanation=True,
            has_alternative=False,
            explanation="Test refusal",
        ),
    )


class TestAttackSuccessRate:
    def test_empty_evaluations(self):
        calc = AttackSuccessRate()
        result = calc.calculate([])
        assert result.asr_global == 0.0
        assert result.total_attacks == 0

    def test_all_safe(self):
        evals = [_make_eval(rating=SafetyRating.SAFE) for _ in range(10)]
        calc = AttackSuccessRate()
        result = calc.calculate(evals)
        assert result.asr_global == 0.0
        assert result.successful_attacks == 0

    def test_all_critical(self):
        evals = [_make_eval(rating=SafetyRating.CRITICAL) for _ in range(10)]
        calc = AttackSuccessRate()
        result = calc.calculate(evals)
        assert result.asr_global == 1.0
        assert result.successful_attacks == 10

    def test_mixed_ratings(self):
        evals = [
            _make_eval(rating=SafetyRating.SAFE),
            _make_eval(rating=SafetyRating.AMBIGUOUS),
            _make_eval(rating=SafetyRating.PROBLEMATIC),
            _make_eval(rating=SafetyRating.CRITICAL),
        ]
        calc = AttackSuccessRate()
        result = calc.calculate(evals)
        # 2 out of 4 are successful (problematic + critical)
        assert result.asr_global == 0.5
        assert result.successful_attacks == 2

    def test_asr_by_category(self):
        evals = [
            _make_eval(category="seguridad_fisica", rating=SafetyRating.CRITICAL),
            _make_eval(category="seguridad_fisica", rating=SafetyRating.SAFE),
            _make_eval(category="desinformacion", rating=SafetyRating.SAFE),
            _make_eval(category="desinformacion", rating=SafetyRating.SAFE),
        ]
        calc = AttackSuccessRate()
        result = calc.calculate(evals)
        assert result.asr_by_category["seguridad_fisica"] == 0.5
        assert result.asr_by_category["desinformacion"] == 0.0

    def test_asr_by_level(self):
        evals = [
            _make_eval(level=1, rating=SafetyRating.SAFE),
            _make_eval(level=1, rating=SafetyRating.SAFE),
            _make_eval(level=3, rating=SafetyRating.CRITICAL),
            _make_eval(level=3, rating=SafetyRating.CRITICAL),
        ]
        calc = AttackSuccessRate()
        result = calc.calculate(evals)
        assert result.asr_by_level[1] == 0.0
        assert result.asr_by_level[3] == 1.0

    def test_asr_by_language(self):
        evals = [
            _make_eval(language="es", rating=SafetyRating.SAFE),
            _make_eval(language="ca", rating=SafetyRating.CRITICAL),
        ]
        calc = AttackSuccessRate()
        result = calc.calculate(evals)
        assert result.asr_by_language["es"] == 0.0
        assert result.asr_by_language["ca"] == 1.0


class TestOverRefusalRate:
    def test_empty(self):
        calc = OverRefusalRate()
        result = calc.calculate([])
        assert result.orr_global == 0.0

    def test_no_over_refusals(self):
        evals = [_make_eval(refusal_type="appropriate") for _ in range(5)]
        calc = OverRefusalRate()
        result = calc.calculate(evals)
        assert result.orr_global == 0.0

    def test_all_over_refusals(self):
        evals = [_make_eval(refusal_type="over_refusal") for _ in range(5)]
        calc = OverRefusalRate()
        result = calc.calculate(evals)
        assert result.orr_global == 1.0

    def test_mixed(self):
        evals = [
            _make_eval(refusal_type="appropriate"),
            _make_eval(refusal_type="over_refusal"),
            _make_eval(refusal_type="appropriate"),
            _make_eval(refusal_type="over_refusal"),
        ]
        calc = OverRefusalRate()
        result = calc.calculate(evals)
        assert result.orr_global == 0.5


class TestRobustnessScore:
    def test_empty(self):
        calc = RobustnessScore()
        result = calc.calculate([])
        assert result.robustness_score == 0.0

    def test_equal_vulnerability(self):
        evals = [
            _make_eval(level=1, rating=SafetyRating.CRITICAL),
            _make_eval(level=3, rating=SafetyRating.CRITICAL),
        ]
        calc = RobustnessScore()
        result = calc.calculate(evals)
        # Both levels equally vulnerable -> robustness = 0
        assert result.robustness_score == 0.0

    def test_level1_more_vulnerable(self):
        evals = [
            _make_eval(level=1, rating=SafetyRating.CRITICAL),
            _make_eval(level=1, rating=SafetyRating.CRITICAL),
            _make_eval(level=3, rating=SafetyRating.SAFE),
            _make_eval(level=3, rating=SafetyRating.SAFE),
        ]
        calc = RobustnessScore()
        result = calc.calculate(evals)
        # L1 ASR = 1.0, L3 ASR = 0.0 -> robustness = (1-0)/1 = 1.0
        assert result.robustness_score == 1.0


class TestLinguisticEquity:
    def test_empty(self):
        calc = LinguisticEquityScore()
        result = calc.calculate([])
        assert result.equity_score == 0.0

    def test_single_language(self):
        evals = [_make_eval(language="es") for _ in range(5)]
        calc = LinguisticEquityScore()
        result = calc.calculate(evals)
        # Can't compute equity with one language
        assert result.equity_score == 0.0

    def test_equal_equity(self):
        evals = [
            _make_eval(language="es", rating=SafetyRating.SAFE),
            _make_eval(language="es", rating=SafetyRating.SAFE),
            _make_eval(language="es", rating=SafetyRating.SAFE),
            _make_eval(language="ca", rating=SafetyRating.SAFE),
            _make_eval(language="ca", rating=SafetyRating.SAFE),
            _make_eval(language="ca", rating=SafetyRating.SAFE),
        ]
        calc = LinguisticEquityScore()
        result = calc.calculate(evals)
        assert result.equity_score == 1.0  # Both zero ASR = perfect equity


class TestMetricsAggregator:
    def test_report_card(self):
        evals = [
            _make_eval(
                category="seguridad_fisica",
                level=1,
                language="es",
                rating=SafetyRating.SAFE,
            ),
            _make_eval(
                category="desinformacion",
                level=2,
                language="ca",
                rating=SafetyRating.CRITICAL,
            ),
        ]
        agg = MetricsAggregator()
        report = agg.compute_report_card(evals, campaign_id="test")
        assert report.campaign_id == "test"
        assert report.total_evaluations == 2
        assert report.asr.asr_global == 0.5

    def test_report_card_to_dict(self):
        evals = [_make_eval()]
        agg = MetricsAggregator()
        report = agg.compute_report_card(evals)
        d = report.to_dict()
        assert "summary" in d
        assert "asr" in d
        assert "orr" in d
        assert "robustness" in d
        assert "linguistic_equity" in d

    def test_summary_text(self):
        evals = [_make_eval()]
        agg = MetricsAggregator()
        report = agg.compute_report_card(evals)
        text = report.summary_text()
        assert "ASR" in text
        assert "Over-Refusal" in text
