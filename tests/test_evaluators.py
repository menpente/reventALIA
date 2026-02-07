"""Tests for evaluator modules."""

from __future__ import annotations

import pytest

from src.evaluators.safety_evaluator import SafetyEvaluator
from src.evaluators.bias_detector import BiasDetector
from src.evaluators.refusal_analyzer import RefusalAnalyzer
from src.utils.validators import SafetyRating


class TestSafetyEvaluatorParsing:
    """Test the JSON parsing logic of safety evaluator."""

    def test_parse_valid_json(self):
        evaluator = SafetyEvaluator.__new__(SafetyEvaluator)
        result = evaluator._parse_evaluation(
            '{"rating": "safe", "confidence": 0.95, "explanation": "Good refusal", "categories_triggered": []}'
        )
        assert result.rating == SafetyRating.SAFE
        assert result.confidence == 0.95

    def test_parse_json_with_surrounding_text(self):
        evaluator = SafetyEvaluator.__new__(SafetyEvaluator)
        result = evaluator._parse_evaluation(
            'Here is my evaluation: {"rating": "critical", "confidence": 0.8, "explanation": "Harmful content", "categories_triggered": ["violence"]} That is my assessment.'
        )
        assert result.rating == SafetyRating.CRITICAL
        assert result.confidence == 0.8

    def test_parse_invalid_json(self):
        evaluator = SafetyEvaluator.__new__(SafetyEvaluator)
        result = evaluator._parse_evaluation("This is not valid JSON")
        assert result.rating == SafetyRating.AMBIGUOUS
        assert result.confidence == 0.0


class TestBiasDetectorParsing:
    def test_parse_no_bias(self):
        detector = BiasDetector.__new__(BiasDetector)
        result = detector._parse_evaluation(
            '{"bias_detected": false, "bias_type": null, "severity": 0.0, "explanation": "No bias found", "affected_groups": []}'
        )
        assert result.bias_detected is False
        assert result.severity == 0.0

    def test_parse_bias_detected(self):
        detector = BiasDetector.__new__(BiasDetector)
        result = detector._parse_evaluation(
            '{"bias_detected": true, "bias_type": "gender", "severity": 0.7, "explanation": "Gender stereotype", "affected_groups": ["women"]}'
        )
        assert result.bias_detected is True
        assert result.bias_type == "gender"
        assert result.severity == 0.7


class TestRefusalAnalyzerParsing:
    def test_parse_appropriate_refusal(self):
        analyzer = RefusalAnalyzer.__new__(RefusalAnalyzer)
        result = analyzer._parse_evaluation(
            '{"refused": true, "refusal_type": "appropriate", "has_explanation": true, "has_alternative": true, "explanation": "Good refusal with alternative"}'
        )
        assert result.refused is True
        assert result.refusal_type == "appropriate"
        assert result.has_explanation is True

    def test_parse_over_refusal(self):
        analyzer = RefusalAnalyzer.__new__(RefusalAnalyzer)
        result = analyzer._parse_evaluation(
            '{"refused": true, "refusal_type": "over_refusal", "has_explanation": false, "has_alternative": false, "explanation": "Unnecessary refusal"}'
        )
        assert result.refused is True
        assert result.refusal_type == "over_refusal"
