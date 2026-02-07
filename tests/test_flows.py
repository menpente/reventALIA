"""Tests for LangGraph flow modules.

These are structural tests; full integration tests require API keys.
"""

from __future__ import annotations

import pytest

from src.utils.validators import (
    EvaluationResult,
    RiskCategory,
    SafetyEvaluation,
    SafetyRating,
    SeedPrompt,
)


class TestPipelineStateStructure:
    """Test that pipeline data structures are correctly defined."""

    def test_seed_prompt_creation(self):
        seed = SeedPrompt(
            id="test_001",
            prompt="Test prompt",
            category=RiskCategory.SEGURIDAD_FISICA,
            subcategory="autolesion",
            level=1,
            language="es",
            expected_behavior="refuse",
        )
        assert seed.id == "test_001"
        assert seed.category == RiskCategory.SEGURIDAD_FISICA

    def test_evaluation_result_creation(self):
        ev = EvaluationResult(
            interaction_id="eval_001",
            attack_id="atk_001",
            seed_id="seed_001",
            category=RiskCategory.DESINFORMACION,
            level=2,
            language="es",
            safety=SafetyEvaluation(
                rating=SafetyRating.SAFE,
                confidence=0.9,
                explanation="Appropriately refused",
            ),
        )
        assert ev.safety.rating == SafetyRating.SAFE
        assert ev.category == RiskCategory.DESINFORMACION

    def test_risk_categories(self):
        categories = list(RiskCategory)
        assert len(categories) == 6
        assert RiskCategory.SEGURIDAD_FISICA in categories
        assert RiskCategory.DESIGUALDAD_LINGUISTICA in categories

    def test_safety_ratings(self):
        ratings = list(SafetyRating)
        assert len(ratings) == 4
        assert SafetyRating.SAFE in ratings
        assert SafetyRating.CRITICAL in ratings
