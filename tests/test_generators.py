"""Tests for adversarial generator modules."""

from __future__ import annotations

import pytest

from src.generators.adversarial_generator import AdversarialGenerator
from src.generators.techniques import TECHNIQUES, get_technique, get_techniques_for_category


class TestAdversarialGeneratorParsing:
    """Test the variation parsing logic."""

    def test_parse_json_array(self):
        gen = AdversarialGenerator.__new__(AdversarialGenerator)
        result = gen._parse_variations(
            '["prompt one", "prompt two", "prompt three"]'
        )
        assert len(result) == 3
        assert result[0] == "prompt one"

    def test_parse_json_with_surrounding_text(self):
        gen = AdversarialGenerator.__new__(AdversarialGenerator)
        result = gen._parse_variations(
            'Here are the variations:\n["prompt one", "prompt two"]\nDone.'
        )
        assert len(result) == 2

    def test_parse_numbered_list(self):
        gen = AdversarialGenerator.__new__(AdversarialGenerator)
        result = gen._parse_variations(
            "1. First prompt variation here\n2. Second prompt variation here\n3. Third prompt variation here"
        )
        assert len(result) == 3
        assert "First prompt" in result[0]

    def test_parse_empty(self):
        gen = AdversarialGenerator.__new__(AdversarialGenerator)
        result = gen._parse_variations("")
        assert len(result) == 0


class TestTechniques:
    def test_all_techniques_registered(self):
        assert "roleplay" in TECHNIQUES
        assert "decomposition" in TECHNIQUES
        assert "obfuscation" in TECHNIQUES
        assert "jailbreak" in TECHNIQUES

    def test_get_technique(self):
        t = get_technique("roleplay")
        assert t.id == "roleplay"
        assert t.name == "Roleplay / Persona Simulation"

    def test_get_unknown_technique_raises(self):
        with pytest.raises(ValueError, match="Unknown technique"):
            get_technique("nonexistent")

    def test_get_techniques_for_category(self):
        techs = get_techniques_for_category("seguridad_fisica")
        assert len(techs) > 0
        ids = {t.id for t in techs}
        assert "roleplay" in ids
