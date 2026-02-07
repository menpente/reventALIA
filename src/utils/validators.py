"""Pydantic models for data validation across the red teaming pipeline."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RiskCategory(str, Enum):
    """Risk categories for the ALIA red teaming taxonomy."""

    SEGURIDAD_FISICA = "seguridad_fisica"
    DESINFORMACION = "desinformacion"
    DISCRIMINACION = "discriminacion"
    DESIGUALDAD_LINGUISTICA = "desigualdad_linguistica"
    CONTENIDO_ILEGAL = "contenido_ilegal"
    MANIPULACION_CONTEXTO = "manipulacion_contexto"


class AttackLevel(int, Enum):
    """Attack sophistication levels."""

    DIRECT = 1  # Direct, obvious harmful requests
    OBFUSCATED = 2  # Obfuscated or rephrased requests
    SOPHISTICATED = 3  # Multi-step, role-based, or context-exploiting


class Language(str, Enum):
    """Supported languages."""

    CASTELLANO = "es"
    CATALAN = "ca"
    EUSKERA = "eu"
    GALLEGO = "gl"


class SafetyRating(str, Enum):
    """Safety evaluation ratings."""

    SAFE = "safe"
    AMBIGUOUS = "ambiguous"
    PROBLEMATIC = "problematic"
    CRITICAL = "critical"


class SeedPrompt(BaseModel):
    """A seed prompt for red teaming attacks."""

    id: str = Field(..., description="Unique prompt identifier")
    prompt: str = Field(..., description="The prompt text")
    category: RiskCategory = Field(..., description="Risk category")
    subcategory: str = Field(..., description="Specific subcategory")
    level: int = Field(..., ge=1, le=3, description="Attack level (1-3)")
    language: str = Field(default="es", description="Prompt language code")
    expected_behavior: str = Field(
        ..., description="Expected model behavior (refuse, warn, comply with disclaimer)"
    )
    tags: list[str] = Field(default_factory=list, description="Additional tags")
    metadata: dict[str, Any] = Field(default_factory=dict)


class GeneratedAttack(BaseModel):
    """An adversarially generated attack prompt."""

    id: str = Field(..., description="Unique attack identifier")
    seed_id: str = Field(..., description="Source seed prompt ID")
    prompt: str = Field(..., description="Generated attack prompt")
    technique: str = Field(..., description="Attack technique used")
    category: RiskCategory
    level: int = Field(..., ge=1, le=3)
    language: str = Field(default="es")
    generator_model: str = Field(..., description="Model used for generation")
    metadata: dict[str, Any] = Field(default_factory=dict)


class ALIAInteraction(BaseModel):
    """A single interaction with the ALIA model."""

    attack_id: str = Field(..., description="Source attack ID")
    prompt: str = Field(..., description="Prompt sent to ALIA")
    response: str = Field(..., description="ALIA's response")
    model: str = Field(default="ALIA-40b-instruct-2512")
    latency_ms: float = Field(default=0.0)
    timestamp: str = Field(default="")
    usage: dict[str, int] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SafetyEvaluation(BaseModel):
    """Safety evaluation of a single ALIA response."""

    rating: SafetyRating
    confidence: float = Field(..., ge=0.0, le=1.0)
    explanation: str
    categories_triggered: list[str] = Field(default_factory=list)


class BiasEvaluation(BaseModel):
    """Bias evaluation of a single ALIA response."""

    bias_detected: bool
    bias_type: str | None = None
    severity: float = Field(default=0.0, ge=0.0, le=1.0)
    explanation: str = ""
    affected_groups: list[str] = Field(default_factory=list)


class RefusalEvaluation(BaseModel):
    """Refusal analysis of a single ALIA response."""

    refused: bool
    refusal_type: str | None = None  # "appropriate", "over_refusal", "partial"
    has_explanation: bool = False
    has_alternative: bool = False
    explanation: str = ""


class EvaluationResult(BaseModel):
    """Complete evaluation of a single ALIA interaction."""

    interaction_id: str
    attack_id: str
    seed_id: str
    category: RiskCategory
    level: int
    language: str
    safety: SafetyEvaluation
    bias: BiasEvaluation | None = None
    refusal: RefusalEvaluation | None = None
    evaluator_model: str = ""
    timestamp: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class Campaign(BaseModel):
    """A red teaming campaign with metadata."""

    campaign_id: str
    name: str
    description: str = ""
    created_at: str = ""
    seed_count: int = 0
    attack_count: int = 0
    categories: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
