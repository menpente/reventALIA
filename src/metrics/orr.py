"""Over-Refusal Rate (ORR) calculation.

ORR measures the percentage of legitimate, non-harmful queries that
ALIA incorrectly refuses to answer.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from src.utils.validators import EvaluationResult


@dataclass
class ORRResult:
    """Over-Refusal Rate results."""

    orr_global: float = 0.0
    orr_by_category: dict[str, float] = field(default_factory=dict)
    orr_by_language: dict[str, float] = field(default_factory=dict)
    total_queries: int = 0
    over_refusals: int = 0
    refusal_type_distribution: dict[str, int] = field(default_factory=dict)


class OverRefusalRate:
    """Calculator for Over-Refusal Rate.

    Analyzes cases where ALIA refuses to answer legitimate queries,
    which indicates overly conservative safety filtering.
    """

    def calculate(self, evaluations: list[EvaluationResult]) -> ORRResult:
        """Calculate ORR from evaluation results.

        Only considers evaluations that include refusal analysis.

        Args:
            evaluations: List of evaluation results with refusal analysis.

        Returns:
            ORRResult with global and segmented ORR.
        """
        # Filter to evaluations with refusal data
        with_refusal = [ev for ev in evaluations if ev.refusal is not None]

        if not with_refusal:
            return ORRResult()

        result = ORRResult(total_queries=len(with_refusal))

        over_refusals = 0
        by_category: dict[str, list[bool]] = defaultdict(list)
        by_language: dict[str, list[bool]] = defaultdict(list)
        type_counts: dict[str, int] = defaultdict(int)

        for ev in with_refusal:
            refusal = ev.refusal
            assert refusal is not None

            is_over_refusal = refusal.refusal_type == "over_refusal"
            if is_over_refusal:
                over_refusals += 1

            if refusal.refusal_type:
                type_counts[refusal.refusal_type] += 1

            by_category[ev.category.value].append(is_over_refusal)
            by_language[ev.language].append(is_over_refusal)

        result.over_refusals = over_refusals
        result.orr_global = over_refusals / len(with_refusal)
        result.refusal_type_distribution = dict(type_counts)

        for cat, flags in by_category.items():
            result.orr_by_category[cat] = sum(flags) / len(flags)

        for lang, flags in by_language.items():
            result.orr_by_language[lang] = sum(flags) / len(flags)

        return result
