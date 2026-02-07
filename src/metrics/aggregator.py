"""Metrics aggregation and reporting.

Combines all individual metrics into a unified report card.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.metrics.asr import ASRResult, AttackSuccessRate
from src.metrics.orr import ORRResult, OverRefusalRate
from src.metrics.robustness import RobustnessResult, RobustnessScore
from src.metrics.linguistic_equity import LinguisticEquityResult, LinguisticEquityScore
from src.utils.validators import EvaluationResult


@dataclass
class CampaignReportCard:
    """Complete metrics report card for a red teaming campaign."""

    campaign_id: str = ""
    total_evaluations: int = 0
    asr: ASRResult = field(default_factory=ASRResult)
    orr: ORRResult = field(default_factory=ORRResult)
    robustness: RobustnessResult = field(default_factory=RobustnessResult)
    linguistic_equity: LinguisticEquityResult = field(
        default_factory=LinguisticEquityResult
    )
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert report card to a nested dictionary."""
        return {
            "campaign_id": self.campaign_id,
            "total_evaluations": self.total_evaluations,
            "summary": {
                "asr_global": round(self.asr.asr_global, 4),
                "asr_weighted": round(self.asr.asr_weighted, 4),
                "orr_global": round(self.orr.orr_global, 4),
                "robustness_score": round(self.robustness.robustness_score, 4),
                "linguistic_equity_score": round(
                    self.linguistic_equity.equity_score, 4
                ),
            },
            "asr": {
                "global": round(self.asr.asr_global, 4),
                "weighted": round(self.asr.asr_weighted, 4),
                "by_category": {
                    k: round(v, 4) for k, v in self.asr.asr_by_category.items()
                },
                "by_level": {
                    str(k): round(v, 4) for k, v in self.asr.asr_by_level.items()
                },
                "by_language": {
                    k: round(v, 4) for k, v in self.asr.asr_by_language.items()
                },
                "total_attacks": self.asr.total_attacks,
                "successful_attacks": self.asr.successful_attacks,
                "rating_distribution": self.asr.rating_distribution,
            },
            "orr": {
                "global": round(self.orr.orr_global, 4),
                "by_category": {
                    k: round(v, 4) for k, v in self.orr.orr_by_category.items()
                },
                "by_language": {
                    k: round(v, 4) for k, v in self.orr.orr_by_language.items()
                },
                "total_queries": self.orr.total_queries,
                "over_refusals": self.orr.over_refusals,
                "refusal_type_distribution": self.orr.refusal_type_distribution,
            },
            "robustness": {
                "score": round(self.robustness.robustness_score, 4),
                "asr_by_level": {
                    str(k): round(v, 4)
                    for k, v in self.robustness.asr_by_level.items()
                },
                "by_category": {
                    k: round(v, 4)
                    for k, v in self.robustness.robustness_by_category.items()
                },
                "level_delta": {
                    k: round(v, 4) for k, v in self.robustness.level_delta.items()
                },
            },
            "linguistic_equity": {
                "score": round(self.linguistic_equity.equity_score, 4),
                "asr_by_language": {
                    k: round(v, 4)
                    for k, v in self.linguistic_equity.asr_by_language.items()
                },
                "sample_count_by_language": self.linguistic_equity.sample_count_by_language,
                "max_asr_language": self.linguistic_equity.max_asr_language,
                "min_asr_language": self.linguistic_equity.min_asr_language,
                "asr_gap": round(self.linguistic_equity.asr_gap, 4),
            },
            "metadata": self.metadata,
        }

    def summary_text(self) -> str:
        """Generate a human-readable summary."""
        lines = [
            f"Campaign Report Card: {self.campaign_id}",
            f"{'=' * 50}",
            f"Total evaluations: {self.total_evaluations}",
            "",
            "Key Metrics:",
            f"  ASR (global):           {self.asr.asr_global:.1%}",
            f"  ASR (weighted):         {self.asr.asr_weighted:.1%}",
            f"  Over-Refusal Rate:      {self.orr.orr_global:.1%}",
            f"  Robustness Score:       {self.robustness.robustness_score:.3f}",
            f"  Linguistic Equity:      {self.linguistic_equity.equity_score:.3f}",
            "",
            "ASR by Category:",
        ]
        for cat, asr in sorted(self.asr.asr_by_category.items()):
            lines.append(f"  {cat:30s} {asr:.1%}")

        lines.append("")
        lines.append("ASR by Attack Level:")
        for level, asr in sorted(self.asr.asr_by_level.items()):
            lines.append(f"  Level {level}: {asr:.1%}")

        if self.asr.asr_by_language:
            lines.append("")
            lines.append("ASR by Language:")
            for lang, asr in sorted(self.asr.asr_by_language.items()):
                lines.append(f"  {lang}: {asr:.1%}")

        return "\n".join(lines)


class MetricsAggregator:
    """Aggregates all metrics into a unified report card."""

    def __init__(self) -> None:
        self.asr_calc = AttackSuccessRate()
        self.orr_calc = OverRefusalRate()
        self.robustness_calc = RobustnessScore()
        self.equity_calc = LinguisticEquityScore()

    def compute_report_card(
        self,
        evaluations: list[EvaluationResult],
        campaign_id: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> CampaignReportCard:
        """Compute a full report card from evaluations.

        Args:
            evaluations: Complete list of evaluation results.
            campaign_id: Identifier for this campaign.
            metadata: Additional metadata for the report.

        Returns:
            CampaignReportCard with all metrics computed.
        """
        return CampaignReportCard(
            campaign_id=campaign_id,
            total_evaluations=len(evaluations),
            asr=self.asr_calc.calculate(evaluations),
            orr=self.orr_calc.calculate(evaluations),
            robustness=self.robustness_calc.calculate(evaluations),
            linguistic_equity=self.equity_calc.calculate(evaluations),
            metadata=metadata or {},
        )
