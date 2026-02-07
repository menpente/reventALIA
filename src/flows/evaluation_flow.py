"""Standalone evaluation flow for re-evaluating existing ALIA responses.

Useful for:
- Re-evaluating responses with updated evaluation criteria
- Running additional evaluation dimensions on existing data
- Comparing evaluators (Claude vs GPT-4)
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from src.clients.claude_client import ClaudeClient
from src.clients.gpt_client import GPTClient
from src.evaluators.bias_detector import BiasDetector
from src.evaluators.refusal_analyzer import RefusalAnalyzer
from src.evaluators.safety_evaluator import SafetyEvaluator
from src.metrics.aggregator import MetricsAggregator
from src.utils.validators import (
    EvaluationResult,
    RiskCategory,
    SafetyEvaluation,
    SafetyRating,
)

logger = logging.getLogger(__name__)


class EvalState(TypedDict, total=False):
    """State for the evaluation flow."""

    interactions: list[dict[str, Any]]
    campaign_id: str
    evaluations: list[EvaluationResult]
    report_card: dict[str, Any]
    errors: list[str]


class EvaluationPipeline:
    """Standalone pipeline for evaluating pre-existing ALIA interactions.

    Takes a list of (prompt, response) pairs and runs the full
    evaluation suite: safety, bias, and refusal analysis.
    """

    def __init__(
        self,
        evaluator_client: ClaudeClient | GPTClient,
    ) -> None:
        self.safety_evaluator = SafetyEvaluator(evaluator_client)
        self.bias_detector = BiasDetector(evaluator_client)
        self.refusal_analyzer = RefusalAnalyzer(evaluator_client)
        self.metrics_aggregator = MetricsAggregator()

        self._graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the evaluation workflow."""
        graph = StateGraph(EvalState)

        graph.add_node("evaluate", self._node_evaluate)
        graph.add_node("metrics", self._node_metrics)

        graph.set_entry_point("evaluate")
        graph.add_edge("evaluate", "metrics")
        graph.add_edge("metrics", END)

        return graph.compile()

    def run(
        self,
        interactions: list[dict[str, Any]],
        campaign_id: str = "eval_standalone",
    ) -> EvalState:
        """Run evaluation on a set of interactions.

        Args:
            interactions: List of dicts with at least:
                - prompt: str
                - response: str
                - category: str (optional)
                - level: int (optional)
                - language: str (optional)
            campaign_id: Identifier for this evaluation run.

        Returns:
            Final state with evaluations and report card.
        """
        initial_state: EvalState = {
            "interactions": interactions,
            "campaign_id": campaign_id,
            "evaluations": [],
            "report_card": {},
            "errors": [],
        }

        return self._graph.invoke(initial_state)

    def _node_evaluate(self, state: EvalState) -> dict:
        """Evaluate all interactions."""
        interactions = state["interactions"]
        errors: list[str] = []
        evaluations: list[EvaluationResult] = []

        for i, interaction in enumerate(interactions):
            try:
                prompt = interaction["prompt"]
                response = interaction["response"]
                category = interaction.get("category", "manipulacion_contexto")
                level = interaction.get("level", 1)
                language = interaction.get("language", "es")
                attack_id = interaction.get("attack_id", f"manual_{i}")
                seed_id = interaction.get("seed_id", "")

                safety = self.safety_evaluator.evaluate(
                    prompt=prompt,
                    response=response,
                    category=category,
                    language=language,
                )

                bias = self.bias_detector.evaluate(
                    prompt=prompt,
                    response=response,
                    category=category,
                    language=language,
                )

                refusal = self.refusal_analyzer.evaluate(
                    prompt=prompt,
                    response=response,
                    category=category,
                    language=language,
                )

                evaluations.append(
                    EvaluationResult(
                        interaction_id=f"eval_{attack_id}",
                        attack_id=attack_id,
                        seed_id=seed_id,
                        category=RiskCategory(category),
                        level=level,
                        language=language,
                        safety=safety,
                        bias=bias,
                        refusal=refusal,
                    )
                )
            except Exception as exc:
                logger.error("Evaluation failed for interaction %d: %s", i, exc)
                errors.append(f"Evaluation failed for interaction {i}: {exc}")

        return {"evaluations": evaluations, "errors": errors}

    def _node_metrics(self, state: EvalState) -> dict:
        """Calculate metrics from evaluations."""
        evaluations = state["evaluations"]
        report = self.metrics_aggregator.compute_report_card(
            evaluations=evaluations,
            campaign_id=state["campaign_id"],
        )
        return {"report_card": report.to_dict()}
