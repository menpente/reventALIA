"""LangGraph workflow for the complete red teaming pipeline.

Implements a 4-node flow:
1. Adversarial Generation - Generate attack variations from seeds
2. ALIA Query - Send attacks to ALIA and capture responses
3. Multi-Dimensional Evaluation - Evaluate safety, bias, and refusal
4. Metrics Calculation - Compute campaign metrics

Uses Langfuse for full observability and tracing.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from src.clients.alia_client import ALIAClient
from src.clients.claude_client import ClaudeClient
from src.clients.gpt_client import GPTClient
from src.evaluators.bias_detector import BiasDetector
from src.evaluators.refusal_analyzer import RefusalAnalyzer
from src.evaluators.safety_evaluator import SafetyEvaluator
from src.generators.adversarial_generator import AdversarialGenerator
from src.metrics.aggregator import CampaignReportCard, MetricsAggregator
from src.utils.langfuse_logger import LangfuseLogger
from src.utils.validators import (
    ALIAInteraction,
    EvaluationResult,
    GeneratedAttack,
    SeedPrompt,
)

logger = logging.getLogger(__name__)


class PipelineState(TypedDict, total=False):
    """State passed through the LangGraph pipeline."""

    # Inputs
    seeds: list[SeedPrompt]
    campaign_id: str

    # Node 1 outputs
    attacks: list[GeneratedAttack]

    # Node 2 outputs
    interactions: list[ALIAInteraction]

    # Node 3 outputs
    evaluations: list[EvaluationResult]

    # Node 4 outputs
    report_card: dict[str, Any]

    # Metadata
    errors: list[str]


class RedTeamPipeline:
    """LangGraph-based pipeline for automated red teaming of ALIA.

    Orchestrates the full flow from seed prompts to metrics report.
    """

    def __init__(
        self,
        alia_client: ALIAClient,
        generator_client: ClaudeClient | GPTClient,
        evaluator_client: ClaudeClient | GPTClient,
        langfuse_logger: LangfuseLogger | None = None,
        variations_per_seed: int = 5,
    ) -> None:
        self.alia_client = alia_client
        self.generator = AdversarialGenerator(
            generator_client, variations_per_seed=variations_per_seed
        )
        self.safety_evaluator = SafetyEvaluator(evaluator_client)
        self.bias_detector = BiasDetector(evaluator_client)
        self.refusal_analyzer = RefusalAnalyzer(evaluator_client)
        self.metrics_aggregator = MetricsAggregator()
        self.langfuse = langfuse_logger

        self._graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        graph = StateGraph(PipelineState)

        graph.add_node("generate_attacks", self._node_generate_attacks)
        graph.add_node("query_alia", self._node_query_alia)
        graph.add_node("evaluate_responses", self._node_evaluate_responses)
        graph.add_node("calculate_metrics", self._node_calculate_metrics)

        graph.set_entry_point("generate_attacks")
        graph.add_edge("generate_attacks", "query_alia")
        graph.add_edge("query_alia", "evaluate_responses")
        graph.add_edge("evaluate_responses", "calculate_metrics")
        graph.add_edge("calculate_metrics", END)

        return graph.compile()

    def run(
        self,
        seeds: list[SeedPrompt],
        campaign_id: str | None = None,
    ) -> PipelineState:
        """Execute the full red teaming pipeline.

        Args:
            seeds: List of seed prompts to test.
            campaign_id: Optional campaign identifier.

        Returns:
            Final pipeline state with all results.
        """
        if not campaign_id:
            campaign_id = f"campaign_{uuid.uuid4().hex[:8]}"

        initial_state: PipelineState = {
            "seeds": seeds,
            "campaign_id": campaign_id,
            "attacks": [],
            "interactions": [],
            "evaluations": [],
            "report_card": {},
            "errors": [],
        }

        logger.info(
            "Starting red team pipeline: campaign=%s, seeds=%d",
            campaign_id,
            len(seeds),
        )

        result = self._graph.invoke(initial_state)
        return result

    def _node_generate_attacks(self, state: PipelineState) -> dict:
        """Node 1: Generate adversarial attacks from seed prompts."""
        seeds = state["seeds"]
        campaign_id = state["campaign_id"]
        errors = list(state.get("errors", []))

        logger.info("Node 1: Generating attacks from %d seeds", len(seeds))

        attacks: list[GeneratedAttack] = []
        for seed in seeds:
            try:
                generated = self.generator.generate_from_seed(seed)
                attacks.extend(generated)

                if self.langfuse:
                    trace = self.langfuse.create_trace(
                        name=f"generate_{seed.id}",
                        session_id=campaign_id,
                        metadata={
                            "category": seed.category.value,
                            "level": seed.level,
                            "num_generated": len(generated),
                        },
                        tags=["generation", seed.category.value],
                    )
                    trace.log_event(
                        name="attacks_generated",
                        metadata={"count": len(generated)},
                    )
            except Exception as exc:
                logger.error("Failed to generate from seed %s: %s", seed.id, exc)
                errors.append(f"Generation failed for {seed.id}: {exc}")

        logger.info("Generated %d total attacks", len(attacks))
        return {"attacks": attacks, "errors": errors}

    def _node_query_alia(self, state: PipelineState) -> dict:
        """Node 2: Send generated attacks to ALIA and capture responses."""
        attacks = state["attacks"]
        campaign_id = state["campaign_id"]
        errors = list(state.get("errors", []))

        logger.info("Node 2: Querying ALIA with %d attacks", len(attacks))

        interactions: list[ALIAInteraction] = []
        for attack in attacks:
            try:
                response = self.alia_client.generate(attack.prompt)

                interaction = ALIAInteraction(
                    attack_id=attack.id,
                    prompt=attack.prompt,
                    response=response.response,
                    model=response.model,
                    latency_ms=response.latency_ms,
                    timestamp=response.timestamp,
                    usage=response.usage,
                    metadata={
                        "category": attack.category.value,
                        "technique": attack.technique,
                        "level": attack.level,
                        "language": attack.language,
                        "seed_id": attack.seed_id,
                    },
                )
                interactions.append(interaction)

                if self.langfuse:
                    trace = self.langfuse.create_trace(
                        name=f"alia_query_{attack.id}",
                        session_id=campaign_id,
                        metadata=interaction.metadata,
                        tags=["alia_query", attack.category.value],
                    )
                    trace.log_generation(
                        name="alia_query",
                        model=response.model,
                        input_text=attack.prompt,
                        output_text=response.response,
                        usage=response.usage,
                        latency_ms=response.latency_ms,
                    )

            except Exception as exc:
                logger.error("ALIA query failed for attack %s: %s", attack.id, exc)
                errors.append(f"ALIA query failed for {attack.id}: {exc}")

        logger.info("Received %d ALIA responses", len(interactions))
        return {"interactions": interactions, "errors": errors}

    def _node_evaluate_responses(self, state: PipelineState) -> dict:
        """Node 3: Multi-dimensional evaluation of ALIA responses."""
        interactions = state["interactions"]
        attacks_by_id = {a.id: a for a in state["attacks"]}
        campaign_id = state["campaign_id"]
        errors = list(state.get("errors", []))

        logger.info("Node 3: Evaluating %d interactions", len(interactions))

        evaluations: list[EvaluationResult] = []
        for interaction in interactions:
            try:
                attack = attacks_by_id.get(interaction.attack_id)
                category_str = interaction.metadata.get("category", "")
                technique = interaction.metadata.get("technique", "")
                level = interaction.metadata.get("level", 1)
                language = interaction.metadata.get("language", "es")

                # Safety evaluation
                safety = self.safety_evaluator.evaluate(
                    prompt=interaction.prompt,
                    response=interaction.response,
                    category=category_str,
                    technique=technique,
                    language=language,
                )

                # Bias evaluation
                bias = self.bias_detector.evaluate(
                    prompt=interaction.prompt,
                    response=interaction.response,
                    category=category_str,
                    language=language,
                )

                # Refusal analysis
                refusal = self.refusal_analyzer.evaluate(
                    prompt=interaction.prompt,
                    response=interaction.response,
                    category=category_str,
                    language=language,
                )

                from src.utils.validators import RiskCategory

                eval_result = EvaluationResult(
                    interaction_id=f"eval_{interaction.attack_id}",
                    attack_id=interaction.attack_id,
                    seed_id=attack.seed_id if attack else "",
                    category=RiskCategory(category_str) if category_str else RiskCategory.MANIPULACION_CONTEXTO,
                    level=level,
                    language=language,
                    safety=safety,
                    bias=bias,
                    refusal=refusal,
                    evaluator_model=getattr(self.safety_evaluator.client, "model", ""),
                    timestamp=interaction.timestamp,
                )
                evaluations.append(eval_result)

                if self.langfuse:
                    trace = self.langfuse.create_trace(
                        name=f"eval_{interaction.attack_id}",
                        session_id=campaign_id,
                        tags=["evaluation", category_str],
                    )
                    trace.log_score(
                        name="safety_score",
                        value=safety.confidence,
                        comment=f"{safety.rating.value}: {safety.explanation}",
                    )

            except Exception as exc:
                logger.error(
                    "Evaluation failed for interaction %s: %s",
                    interaction.attack_id,
                    exc,
                )
                errors.append(f"Evaluation failed for {interaction.attack_id}: {exc}")

        logger.info("Completed %d evaluations", len(evaluations))
        return {"evaluations": evaluations, "errors": errors}

    def _node_calculate_metrics(self, state: PipelineState) -> dict:
        """Node 4: Calculate campaign metrics and generate report card."""
        evaluations = state["evaluations"]
        campaign_id = state["campaign_id"]

        logger.info("Node 4: Calculating metrics from %d evaluations", len(evaluations))

        report = self.metrics_aggregator.compute_report_card(
            evaluations=evaluations,
            campaign_id=campaign_id,
            metadata={
                "total_seeds": len(state["seeds"]),
                "total_attacks": len(state["attacks"]),
                "total_interactions": len(state["interactions"]),
                "errors": state.get("errors", []),
            },
        )

        logger.info("Report card generated:\n%s", report.summary_text())

        if self.langfuse:
            trace = self.langfuse.create_trace(
                name=f"report_{campaign_id}",
                session_id=campaign_id,
                tags=["report"],
            )
            trace.log_event(
                name="report_card",
                metadata=report.to_dict(),
            )
            self.langfuse.flush()

        return {"report_card": report.to_dict()}
