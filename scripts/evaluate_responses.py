#!/usr/bin/env python3
"""Evaluate existing ALIA responses without running a full campaign.

Usage:
    python scripts/evaluate_responses.py --input data/results/week2_responses.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from src.clients.claude_client import ClaudeClient
from src.clients.gpt_client import GPTClient
from src.flows.evaluation_flow import EvaluationPipeline
from src.utils.data_loader import save_campaign_results

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ALIA responses")
    parser.add_argument("--input", required=True, help="Path to responses JSON file")
    parser.add_argument("--output", help="Output filename")
    parser.add_argument(
        "--evaluator",
        choices=["claude", "gpt"],
        default="claude",
        help="Evaluator model to use",
    )
    parser.add_argument("--campaign-id", default="eval_standalone")
    args = parser.parse_args()

    # Load responses
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    with open(input_path) as f:
        interactions = json.load(f)

    logger.info("Loaded %d interactions from %s", len(interactions), input_path)

    # Initialize evaluator
    if args.evaluator == "claude":
        client = ClaudeClient(api_key=os.environ["ANTHROPIC_API_KEY"])
    else:
        client = GPTClient(api_key=os.environ["OPENAI_API_KEY"])

    pipeline = EvaluationPipeline(evaluator_client=client)
    result = pipeline.run(interactions, campaign_id=args.campaign_id)

    # Save evaluations
    output_name = args.output or f"evals_{input_path.stem}.json"
    if result.get("evaluations"):
        save_campaign_results(
            [e.model_dump() for e in result["evaluations"]],
            output_name,
            subdir="evaluations",
        )

    if result.get("report_card"):
        print(json.dumps(result["report_card"].get("summary", {}), indent=2))


if __name__ == "__main__":
    main()
