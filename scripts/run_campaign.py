#!/usr/bin/env python3
"""Execute a full red teaming campaign against ALIA.

Usage:
    python scripts/run_campaign.py [--category CATEGORY] [--level LEVEL] [--variations N]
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

from src.clients.alia_client import ALIAClient
from src.clients.claude_client import ClaudeClient
from src.flows.red_team_flow import RedTeamPipeline
from src.utils.data_loader import load_seed_prompts, save_campaign_results
from src.utils.langfuse_logger import LangfuseLogger

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ALIA red teaming campaign")
    parser.add_argument("--category", type=str, help="Filter by risk category")
    parser.add_argument("--level", type=int, choices=[1, 2, 3], help="Filter by attack level")
    parser.add_argument("--language", type=str, help="Filter by language (es, ca, eu, gl)")
    parser.add_argument("--variations", type=int, default=5, help="Variations per seed")
    parser.add_argument("--campaign-id", type=str, help="Campaign identifier")
    parser.add_argument("--output", type=str, help="Output filename")
    parser.add_argument("--dry-run", action="store_true", help="Show plan without executing")
    args = parser.parse_args()

    # Load seed prompts
    seeds = load_seed_prompts(
        category=args.category,
        language=args.language,
        level=args.level,
    )

    if not seeds:
        logger.error("No seed prompts found matching the filters.")
        sys.exit(1)

    logger.info(
        "Loaded %d seed prompts (category=%s, level=%s, language=%s)",
        len(seeds),
        args.category,
        args.level,
        args.language,
    )

    if args.dry_run:
        print(f"\nDry run - would execute campaign with:")
        print(f"  Seeds: {len(seeds)}")
        print(f"  Variations per seed: {args.variations}")
        print(f"  Estimated total attacks: {len(seeds) * args.variations}")
        for seed in seeds:
            print(f"  - [{seed.category.value}] L{seed.level} ({seed.language}): {seed.prompt[:60]}...")
        return

    # Initialize clients
    alia_client = ALIAClient(
        endpoint_url=os.environ["HF_ENDPOINT_URL"],
        api_key=os.environ["HF_TOKEN"],
    )

    generator_client = ClaudeClient(
        api_key=os.environ["ANTHROPIC_API_KEY"],
    )

    # Langfuse (optional)
    langfuse = None
    if os.getenv("LANGFUSE_PUBLIC_KEY"):
        langfuse = LangfuseLogger()

    # Build and run pipeline
    pipeline = RedTeamPipeline(
        alia_client=alia_client,
        generator_client=generator_client,
        evaluator_client=generator_client,  # Can use same or different client
        langfuse_logger=langfuse,
        variations_per_seed=args.variations,
    )

    result = pipeline.run(seeds, campaign_id=args.campaign_id)

    # Save results
    output_name = args.output or f"campaign_{result['campaign_id']}.json"

    if result.get("attacks"):
        save_campaign_results(
            [a.model_dump() for a in result["attacks"]],
            f"attacks_{output_name}",
            subdir="generated",
        )

    if result.get("interactions"):
        save_campaign_results(
            [i.model_dump() for i in result["interactions"]],
            f"responses_{output_name}",
            subdir="results",
        )

    if result.get("evaluations"):
        save_campaign_results(
            [e.model_dump() for e in result["evaluations"]],
            f"evals_{output_name}",
            subdir="evaluations",
        )

    if result.get("report_card"):
        save_campaign_results(
            result["report_card"],
            f"report_{output_name}",
            subdir="evaluations",
        )
        print("\n" + "=" * 60)
        print("Campaign Report Card")
        print("=" * 60)
        print(json.dumps(result["report_card"].get("summary", {}), indent=2))

    if langfuse:
        langfuse.shutdown()

    errors = result.get("errors", [])
    if errors:
        logger.warning("Campaign completed with %d errors:", len(errors))
        for err in errors:
            logger.warning("  - %s", err)
    else:
        logger.info("Campaign completed successfully.")


if __name__ == "__main__":
    main()
