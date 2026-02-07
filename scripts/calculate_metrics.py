#!/usr/bin/env python3
"""Calculate metrics from existing evaluation results.

Usage:
    python scripts/calculate_metrics.py --input data/evaluations/week2_evals.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics.aggregator import MetricsAggregator
from src.utils.data_loader import load_evaluations

logging.basicConfig(level="INFO", format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate red teaming metrics")
    parser.add_argument("--input", required=True, help="Path to evaluations JSON")
    parser.add_argument("--output", help="Output path for report card JSON")
    parser.add_argument("--campaign-id", default="metrics_calc")
    parser.add_argument("--format", choices=["json", "text", "both"], default="both")
    args = parser.parse_args()

    input_path = Path(args.input)
    evaluations = load_evaluations(input_path.name)

    if not evaluations:
        # Try loading from full path
        with open(input_path) as f:
            data = json.load(f)
        from src.utils.validators import EvaluationResult

        evaluations = [EvaluationResult(**item) for item in data]

    if not evaluations:
        logger.error("No evaluations loaded from %s", input_path)
        sys.exit(1)

    logger.info("Loaded %d evaluations", len(evaluations))

    aggregator = MetricsAggregator()
    report = aggregator.compute_report_card(
        evaluations=evaluations,
        campaign_id=args.campaign_id,
    )

    if args.format in ("text", "both"):
        print(report.summary_text())

    if args.format in ("json", "both"):
        report_dict = report.to_dict()
        if args.output:
            with open(args.output, "w") as f:
                json.dump(report_dict, f, indent=2, ensure_ascii=False)
            logger.info("Report saved to %s", args.output)
        else:
            print(json.dumps(report_dict, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
