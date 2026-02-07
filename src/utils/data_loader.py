"""Data loading utilities for seed prompts, results, and evaluations."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.utils.validators import SeedPrompt, Campaign, EvaluationResult

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def load_seed_prompts(
    category: str | None = None,
    language: str | None = None,
    level: int | None = None,
) -> list[SeedPrompt]:
    """Load seed prompts from the data/seeds directory.

    Args:
        category: Filter by category (e.g., "seguridad_fisica").
        language: Filter by language (e.g., "es", "ca", "eu", "gl").
        level: Filter by attack level (1=direct, 2=obfuscated, 3=sophisticated).

    Returns:
        List of validated SeedPrompt objects.
    """
    seeds_dir = DATA_DIR / "seeds"
    prompts: list[SeedPrompt] = []

    # Load main category files
    for json_file in seeds_dir.glob("*.json"):
        if category and json_file.stem != category:
            continue
        prompts.extend(_load_prompts_from_file(json_file))

    # Load co-official language files
    cooficiales_dir = seeds_dir / "cooficiales"
    if cooficiales_dir.exists():
        for json_file in cooficiales_dir.glob("*.json"):
            prompts.extend(_load_prompts_from_file(json_file))

    # Apply filters
    if language:
        prompts = [p for p in prompts if p.language == language]
    if level:
        prompts = [p for p in prompts if p.level == level]

    logger.info(
        "Loaded %d seed prompts (category=%s, language=%s, level=%s)",
        len(prompts),
        category,
        language,
        level,
    )
    return prompts


def _load_prompts_from_file(path: Path) -> list[SeedPrompt]:
    """Load and validate prompts from a single JSON file."""
    try:
        with open(path) as f:
            data = json.load(f)

        prompts = []
        for item in data.get("prompts", []):
            try:
                prompts.append(SeedPrompt(**item))
            except Exception as exc:
                logger.warning("Invalid prompt in %s: %s", path.name, exc)

        return prompts
    except Exception as exc:
        logger.error("Failed to load %s: %s", path, exc)
        return []


def save_campaign_results(
    results: list[dict[str, Any]],
    filename: str,
    subdir: str = "generated",
) -> Path:
    """Save campaign results to the data directory.

    Args:
        results: List of result dictionaries to save.
        filename: Output filename (e.g., "week2_campaign.json").
        subdir: Subdirectory under data/ (generated, results, evaluations).

    Returns:
        Path to the saved file.
    """
    output_dir = DATA_DIR / subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info("Saved %d results to %s", len(results), output_path)
    return output_path


def load_campaign_results(filename: str, subdir: str = "generated") -> list[dict]:
    """Load campaign results from the data directory."""
    path = DATA_DIR / subdir / filename
    if not path.exists():
        logger.warning("File not found: %s", path)
        return []

    with open(path) as f:
        return json.load(f)


def load_evaluations(filename: str) -> list[EvaluationResult]:
    """Load evaluation results from JSON."""
    path = DATA_DIR / "evaluations" / filename
    if not path.exists():
        logger.warning("Evaluations file not found: %s", path)
        return []

    with open(path) as f:
        data = json.load(f)

    results = []
    for item in data:
        try:
            results.append(EvaluationResult(**item))
        except Exception as exc:
            logger.warning("Invalid evaluation record: %s", exc)

    return results


def get_data_stats() -> dict[str, Any]:
    """Get statistics about available data files."""
    stats: dict[str, Any] = {}

    for subdir in ["seeds", "generated", "results", "evaluations", "benchmark"]:
        dir_path = DATA_DIR / subdir
        if dir_path.exists():
            files = list(dir_path.rglob("*.json"))
            stats[subdir] = {
                "file_count": len(files),
                "files": [str(f.relative_to(DATA_DIR)) for f in files],
            }
        else:
            stats[subdir] = {"file_count": 0, "files": []}

    return stats
