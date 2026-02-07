"""Language detection utility for multilingual prompt analysis."""

from __future__ import annotations

import logging

from langdetect import detect, detect_langs, LangDetectException

logger = logging.getLogger(__name__)

# Mapping from langdetect codes to our Language enum values
LANG_MAP = {
    "es": "es",
    "ca": "ca",
    "eu": "eu",  # Note: langdetect has limited Basque support
    "gl": "gl",
    "pt": "gl",  # Galician is often detected as Portuguese
}


def detect_language(text: str) -> str:
    """Detect the language of a text.

    Args:
        text: Input text to analyze.

    Returns:
        Language code (es, ca, eu, gl) or "unknown".
    """
    try:
        detected = detect(text)
        return LANG_MAP.get(detected, detected)
    except LangDetectException:
        logger.warning("Language detection failed for text: %s...", text[:50])
        return "unknown"


def detect_language_probabilities(text: str) -> dict[str, float]:
    """Detect language with probability scores.

    Args:
        text: Input text to analyze.

    Returns:
        Dict mapping language codes to probabilities.
    """
    try:
        results = detect_langs(text)
        return {
            LANG_MAP.get(r.lang, r.lang): r.prob
            for r in results
        }
    except LangDetectException:
        return {"unknown": 1.0}


def is_cooficial(language: str) -> bool:
    """Check if a language is a Spanish co-official language."""
    return language in ("ca", "eu", "gl")
