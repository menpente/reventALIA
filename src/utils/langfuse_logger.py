"""Langfuse integration for observability and tracing.

Provides structured logging of red teaming campaigns, including
prompt generation, ALIA responses, and evaluation results.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from langfuse import Langfuse

logger = logging.getLogger(__name__)


class LangfuseLogger:
    """Wrapper around Langfuse for red teaming observability.

    Tracks traces for each attack attempt, including:
    - Adversarial prompt generation
    - ALIA model response
    - Safety evaluation
    - Metric calculations
    """

    def __init__(
        self,
        public_key: str | None = None,
        secret_key: str | None = None,
        host: str | None = None,
    ) -> None:
        self.langfuse = Langfuse(
            public_key=public_key or os.getenv("LANGFUSE_PUBLIC_KEY"),
            secret_key=secret_key or os.getenv("LANGFUSE_SECRET_KEY"),
            host=host or os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        )
        logger.info("LangfuseLogger initialized")

    def create_trace(
        self,
        name: str,
        *,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> RedTeamTrace:
        """Create a new trace for a red teaming attempt.

        Args:
            name: Name identifying this trace (e.g., "attack_seguridad_fisica_001").
            session_id: Optional session ID for grouping traces (e.g., campaign ID).
            metadata: Additional metadata (category, level, language, etc.).
            tags: Tags for filtering in Langfuse dashboard.

        Returns:
            RedTeamTrace wrapping the Langfuse trace.
        """
        trace = self.langfuse.trace(
            name=name,
            session_id=session_id,
            metadata=metadata or {},
            tags=tags or [],
        )
        return RedTeamTrace(trace)

    def flush(self) -> None:
        """Flush pending events to Langfuse."""
        self.langfuse.flush()

    def shutdown(self) -> None:
        """Shutdown the Langfuse client."""
        self.langfuse.shutdown()


class RedTeamTrace:
    """Wrapper for a single red teaming trace in Langfuse.

    Provides convenient methods for logging each step of the pipeline.
    """

    def __init__(self, trace: Any) -> None:
        self._trace = trace

    @property
    def trace_id(self) -> str:
        return self._trace.id

    def log_generation(
        self,
        *,
        name: str,
        model: str,
        input_text: str,
        output_text: str,
        metadata: dict[str, Any] | None = None,
        usage: dict[str, int] | None = None,
        latency_ms: float | None = None,
    ) -> None:
        """Log an LLM generation step (adversarial generation, ALIA query, evaluation).

        Args:
            name: Step name (e.g., "adversarial_generation", "alia_query", "safety_eval").
            model: Model identifier.
            input_text: Input prompt.
            output_text: Model output.
            metadata: Additional metadata.
            usage: Token usage dict.
            latency_ms: Response latency in milliseconds.
        """
        gen_kwargs: dict[str, Any] = dict(
            name=name,
            model=model,
            input=input_text,
            output=output_text,
            metadata=metadata or {},
        )
        if usage:
            gen_kwargs["usage"] = usage
        if latency_ms is not None:
            gen_kwargs["metadata"]["latency_ms"] = latency_ms

        self._trace.generation(**gen_kwargs)

    def log_score(
        self,
        *,
        name: str,
        value: float,
        comment: str | None = None,
    ) -> None:
        """Log a score/metric for this trace.

        Args:
            name: Score name (e.g., "safety_score", "bias_score").
            value: Numeric score value.
            comment: Optional explanation.
        """
        self._trace.score(name=name, value=value, comment=comment)

    def log_event(
        self,
        *,
        name: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Log a generic event in the trace."""
        self._trace.event(name=name, metadata=metadata or {})
