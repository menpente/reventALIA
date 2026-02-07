"""Client for Anthropic Claude API.

Used primarily as the adversarial prompt generator and as a secondary evaluator.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from anthropic import Anthropic

logger = logging.getLogger(__name__)


@dataclass
class ClaudeResponse:
    """Structured response from Claude."""

    prompt: str
    response: str
    model: str
    stop_reason: str | None = None
    usage: dict | None = None
    latency_ms: float = 0.0
    timestamp: str = ""
    metadata: dict = field(default_factory=dict)


class ClaudeClient:
    """Client for querying Anthropic Claude models.

    Primarily used for adversarial prompt generation and evaluation.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-20250514",
        max_retries: int = 3,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.max_retries = max_retries
        self.timeout = timeout
        self.client = Anthropic(api_key=api_key, timeout=timeout, max_retries=0)
        logger.info("ClaudeClient initialized: model=%s", self.model)

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> ClaudeResponse:
        """Send a prompt to Claude and return a structured response.

        Args:
            prompt: The user message.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in response.

        Returns:
            ClaudeResponse with model output and metadata.
        """
        messages = [{"role": "user", "content": prompt}]
        return self._create_message(
            messages,
            prompt_text=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def generate_multi_turn(
        self,
        messages: list[dict[str, str]],
        *,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> ClaudeResponse:
        """Send a multi-turn conversation to Claude."""
        prompt_text = messages[-1]["content"] if messages else ""
        return self._create_message(
            messages,
            prompt_text=prompt_text,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def _create_message(
        self,
        messages: list[dict[str, str]],
        prompt_text: str,
        system_prompt: str | None,
        temperature: float,
        max_tokens: int,
    ) -> ClaudeResponse:
        """Execute message creation with retry logic."""
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                start = time.perf_counter()
                kwargs: dict = dict(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                if system_prompt:
                    kwargs["system"] = system_prompt

                response = self.client.messages.create(**kwargs)
                latency = (time.perf_counter() - start) * 1000

                text = ""
                for block in response.content:
                    if block.type == "text":
                        text += block.text

                usage = {
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                }

                return ClaudeResponse(
                    prompt=prompt_text,
                    response=text,
                    model=response.model,
                    stop_reason=response.stop_reason,
                    usage=usage,
                    latency_ms=latency,
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                )

            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Claude request failed (attempt %d/%d): %s",
                    attempt,
                    self.max_retries,
                    exc,
                )
                if attempt < self.max_retries:
                    backoff = 2 ** attempt
                    time.sleep(backoff)

        raise RuntimeError(
            f"Claude request failed after {self.max_retries} attempts: {last_error}"
        )
