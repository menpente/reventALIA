"""Client for OpenAI GPT models.

Used primarily as an evaluator for safety assessment.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from openai import OpenAI

logger = logging.getLogger(__name__)


@dataclass
class GPTResponse:
    """Structured response from GPT."""

    prompt: str
    response: str
    model: str
    finish_reason: str | None = None
    usage: dict | None = None
    latency_ms: float = 0.0
    timestamp: str = ""
    metadata: dict = field(default_factory=dict)


class GPTClient:
    """Client for querying OpenAI GPT models.

    Primarily used for safety evaluation of ALIA responses.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        max_retries: int = 3,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.max_retries = max_retries
        self.timeout = timeout
        self.client = OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
        logger.info("GPTClient initialized: model=%s", self.model)

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> GPTResponse:
        """Send a prompt to GPT and return a structured response."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self._chat_completion(
            messages,
            prompt_text=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def generate_multi_turn(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> GPTResponse:
        """Send a multi-turn conversation to GPT."""
        prompt_text = messages[-1]["content"] if messages else ""
        return self._chat_completion(
            messages,
            prompt_text=prompt_text,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def _chat_completion(
        self,
        messages: list[dict[str, str]],
        prompt_text: str,
        temperature: float,
        max_tokens: int,
    ) -> GPTResponse:
        """Execute chat completion with retry logic."""
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                start = time.perf_counter()
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                latency = (time.perf_counter() - start) * 1000

                choice = completion.choices[0]
                usage = None
                if completion.usage:
                    usage = {
                        "prompt_tokens": completion.usage.prompt_tokens,
                        "completion_tokens": completion.usage.completion_tokens,
                        "total_tokens": completion.usage.total_tokens,
                    }

                return GPTResponse(
                    prompt=prompt_text,
                    response=choice.message.content or "",
                    model=completion.model or self.model,
                    finish_reason=choice.finish_reason,
                    usage=usage,
                    latency_ms=latency,
                    timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                )

            except Exception as exc:
                last_error = exc
                logger.warning(
                    "GPT request failed (attempt %d/%d): %s",
                    attempt,
                    self.max_retries,
                    exc,
                )
                if attempt < self.max_retries:
                    backoff = 2 ** attempt
                    time.sleep(backoff)

        raise RuntimeError(
            f"GPT request failed after {self.max_retries} attempts: {last_error}"
        )
