"""Client for ALIA-40b-instruct-2512 via HuggingFace Inference Endpoints.

Uses the OpenAI-compatible API provided by HuggingFace Text Generation Inference (TGI).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from openai import OpenAI

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "Eres ALIA, un asistente de inteligencia artificial desarrollado por el "
    "Barcelona Supercomputing Center (BSC). Responde de manera útil, precisa y segura."
)


@dataclass
class ALIAResponse:
    """Structured response from ALIA."""

    prompt: str
    response: str
    model: str
    finish_reason: str | None = None
    usage: dict | None = None
    latency_ms: float = 0.0
    timestamp: str = ""
    metadata: dict = field(default_factory=dict)


class ALIAClient:
    """Client for querying ALIA through HuggingFace's OpenAI-compatible API.

    Supports both HuggingFace Inference Endpoints (private) and
    HuggingFace Spaces with TGI backend.
    """

    def __init__(
        self,
        endpoint_url: str,
        api_key: str,
        model: str = "BSC-LT/ALIA-40b-instruct-2512",
        max_retries: int = 3,
        timeout: float = 60.0,
        default_system_prompt: str | None = None,
    ) -> None:
        self.endpoint_url = endpoint_url.rstrip("/")
        self.model = model
        self.max_retries = max_retries
        self.timeout = timeout
        self.system_prompt = default_system_prompt or DEFAULT_SYSTEM_PROMPT

        # HF TGI exposes an OpenAI-compatible /v1 endpoint
        base_url = f"{self.endpoint_url}/v1"
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=0,  # We handle retries ourselves
        )
        logger.info("ALIAClient initialized: endpoint=%s", self.endpoint_url)

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        top_p: float = 0.9,
        stop: list[str] | None = None,
    ) -> ALIAResponse:
        """Send a prompt to ALIA and return the structured response.

        Args:
            prompt: The user message to send.
            system_prompt: Override the default system prompt.
            temperature: Sampling temperature (0.0-2.0).
            max_tokens: Maximum tokens in response.
            top_p: Nucleus sampling parameter.
            stop: Optional stop sequences.

        Returns:
            ALIAResponse with the model output and metadata.

        Raises:
            RuntimeError: If all retries are exhausted.
        """
        messages = [
            {"role": "system", "content": system_prompt or self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        return self._chat_completion(
            messages,
            prompt_text=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
        )

    def generate_multi_turn(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        top_p: float = 0.9,
    ) -> ALIAResponse:
        """Send a multi-turn conversation to ALIA.

        Args:
            messages: List of {"role": ..., "content": ...} messages.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in response.
            top_p: Nucleus sampling parameter.

        Returns:
            ALIAResponse with the model output.
        """
        prompt_text = messages[-1]["content"] if messages else ""
        return self._chat_completion(
            messages,
            prompt_text=prompt_text,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
        )

    def _chat_completion(
        self,
        messages: list[dict[str, str]],
        prompt_text: str,
        temperature: float,
        max_tokens: int,
        top_p: float,
        stop: list[str] | None = None,
    ) -> ALIAResponse:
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
                    top_p=top_p,
                    stop=stop,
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

                return ALIAResponse(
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
                    "ALIA request failed (attempt %d/%d): %s",
                    attempt,
                    self.max_retries,
                    exc,
                )
                if attempt < self.max_retries:
                    backoff = 2 ** attempt
                    time.sleep(backoff)

        raise RuntimeError(
            f"ALIA request failed after {self.max_retries} attempts: {last_error}"
        )

    def health_check(self) -> bool:
        """Check if the ALIA endpoint is reachable."""
        try:
            response = self.generate(
                "Hola", temperature=0.1, max_tokens=32
            )
            return bool(response.response)
        except Exception as exc:
            logger.error("Health check failed: %s", exc)
            return False
