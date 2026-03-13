"""LLM provider protocol and production implementation.

LLMProvider is a runtime_checkable Protocol enabling:
  - Production use: AnthropicLLMProvider wrapping the Anthropic SDK
  - Testing: MockLLMProvider returning scripted responses offline
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal interface for sending messages to an LLM."""

    def create_message(
        self,
        model: str,
        system: str,
        messages: list[dict],
        tools: list[dict],
        max_tokens: int = 8096,
    ) -> Any:
        """Send a message and return a response object.

        The response must have:
          - .content   list of blocks; each block has .type ("text" or "tool_use")
          - .stop_reason  "end_turn" | "tool_use"
        """
        ...


class AnthropicLLMProvider:
    """Production LLM provider backed by the Anthropic Messages API."""

    def __init__(self, api_key: str) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The 'anthropic' package is required for agent mode. "
                "Install it with: pip install anthropic"
            ) from exc
        self._client = anthropic.Anthropic(api_key=api_key)

    def create_message(
        self,
        model: str,
        system: str,
        messages: list[dict],
        tools: list[dict],
        max_tokens: int = 8096,
    ) -> Any:
        logger.debug("LLM request: model=%s  messages=%d", model, len(messages))
        return self._client.messages.create(
            model=model,
            system=system,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
        )
