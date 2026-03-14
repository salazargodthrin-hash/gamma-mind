"""LLM provider protocol and implementations.

Supported providers
-------------------
AnthropicLLMProvider
    Wraps the official Anthropic SDK.  Supports custom base_url (for
    Anthropic-compatible proxies), timeout, and max_retries.

OpenAICompatibleLLMProvider
    Speaks the OpenAI Chat Completions API over plain httpx – no openai
    package required.  Works with any OpenAI-compatible endpoint:
    OpenAI, Azure OpenAI, vLLM, Ollama, LM Studio, Together AI, Groq,
    local llama.cpp servers, etc.

    The provider translates transparently between the Anthropic message
    format used internally (tool_use / tool_result blocks) and the
    OpenAI format expected by the endpoint.

Factory
-------
build_llm_provider_from_settings(settings)
    Reads config and returns the appropriate provider, or None when no
    credentials are configured.

Verification helpers
--------------------
Both concrete classes expose:
    verify_auth()          -> tuple[bool, str]   – lightweight auth check
    verify_capabilities()  -> tuple[bool, str]   – tool-use smoke-test
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional, Protocol, TypeAlias, runtime_checkable

MessageParam: TypeAlias = dict[str, Any]
ToolSchema: TypeAlias = dict[str, Any]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal interface for sending messages to an LLM.

    The response object must expose:
      .content     – list of blocks, each with a ``.type`` attribute
                     "text"     → block has ``.text: str``
                     "tool_use" → block has ``.id``, ``.name``, ``.input`` (dict)
      .stop_reason – "end_turn" | "tool_use"
    """

    def create_message(
        self,
        model: str,
        system: str,
        messages: list[MessageParam],
        tools: list[ToolSchema],
        max_tokens: int = 8096,
    ) -> Any:
        """Send a message and return a response object."""
        ...


# ---------------------------------------------------------------------------
# Shared response-shape adapters
# ---------------------------------------------------------------------------


class _TextBlock:
    __slots__ = ("type", "text")

    def __init__(self, text: str) -> None:
        self.type = "text"
        self.text = text


class _ToolUseBlock:
    __slots__ = ("type", "id", "name", "input")

    def __init__(self, id: str, name: str, input: dict) -> None:  # noqa: A002
        self.type = "tool_use"
        self.id = id
        self.name = name
        self.input = input


class _LLMResponse:
    """Unified response wrapper returned by both provider implementations."""

    __slots__ = ("content", "stop_reason")

    def __init__(self, content: list, stop_reason: str) -> None:
        self.content = content
        self.stop_reason = stop_reason


# ---------------------------------------------------------------------------
# AnthropicLLMProvider
# ---------------------------------------------------------------------------


class AnthropicLLMProvider:
    """Production LLM provider backed by the Anthropic Messages API.

    Parameters
    ----------
    api_key:      Anthropic API key.
    base_url:     Optional custom endpoint (e.g. an Anthropic-compatible proxy).
    timeout:      Request timeout in seconds (default 120).
    max_retries:  Number of automatic retries on transient errors (default 3).
    """

    def __init__(
        self,
        api_key: str,
        *,
        base_url: Optional[str] = None,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "The 'anthropic' package is required for agent mode. "
                "Install it with: pip install anthropic"
            ) from exc

        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": timeout,
            "max_retries": max_retries,
        }
        if base_url:
            kwargs["base_url"] = base_url

        self._client = anthropic.Anthropic(**kwargs)
        self._base_url = base_url

    def create_message(
        self,
        model: str,
        system: str,
        messages: list[MessageParam],
        tools: list[ToolSchema],
        max_tokens: int = 8096,
    ) -> Any:
        logger.debug("Anthropic request: model=%s  messages=%d", model, len(messages))
        return self._client.messages.create(
            model=model,
            system=system,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
        )

    # ------------------------------------------------------------------
    # Verification helpers (used by `doctor llm`)
    # ------------------------------------------------------------------

    def verify_auth(self) -> tuple[bool, str]:
        """Check that the API key is accepted via a 1-token probe message."""
        try:
            import anthropic

            self._client.messages.create(
                model="claude-haiku-4-5-20251001",
                system="test",
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
                max_tokens=1,
            )
            return True, "Authentication successful"
        except Exception as exc:  # noqa: BLE001
            try:
                import anthropic as _ant
                if isinstance(exc, _ant.AuthenticationError):
                    return False, f"Invalid API key: {exc}"
            except ImportError:
                pass
            return False, f"Connection error: {exc}"

    def verify_capabilities(self, model: str) -> tuple[bool, str]:
        """Verify that *model* supports tool use."""
        try:
            resp = self._client.messages.create(
                model=model,
                system="You are a test assistant. Always call the ping tool.",
                messages=[{"role": "user", "content": "ping"}],
                tools=[{
                    "name": "ping",
                    "description": "Ping tool for capability verification.",
                    "input_schema": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                    },
                }],
                max_tokens=64,
            )
            if resp.stop_reason in ("tool_use", "end_turn"):
                return True, f"Tool use supported (stop_reason={resp.stop_reason})"
            return False, f"Unexpected stop_reason: {resp.stop_reason}"
        except Exception as exc:  # noqa: BLE001
            return False, f"Tool capability check failed: {exc}"


# ---------------------------------------------------------------------------
# OpenAICompatibleLLMProvider
# ---------------------------------------------------------------------------


class _AuthError(Exception):
    pass


class OpenAICompatibleLLMProvider:
    """LLM provider for any OpenAI Chat-Completions-compatible endpoint.

    Uses httpx directly — no ``openai`` package required.  Translates
    transparently between Anthropic message/tool formats (used internally)
    and OpenAI formats (sent to the endpoint).

    Compatible with: OpenAI, Azure OpenAI, vLLM, Ollama, LM Studio,
    Together AI, Groq, Fireworks AI, and any llama.cpp / mistral.rs server.

    Parameters
    ----------
    api_key:      API key (use a dummy string like "ollama" for local servers).
    base_url:     Full base URL including version prefix, e.g.
                  ``"https://api.openai.com/v1"`` or
                  ``"http://localhost:11434/v1"``.
    timeout:      Request timeout in seconds (default 120).
    max_retries:  Number of retries on 429/5xx responses (default 3).
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        *,
        timeout: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        import httpx  # already a project dependency

        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._max_retries = max_retries
        self._http = httpx.Client(timeout=timeout)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def create_message(
        self,
        model: str,
        system: str,
        messages: list[MessageParam],
        tools: list[ToolSchema],
        max_tokens: int = 8096,
    ) -> _LLMResponse:
        logger.debug("OpenAI-compat request: model=%s  messages=%d", model, len(messages))

        openai_messages = _anthropic_messages_to_openai(system, messages)
        openai_tools = [_anthropic_tool_to_openai(t) for t in tools] if tools else []

        payload: dict[str, Any] = {
            "model": model,
            "messages": openai_messages,
            "max_tokens": max_tokens,
        }
        if openai_tools:
            payload["tools"] = openai_tools
            payload["tool_choice"] = "auto"

        raw = self._post_with_retry("/chat/completions", payload)
        return _openai_response_to_anthropic(raw)

    # ------------------------------------------------------------------
    # Verification helpers (used by `doctor llm`)
    # ------------------------------------------------------------------

    def verify_auth(self) -> tuple[bool, str]:
        """Check connectivity and authentication."""
        # Try GET /models first — cheap, no token cost
        try:
            r = self._http.get(
                f"{self._base_url}/models",
                headers=self._headers(),
            )
            if r.status_code == 200:
                return True, "Authentication successful (GET /models)"
            if r.status_code == 401:
                return False, f"Invalid API key (HTTP 401): {r.text[:200]}"
        except Exception:  # noqa: BLE001
            pass

        # Fallback: tiny chat probe
        try:
            self._post_with_retry("/chat/completions", {
                "model": "gpt-3.5-turbo",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
            })
            return True, "Authentication successful (probe message)"
        except _AuthError as exc:
            return False, f"Invalid API key: {exc}"
        except Exception as exc:  # noqa: BLE001
            return False, f"Connection error: {exc}"

    def verify_capabilities(self, model: str) -> tuple[bool, str]:
        """Verify that *model* supports tool/function calling."""
        try:
            raw = self._post_with_retry("/chat/completions", {
                "model": model,
                "messages": [
                    {"role": "system", "content": "Always call the ping tool."},
                    {"role": "user", "content": "ping"},
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "ping",
                        "description": "Ping tool.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }],
                "tool_choice": "auto",
                "max_tokens": 64,
            })
            finish = raw.get("choices", [{}])[0].get("finish_reason", "unknown")
            return True, f"Tool use supported (finish_reason={finish})"
        except Exception as exc:  # noqa: BLE001
            return False, f"Tool capability check failed: {exc}"

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _post_with_retry(self, path: str, payload: dict) -> dict:
        url = f"{self._base_url}{path}"
        last_exc: Exception = RuntimeError("no attempts made")
        for attempt in range(self._max_retries + 1):
            if attempt:
                time.sleep(min(2 ** attempt, 30))
            try:
                r = self._http.post(url, json=payload, headers=self._headers())
            except Exception as exc:
                last_exc = exc
                logger.debug("OpenAI-compat attempt %d failed: %s", attempt + 1, exc)
                continue

            if r.status_code == 200:
                return r.json()
            if r.status_code == 401:
                raise _AuthError(r.text[:300])
            if r.status_code in (429, 500, 502, 503, 504):
                last_exc = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                logger.debug("OpenAI-compat attempt %d: HTTP %d", attempt + 1, r.status_code)
                continue
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")

        raise RuntimeError(
            f"OpenAI-compatible provider failed after "
            f"{self._max_retries + 1} attempts: {last_exc}"
        )


# ---------------------------------------------------------------------------
# Format translation helpers
# ---------------------------------------------------------------------------


def _anthropic_tool_to_openai(tool: dict) -> dict:
    """Convert an Anthropic tool definition to OpenAI function format."""
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
        },
    }


def _anthropic_messages_to_openai(system: str, messages: list[dict]) -> list[dict]:
    """Convert Anthropic-format messages to OpenAI chat messages.

    Handles:
      - Plain string content (user / assistant)
      - tool_use blocks in assistant turns → assistant with tool_calls
      - tool_result blocks in user turns → individual "tool" role messages
    """
    out: list[dict] = [{"role": "system", "content": system}]

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            tool_calls: list[dict] = []
            for block in content:
                btype = (
                    block.get("type") if isinstance(block, dict)
                    else getattr(block, "type", None)
                )
                if btype == "text":
                    text = (
                        block.get("text") if isinstance(block, dict)
                        else getattr(block, "text", "")
                    )
                    if text:
                        text_parts.append(text)
                elif btype == "tool_use":
                    if isinstance(block, dict):
                        bid, bname, binput = block["id"], block["name"], block["input"]
                    else:
                        bid, bname, binput = block.id, block.name, block.input
                    tool_calls.append({
                        "id": bid,
                        "type": "function",
                        "function": {
                            "name": bname,
                            "arguments": json.dumps(binput),
                        },
                    })
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": " ".join(text_parts) or None,
            }
            if tool_calls:
                entry["tool_calls"] = tool_calls
            out.append(entry)

        elif role == "user":
            has_tool_results = any(
                (b.get("type") if isinstance(b, dict) else getattr(b, "type", None))
                == "tool_result"
                for b in content
            )
            if has_tool_results:
                for block in content:
                    btype = (
                        block.get("type") if isinstance(block, dict)
                        else getattr(block, "type", None)
                    )
                    if btype == "tool_result":
                        if isinstance(block, dict):
                            tid = block.get("tool_use_id", "")
                            tcontent = block.get("content", "")
                        else:
                            tid = getattr(block, "tool_use_id", "")
                            tcontent = getattr(block, "content", "")
                        out.append({
                            "role": "tool",
                            "tool_call_id": tid,
                            "content": (
                                tcontent if isinstance(tcontent, str)
                                else json.dumps(tcontent)
                            ),
                        })
            else:
                texts = []
                for block in content:
                    btype = (
                        block.get("type") if isinstance(block, dict)
                        else getattr(block, "type", None)
                    )
                    if btype == "text":
                        texts.append(
                            block.get("text") if isinstance(block, dict)
                            else getattr(block, "text", "")
                        )
                out.append({"role": "user", "content": " ".join(texts)})

    return out


def _openai_response_to_anthropic(raw: dict) -> _LLMResponse:
    """Wrap an OpenAI chat completion dict as an Anthropic-shaped response."""
    choice = raw.get("choices", [{}])[0]
    message = choice.get("message", {})
    finish_reason = choice.get("finish_reason", "stop")

    content: list[Any] = []

    text = message.get("content") or ""
    if text:
        content.append(_TextBlock(text))

    for tc in message.get("tool_calls") or []:
        fn = tc.get("function", {})
        try:
            args = json.loads(fn.get("arguments", "{}"))
        except json.JSONDecodeError:
            args = {}
        content.append(_ToolUseBlock(
            id=tc.get("id", ""),
            name=fn.get("name", ""),
            input=args,
        ))

    stop_reason = "tool_use" if finish_reason == "tool_calls" else "end_turn"
    return _LLMResponse(content=content, stop_reason=stop_reason)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_llm_provider_from_settings(settings: Any) -> Optional[LLMProvider]:
    """Build the appropriate LLM provider from application settings.

    Priority
    --------
    1. ``LLM_PROVIDER`` explicitly set → use that provider type with LLM_* keys
    2. ``LLM_BASE_URL`` set (LLM_PROVIDER not set) → openai_compatible
    3. ``LLM_API_KEY`` set (no base_url / provider) → anthropic
    4. ``OPENAI_API_KEY`` set → openai (uses OPENAI_BASE_URL or api.openai.com/v1)
    5. ``ANTHROPIC_API_KEY`` set (legacy fallback) → anthropic
    6. No credentials → returns None (deterministic pipeline runs)
    """
    provider_type: str = getattr(settings, "llm_provider", "").strip().lower()
    base_url: str = getattr(settings, "llm_base_url", "").strip()
    api_key: str = getattr(settings, "llm_api_key", "").strip()
    timeout: float = float(getattr(settings, "llm_timeout", 120))
    max_retries: int = int(getattr(settings, "llm_max_retries", 3))
    anthropic_key: str = getattr(settings, "anthropic_api_key", "").strip()
    openai_key: str = getattr(settings, "openai_api_key", "").strip()
    openai_base_url: str = getattr(settings, "openai_base_url", "").strip()

    # Infer provider type when not explicit
    if not provider_type:
        if base_url:
            provider_type = "openai_compatible"
        elif api_key:
            # Generic LLM_API_KEY without a base_url → treat as Anthropic
            provider_type = "anthropic"
        elif openai_key:
            provider_type = "openai"
        elif anthropic_key:
            provider_type = "anthropic"

    if not provider_type:
        return None

    if provider_type == "anthropic":
        effective_key = api_key or anthropic_key
        if not effective_key:
            logger.warning("LLM_PROVIDER=anthropic but no API key found")
            return None
        logger.info(
            "LLM provider: Anthropic%s",
            f" (base_url={base_url})" if base_url else "",
        )
        return AnthropicLLMProvider(
            api_key=effective_key,
            base_url=base_url or None,
            timeout=timeout,
            max_retries=max_retries,
        )

    if provider_type in ("openai", "openai_compatible"):
        # Key resolution: LLM_API_KEY > OPENAI_API_KEY (for openai type)
        effective_key = api_key or openai_key or anthropic_key
        # Base URL resolution: LLM_BASE_URL > OPENAI_BASE_URL > OpenAI default
        effective_base_url = base_url or openai_base_url or "https://api.openai.com/v1"
        if not effective_key:
            logger.warning("LLM_PROVIDER=%s but no API key found", provider_type)
            return None
        logger.info("LLM provider: OpenAI-compatible (base_url=%s)", effective_base_url)
        return OpenAICompatibleLLMProvider(
            api_key=effective_key,
            base_url=effective_base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    logger.warning("Unknown LLM_PROVIDER value %r — no provider built", provider_type)
    return None
