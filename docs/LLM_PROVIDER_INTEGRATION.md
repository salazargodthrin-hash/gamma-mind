# LLM Provider Integration Guide

This document explains how to connect the agent research pipeline to any LLM backend:
Anthropic, OpenAI, or any third-party OpenAI-compatible API.

---

## Overview

The agent system uses a `LLMProvider` Protocol — a minimal two-method interface that
any LLM backend can satisfy. The framework ships with two concrete implementations:

| Class | API style | Package needed |
|---|---|---|
| `AnthropicLLMProvider` | Anthropic Messages API | `anthropic>=0.40` (bundled) |
| `OpenAICompatibleLLMProvider` | OpenAI Chat Completions API | `httpx` (bundled) |

A factory function (`build_llm_provider_from_settings`) reads environment variables and
instantiates the right provider automatically. You never need to touch Python code to
switch providers — only `.env` values change.

---

## Quick setup by provider type

### Anthropic (Claude)

```bash
# .env
ANTHROPIC_API_KEY=sk-ant-...
AGENT_ORCHESTRATOR_MODEL=claude-opus-4-6
AGENT_SPECIALIST_MODEL=claude-sonnet-4-6
```

### OpenAI

```bash
# .env
# Minimal — just set OPENAI_API_KEY; provider is auto-detected.
OPENAI_API_KEY=sk-...
AGENT_ORCHESTRATOR_MODEL=gpt-4o
AGENT_SPECIALIST_MODEL=gpt-4o-mini
```

Azure OpenAI:

```bash
OPENAI_API_KEY=<azure-key>
OPENAI_BASE_URL=https://<resource>.openai.azure.com/openai/deployments/<name>
AGENT_ORCHESTRATOR_MODEL=gpt-4o
AGENT_SPECIALIST_MODEL=gpt-4o-mini
```

### Ollama (local, no auth)

```bash
# .env — start Ollama first: ollama serve && ollama pull llama3.2
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
AGENT_ORCHESTRATOR_MODEL=llama3.2
AGENT_SPECIALIST_MODEL=llama3.2
```

### LM Studio (local)

```bash
# .env — start LM Studio local server on port 1234
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=http://localhost:1234/v1
LLM_API_KEY=lm-studio
AGENT_ORCHESTRATOR_MODEL=lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF
AGENT_SPECIALIST_MODEL=lmstudio-community/Meta-Llama-3.1-8B-Instruct-GGUF
```

### Together AI

```bash
# .env
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.together.xyz/v1
LLM_API_KEY=your-together-key
AGENT_ORCHESTRATOR_MODEL=meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo
AGENT_SPECIALIST_MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo
```

### Groq

```bash
# .env
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=gsk_...
AGENT_ORCHESTRATOR_MODEL=llama-3.3-70b-versatile
AGENT_SPECIALIST_MODEL=llama-3.1-8b-instant
```

### Anthropic-compatible proxy / gateway

```bash
# .env — a gateway that speaks the Anthropic Messages API
LLM_PROVIDER=anthropic
LLM_API_KEY=your-gateway-key
LLM_BASE_URL=https://my-gateway.example.com
AGENT_ORCHESTRATOR_MODEL=claude-opus-4-6
AGENT_SPECIALIST_MODEL=claude-sonnet-4-6
```

---

## All environment variables

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `""` (auto) | `anthropic` \| `openai` \| `openai_compatible` |
| `LLM_BASE_URL` | `""` | Override endpoint URL. Setting this without `LLM_PROVIDER` implies `openai_compatible` |
| `LLM_API_KEY` | `""` | Generic API key. Takes precedence over all vendor-specific keys |
| `LLM_TIMEOUT` | `120` | Request timeout in seconds |
| `LLM_MAX_RETRIES` | `3` | Retries on `429` / `5xx` errors (exponential backoff) |
| `ANTHROPIC_API_KEY` | `""` | Anthropic key — auto-selects Anthropic provider when set |
| `OPENAI_API_KEY` | `""` | OpenAI key — auto-selects OpenAI provider when set |
| `OPENAI_BASE_URL` | `""` | Override base URL for OpenAI provider (Azure, custom proxy); defaults to `https://api.openai.com/v1` |
| `AGENT_ORCHESTRATOR_MODEL` | `claude-opus-4-6` | Model for the synthesis / orchestrator step |
| `AGENT_SPECIALIST_MODEL` | `claude-sonnet-4-6` | Model for each specialist analyst |

### Provider auto-detection priority

When `LLM_PROVIDER` is not set, the factory infers the provider type:

```
1. LLM_BASE_URL set                            → openai_compatible
2. LLM_API_KEY set (no base_url)               → anthropic
3. OPENAI_API_KEY set                          → openai  (uses OPENAI_BASE_URL or api.openai.com/v1)
4. ANTHROPIC_API_KEY set                       → anthropic
5. Nothing set                                 → None  (deterministic fallback)
```

---

## Verifying your configuration

Run the built-in diagnostics command at any time:

```bash
python -m app doctor llm
```

This command:
1. Prints your current configuration (API key masked)
2. Sends a 1-token auth probe to confirm the key is accepted
3. Sends a minimal tool-use probe to confirm the model supports function calling

```bash
# Test a specific model
python -m app doctor llm --model gpt-4o

# Skip the capability probe (auth check only, zero token cost)
python -m app doctor llm --skip-capabilities
```

Example output when everything is working:

```
─────────────────── LLM Provider Diagnostics ───────────────────
              Configuration
┏━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Setting            ┃ Value                                ┃
┡━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ LLM_PROVIDER       │ openai_compatible                    │
│ LLM_BASE_URL       │ http://localhost:11434/v1             │
│ API key source     │ LLM_API_KEY                          │
│ API key            │ ********ama                          │
│ LLM_TIMEOUT        │ 120s                                 │
│ LLM_MAX_RETRIES    │ 3                                    │
│ Orchestrator model │ llama3.2                             │
│ Specialist model   │ llama3.2                             │
└────────────────────┴──────────────────────────────────────┘

✓  Provider built: OpenAI-compatible
✓  Auth: Authentication successful (GET /models)
✓  Capabilities: Tool use supported (finish_reason=tool_calls)

✓  All checks passed — agent mode is ready.
```

---

## How the protocol works

All agent code talks to the `LLMProvider` Protocol, not to any specific SDK:

```python
@runtime_checkable
class LLMProvider(Protocol):
    def create_message(
        self,
        model: str,
        system: str,
        messages: list[dict],   # Anthropic message format
        tools: list[dict],      # Anthropic tool schema format
        max_tokens: int = 8096,
    ) -> Any:
        # Response must have:
        #   .content     list of blocks (.type, .text / .id / .name / .input)
        #   .stop_reason "end_turn" | "tool_use"
        ...
```

`AnthropicLLMProvider` passes messages directly to the Anthropic SDK.

`OpenAICompatibleLLMProvider` translates transparently:
- Anthropic message format → OpenAI `messages` array (system as first message, `tool_result` blocks → `role: "tool"` messages)
- Anthropic tool schemas (`input_schema`) → OpenAI function schemas (`parameters`)
- OpenAI response (`choices[0].message`) → Anthropic-shaped response object

The specialist and orchestrator code never knows which provider is in use.

---

## Adding a custom provider

To add a provider that doesn't fit either format (e.g., a proprietary API), implement
the Protocol:

```python
class MyCustomProvider:
    """Minimal implementation of the LLMProvider Protocol."""

    def create_message(self, model, system, messages, tools, max_tokens=8096):
        # Call your API here
        # Return an object with:
        #   .content     = list of _TextBlock / _ToolUseBlock objects
        #   .stop_reason = "end_turn" | "tool_use"
        ...

    def verify_auth(self):
        # Optional — used by `doctor llm`
        return True, "Custom provider auth OK"

    def verify_capabilities(self, model):
        # Optional — used by `doctor llm`
        return True, "Tool use assumed supported"
```

Inject it directly:

```python
from gamma_mind.agent.orchestrator import ResearchOrchestrator

orch = ResearchOrchestrator(
    llm_provider=MyCustomProvider(),
    orchestrator_model="my-big-model",
    specialist_model="my-fast-model",
)
note = orch.research("NVDA")
```

---

## Connection tuning

```bash
# Increase timeout for slow local models
LLM_TIMEOUT=300

# Disable retries (useful when debugging)
LLM_MAX_RETRIES=0

# Aggressive retry for unreliable endpoints
LLM_MAX_RETRIES=5
LLM_TIMEOUT=60
```

Retries use exponential backoff: 2s, 4s, 8s… capped at 30s. Only `429` (rate-limit),
`500`, `502`, `503`, `504` responses trigger a retry. Auth errors (`401`) are
immediately raised without retry.

---

## Model requirements

The agent pipeline requires **tool/function calling support**. Verify compatibility
with `python -m app doctor llm`.

| Provider | Compatible models (examples) |
|---|---|
| Anthropic | All Claude models (claude-haiku, claude-sonnet, claude-opus) |
| OpenAI | gpt-4o, gpt-4o-mini, gpt-4-turbo, gpt-3.5-turbo |
| Ollama | llama3.2, llama3.1, mistral-nemo, qwen2.5, command-r |
| Together AI | Llama 3.x Instruct, Mistral Instruct |
| Groq | llama-3.3-70b-versatile, llama-3.1-8b-instant |

Models that do **not** support tool calling will fail the capability check with a clear
error message. Use `--skip-capabilities` if you want to bypass the check for testing.

---

## Fallback behaviour

When no LLM credentials are configured, the `research` command automatically falls back
to the deterministic pipeline — the same computation run by the `analyze` command.
This means the system always produces useful output regardless of LLM availability.

```bash
# Agent mode (requires LLM key)
python -m app research --ticker NVDA

# Deterministic fallback (always works)
python -m app analyze --ticker NVDA
```
