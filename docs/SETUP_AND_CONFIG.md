# Setup and Configuration Guide

This document covers local environment setup, credential configuration, all CLI workflows,
provider switching, and the difference between deterministic and agent (LLM) modes.

---

## Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.11 or higher |
| uv | 0.4+ (recommended) or pip |
| Git | any recent version |

Install `uv` if you don't have it:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## Installation

```bash
# Clone
git clone <repo-url> nvda-agent && cd nvda-agent

# Create virtual environment and install all dependencies
uv sync --extra dev

# Verify installation
python -m pytest tests/ --ignore=tests/test_backtest.py \
  --ignore=tests/test_providers.py --ignore=tests/test_orchestrator.py -q
# Expected: all offline tests pass (500+ tests)
```

Alternatively with pip:
```bash
pip install -e ".[dev]"
```

---

## Environment configuration

Copy the example file and fill in only what you need:

```bash
cp .env.example .env
```

The system works with **zero credentials** — yfinance is the free default for OHLCV and
options data. Add API keys only to unlock higher-quality data sources or agent mode.

### Full `.env` reference

```bash
# ──────────────────────────────────────────────────────────────────────────────
# Default ticker
# ──────────────────────────────────────────────────────────────────────────────
SYMBOL=NVDA

# ──────────────────────────────────────────────────────────────────────────────
# External data providers (all optional)
# ──────────────────────────────────────────────────────────────────────────────

# Polygon.io — OHLCV + options snapshot + historical options
# Obtain at: https://polygon.io/  (TODO: provider not yet implemented)
POLYGON_API_KEY=

# Tradier — live options chain with server-side Greeks
# Obtain at: https://tradier.com/  (TODO: provider not yet implemented)
TRADIER_API_KEY=
TRADIER_SANDBOX=true   # set to false for live (non-sandbox) data

# FRED — accurate 13-week T-bill risk-free rate
# Obtain free key at: https://fred.stlouisfed.org/docs/api/api_key.html
FRED_API_KEY=

# Fallback rate used when FRED + ^IRX both fail
RISK_FREE_RATE_DEFAULT=0.05

# ──────────────────────────────────────────────────────────────────────────────
# Anthropic / Claude (required only for `python -m app research`)
# ──────────────────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY=

# Optional: override the default Claude models
AGENT_ORCHESTRATOR_MODEL=claude-opus-4-6
AGENT_SPECIALIST_MODEL=claude-sonnet-4-6

# ──────────────────────────────────────────────────────────────────────────────
# Pipeline settings
# ──────────────────────────────────────────────────────────────────────────────
REPORT_DIR=reports         # directory where .md reports are saved
BACKTEST_MONTHS=12         # walk-forward backtest window
LOG_LEVEL=INFO             # DEBUG | INFO | WARNING
```

### Where settings are defined

All settings are declared in `src/nvda_agent/config.py` using `pydantic-settings`. The
`Settings` class is instantiated once at import time; downstream code reads from
`settings.polygon_api_key`, `settings.anthropic_api_key`, etc. You can also pass values
as regular environment variables without a `.env` file (CI/CD usage).

---

## CLI workflows

The primary CLI is `python -m app`. A legacy CLI (`uv run nvda-agent`) also exists but
is limited to `run` and `backtest_cmd`.

### `analyze` — full deterministic analysis

```bash
python -m app analyze --ticker NVDA
python -m app analyze --ticker NVDA --horizon 10d
python -m app analyze --ticker NVDA --horizon 5d --no-options   # OHLCV-only, faster
```

Runs the full multi-agent pipeline (`MultiAgentOrchestrator`):
1. **Phase 0** — MarketDataAgent fetches OHLCV, options chain, risk-free rate
2. **Phase 1** — TechnicalAnalysisAgent, OptionsFlowAgent, MarketMakerPositioningAgent run in parallel
3. **Disagreement detection** — ConsensusEngine validates cross-agent signal alignment
4. **Phase 2** — ForecastAgent synthesises all Phase 1 outputs
5. **Phase 3** — StrategyAgent (optional), RiskAgent (optional)
6. **Phase 4** — ReportAgent compiles the 13-section analyst memo
7. **Memory** — AnalysisMemory saved to `~/.nvda_agent/sessions/NVDA/<session_id>.json`

Output: structured `OrchestrationResult` plus a Markdown report saved to `REPORT_DIR`.

### `weekly-close` — Friday range forecast

```bash
python -m app weekly-close --ticker NVDA
```

Focused on options pinning analysis, max pain, gamma walls, and the expected Friday close
range. Faster than full analysis — skips StrategyAgent and RiskAgent.

### `research` — LLM agent mode

```bash
python -m app research --ticker NVDA --horizon 10d
```

Requires `ANTHROPIC_API_KEY`. Runs three LLM specialists (technical, options, macro) in
parallel using Claude tool-use, runs a debate round to surface contradictions, then
synthesises a `ResearchNote` with trading perspectives and strategy candidates.

Falls back automatically to the deterministic pipeline when `ANTHROPIC_API_KEY` is not set.

### `backtest_cmd` — walk-forward backtest (legacy CLI)

```bash
uv run nvda-agent backtest_cmd --symbol NVDA --months 12
```

Walk-forward technical backtest using the scoring model. Options-based strategies are not
included because historical options data requires a paid Polygon subscription.

---

## Running tests

```bash
# All offline tests (fast — no network, no yfinance)
python -m pytest tests/ \
  --ignore=tests/test_backtest.py \
  --ignore=tests/test_providers.py \
  --ignore=tests/test_orchestrator.py \
  -q

# Full suite (requires network — yfinance fetches)
python -m pytest tests/ -v

# Specific test module
python -m pytest tests/test_agent_specs.py -v
python -m pytest tests/test_session_memory.py -v

# With coverage
python -m pytest tests/ --cov=src --cov=app --cov-report=term-missing
```

The three files that require network access (`test_backtest.py`, `test_providers.py`,
`test_orchestrator.py`) use live yfinance calls. All other tests inject fake providers
and run fully offline.

---

## Provider switching

The provider registry automatically selects the richest available provider:

```
OHLCV:    Polygon → yfinance
Options:  Tradier → Polygon → yfinance
Rate:     FRED → yfinance ^IRX → config default
```

To force a specific provider in code (useful for testing):

```python
from app.providers.yfinance_provider import (
    YFinanceOHLCVProvider,
    YFinanceOptionsProvider,
    YFinanceRateProvider,
)
from nvda_agent.multi_agent.orchestrator import MultiAgentOrchestrator

result = MultiAgentOrchestrator(
    ohlcv_provider=YFinanceOHLCVProvider(),
    options_provider=YFinanceOptionsProvider(),
    rate_provider=YFinanceRateProvider(),
).analyze("NVDA")
```

To add a new provider:
1. Create a class in `app/providers/` that satisfies the protocol in `app/providers/base.py`
2. Register it in `app/providers/registry.py` with appropriate precedence logic
3. Add the credential key to `src/nvda_agent/config.py` and `.env.example`

No changes to agents, tools, or analytics modules are required.

---

## Dev vs prod mode

| Setting | Dev | Prod |
|---|---|---|
| `LOG_LEVEL` | `DEBUG` | `INFO` or `WARNING` |
| `TRADIER_SANDBOX` | `true` | `false` |
| `REPORT_DIR` | `reports/` (local) | absolute path or mounted volume |
| API keys | Optional (free path) | Fill in for data quality |
| Test command | `pytest tests/ -v` | CI: offline tests only |

The system has no separate prod/dev configuration files — all settings are driven by
environment variables via `.env` or the shell environment.

---

## Session memory

Every completed `analyze` run saves a structured `AnalysisMemory` file:

```
~/.nvda_agent/sessions/NVDA/<session_id>.json
```

To inspect saved sessions programmatically:

```python
from nvda_agent.multi_agent.memory_store import MemoryStore

store = MemoryStore()

# List all sessions for a ticker
sessions = store.list_sessions("NVDA")
for s in sessions:
    print(s["session_id"], s["created_at"], s["bias"], s["confidence"])

# Load the most recent session
memory = store.load_latest("NVDA")
print(memory.price_context.spot)
print(memory.synthesized_view.bias.value)
print([h.hypothesis for h in memory.hypotheses])

# Load a specific session
memory = store.load("NVDA", "abc123-session-id")
```

The default storage directory (`~/.nvda_agent/sessions/`) can be overridden:

```python
store = MemoryStore(base_dir="/path/to/custom/dir")
```

---

## Agent instruction specs

Every reasoning agent has a formal `AgentInstructionSpec` that defines its role, goals,
allowed tools, and constraints. These are accessible at runtime:

```python
from nvda_agent.multi_agent.agent_specs import get_spec, get_system_prompt

spec = get_spec("TechnicalAnalysisAgent")
print(spec.role)
print(spec.allowed_tools)

# Render as a structured system prompt (for LLM injection)
prompt = get_system_prompt("ForecastAgent", symbol="NVDA")
print(prompt)
```

Specs are defined in `src/nvda_agent/multi_agent/agent_specs/` — one file per agent.
To modify an agent's behaviour, edit its spec file; no Python logic changes are required
for changes that only affect role description, goals, or constraints.

---

## Common issues

| Problem | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: nvda_agent` | Not installed or wrong Python | Run `uv sync` or add `src/` to `PYTHONPATH` |
| `ModuleNotFoundError: app` | Same | Add `.` to `PYTHONPATH`; pyproject.toml sets `pythonpath = ["src", "."]` |
| `DataUnavailableError` on options | yfinance rate limit or delisted ticker | Wait 60 s and retry; try `--no-options` flag |
| `CredentialsMissingError` | Key set in `.env` but not loaded | Check `.env` is in the repo root; check key name spelling |
| `research` command falls back to deterministic | `ANTHROPIC_API_KEY` not set | Set key or use `analyze` instead |
| Session memory not found | `load_latest` called before any analysis | Run `python -m app analyze` at least once |
| Tests fail with network errors | Online tests require yfinance | Use `--ignore` flags to run offline tests only |
