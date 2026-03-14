# GammaMind

> **DISCLAIMER**: This project is for **educational and research purposes only**.  It does **not** constitute financial, investment, or trading advice. Past performance does not predict future results. Trading involves substantial risk of loss. Never trade or invest based solely on automated signals or this tool.  The authors and contributors assume no liability for any losses incurred.

GammaMind is a modular Python framework for short-term equity analysis combining a **deterministic
multi-agent pipeline** with an optional
**LLM specialist layer** (Claude, OpenAI, Ollama, or any OpenAI-compatible endpoint).

---

## What it does

Given a ticker and a horizon (e.g. `NVDA`, 10 days), the system:

1. Fetches OHLCV bars and the full options chain
2. Runs 8 specialist agents across 5 sequential phases:
   - **MarketDataAgent** — OHLCV + options chain + risk-free rate
   - **TechnicalAnalysisAgent** — EMA, RSI, MACD, Bollinger Bands, ATR, VWAP → signal
   - **OptionsFlowAgent** — max pain, GEX, call/put walls, IV, OI skew → signal
   - **MarketMakerPositioningAgent** — dealer gamma regime, squeeze risk
   - **ForecastAgent** — weighted synthesis → directional bias + Friday close targets
   - **StrategyAgent** — bull/bear spreads, condors, straddle avoidance
   - **RiskAgent** — 6-category risk flags, scenario analysis, position sizing
   - **ReportAgent** — 13-section structured analyst memo
3. Detects cross-agent signal disagreements and flags them
4. Saves a reloadable `AnalysisMemory` to `~/.gamma_mind/sessions/`
5. Optionally routes reasoning through Claude/GPT/Llama specialist agents (LLM mode)

## Limitations

This framework is designed exclusively for highly liquid US equities that have active and deep options markets. Analysis results may be incomplete, inaccurate, or unreliable for illiquid stocks, non-US assets, or instruments lacking sufficient options data.

All outputs are provided for educational and research purposes only. The project makes no guarantees regarding accuracy, completeness, or suitability for any trading or investment decisions.

---

## Quick start

### 1. Install

```bash
# Python 3.11+ required
git clone https://github.com/salazargodthrin-hash/gamma-mind.git gamma-mind && cd gamma-mind
pip install -e ".[dev]"      # or: uv sync --extra dev

# Copy config template
cp .env.example .env
```

No API keys are needed for the deterministic pipeline — `yfinance` is the free default.

---

## Quickstart by scenario

### Zero config — no API keys

```bash
# Full 8-agent deterministic analysis
python -m app analyze --ticker NVDA --horizon 10d

# Options-focused Friday range forecast
python -m app weekly-close --ticker NVDA
```

Reports are saved as Markdown in `./reports/`. Nothing else needed.

---

### With Anthropic Claude (agent / research mode)

1. Get a key at <https://console.anthropic.com>
2. Add it to `.env`:

```bash
ANTHROPIC_API_KEY=sk-ant-...
```

3. Run:

```bash
python -m app research --ticker NVDA --horizon 10d
python -m app doctor llm    # verify config
```

That's it. The orchestrator model defaults to `claude-opus-4-6` and the
specialist model defaults to `claude-sonnet-4-6`. Override in `.env`:

```bash
AGENT_ORCHESTRATOR_MODEL=claude-opus-4-6
AGENT_SPECIALIST_MODEL=claude-sonnet-4-6
```

---

### With OpenAI

1. Get a key at <https://platform.openai.com/api-keys>
2. Add it to `.env` — no other variables required:

```bash
OPENAI_API_KEY=sk-...
```

3. Optionally change the models:

```bash
AGENT_ORCHESTRATOR_MODEL=gpt-4o
AGENT_SPECIALIST_MODEL=gpt-4o-mini
```

4. Run:

```bash
python -m app research --ticker NVDA
python -m app doctor llm
```

The provider is **auto-detected** from `OPENAI_API_KEY` — you do not need
to set `LLM_PROVIDER=openai`.

#### Azure OpenAI

```bash
OPENAI_API_KEY=<azure-key>
OPENAI_BASE_URL=https://<resource>.openai.azure.com/openai/deployments/<name>
AGENT_ORCHESTRATOR_MODEL=gpt-4o
AGENT_SPECIALIST_MODEL=gpt-4o-mini
```

---

### With a local model (Ollama)

```bash
# Start Ollama first
ollama serve
ollama pull llama3.2

# .env
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
AGENT_ORCHESTRATOR_MODEL=llama3.2
AGENT_SPECIALIST_MODEL=llama3.2
```

```bash
python -m app research --ticker NVDA
python -m app doctor llm
```

### With Groq (fast inference)

```bash
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=gsk_...
AGENT_ORCHESTRATOR_MODEL=llama-3.3-70b-versatile
AGENT_SPECIALIST_MODEL=llama-3.1-8b-instant
```

### 2. Read the report

Reports are saved as Markdown files in `./reports/`. The 13-section memo covers:
market facts, technical readings, options structure, MM positioning, scenarios,
base/alt forecasts, Friday range, trade ideas, risk controls, and invalidation levels.

---

## CLI reference

```
python -m app <command> [options]
```

| Command | Description |
|---|---|
| `analyze` | Full 8-agent deterministic analysis |
| `weekly-close` | Options-focused Friday range forecast |
| `research` | LLM specialist + synthesis pipeline (falls back to `analyze` if no key) |
| `doctor llm` | Verify LLM provider config, auth, and tool-use capability |

### `analyze`

```bash
python -m app analyze --ticker NVDA
python -m app analyze --ticker NVDA --horizon 5d
python -m app analyze --ticker AAPL --horizon 2w --output ./reports
python -m app analyze --ticker NVDA --no-options    # skip options chain (faster)
python -m app analyze --ticker NVDA --json          # also save JSON snapshot
python -m app analyze --ticker NVDA --quiet         # suppress terminal table
```

### `weekly-close`

```bash
python -m app weekly-close --ticker NVDA
python -m app weekly-close --ticker NVDA --output ./reports
```

Focused on options pinning, max pain, gamma walls, and the 1σ/2σ Friday close bands.

### `research`

```bash
python -m app research --ticker NVDA --horizon 10d
python -m app research --ticker NVDA --no-options    # skip options specialist
python -m app research --ticker NVDA --quiet
```

Runs three LLM specialists (technical, options, macro) in parallel, runs a debate
round if contradictions are detected, then synthesises a `ResearchNote`. Saves a
Markdown report to `./reports/`. Falls back to the deterministic pipeline if no
LLM credentials are configured.

### `doctor llm`

```bash
python -m app doctor llm                    # check default specialist model
python -m app doctor llm --model gpt-4o    # check a specific model
python -m app doctor llm --skip-capabilities  # auth check only, no token cost
```

Prints config summary, confirms auth, and verifies tool-use support.

---

## Configuration

Copy `.env.example` to `.env` and fill in the values you need.

### Minimal (no keys — deterministic pipeline only)

```bash
# .env — nothing else needed
SYMBOL=NVDA
```

### With Anthropic Claude (agent mode)

```bash
ANTHROPIC_API_KEY=sk-ant-...
AGENT_ORCHESTRATOR_MODEL=claude-opus-4-6
AGENT_SPECIALIST_MODEL=claude-sonnet-4-6
```

### With OpenAI

```bash
# Minimal — provider is auto-detected from OPENAI_API_KEY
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

### With a local model (Ollama)

```bash
# Start Ollama first: ollama serve && ollama pull llama3.2
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
AGENT_ORCHESTRATOR_MODEL=llama3.2
AGENT_SPECIALIST_MODEL=llama3.2
```

See [docs/LLM_PROVIDER_INTEGRATION.md](docs/LLM_PROVIDER_INTEGRATION.md) for all
provider options (Groq, Together AI, LM Studio, Azure OpenAI, custom proxies) and
connection tuning.

### Market data providers (optional upgrades)

```bash
# Polygon.io — options snapshot with server-side Greeks + historical options
POLYGON_API_KEY=your_key

# Databento — options chain via OPRA.PILLAR (all US options exchanges)
# New accounts get $125 in free historical credits: https://databento.com
# Install the SDK: pip install databento
DATABENTO_API_KEY=your_key

# FRED — accurate 13-week T-bill risk-free rate
FRED_API_KEY=your_key
RISK_FREE_RATE_DEFAULT=0.05   # fallback when FRED/^IRX unavailable
```

Without these keys the system uses **yfinance** (free, no registration) for all market
data. Options Greeks are computed locally via Black-Scholes on the yfinance-supplied IV.

### All settings

| Variable | Default | Description |
|---|---|---|
| `SYMBOL` | `NVDA` | Default ticker |
| `LLM_PROVIDER` | auto | `anthropic` \| `openai` \| `openai_compatible` |
| `LLM_BASE_URL` | — | Override endpoint URL (any provider) |
| `LLM_API_KEY` | — | Override API key (takes precedence over vendor-specific keys) |
| `LLM_TIMEOUT` | `120` | LLM request timeout (seconds) |
| `LLM_MAX_RETRIES` | `3` | Retries on 429/5xx |
| `ANTHROPIC_API_KEY` | — | Anthropic key — auto-selects Anthropic provider |
| `OPENAI_API_KEY` | — | OpenAI key — auto-selects OpenAI provider |
| `OPENAI_BASE_URL` | — | Override base URL for OpenAI provider (Azure, proxies) |
| `AGENT_ORCHESTRATOR_MODEL` | `claude-opus-4-6` | Synthesis model |
| `AGENT_SPECIALIST_MODEL` | `claude-sonnet-4-6` | Analyst model |
| `POLYGON_API_KEY` | — | Polygon.io key |
| `DATABENTO_API_KEY` | — | Databento key — options chain via OPRA.PILLAR |
| `FRED_API_KEY` | — | FRED API key |
| `RISK_FREE_RATE_DEFAULT` | `0.05` | Fallback risk-free rate |
| `REPORT_DIR` | `reports` | Output directory |
| `BACKTEST_MONTHS` | `12` | Walk-forward backtest window |
| `LOG_LEVEL` | `INFO` | `DEBUG` \| `INFO` \| `WARNING` |

---

## Running tests

```bash
# All offline tests (no network, no API keys) — fast
python -m pytest tests/ \
  --ignore=tests/test_backtest.py \
  --ignore=tests/test_providers.py \
  --ignore=tests/test_orchestrator.py \
  -q
# → 667 tests, ~3 seconds

# Full suite including live yfinance calls (requires network)
python -m pytest tests/ -v

# With coverage
python -m pytest tests/ --cov=src --cov=app --cov-report=term-missing
```

The three files excluded from the offline run (`test_backtest`, `test_providers`,
`test_orchestrator`) make live yfinance requests. All other tests inject fake providers.

---

## Architecture

### Two entry points

```
python -m app analyze    →  MultiAgentOrchestrator  (deterministic, always works)
python -m app research   →  ResearchOrchestrator    (LLM layer on top of same tools)
```

### Multi-agent pipeline (deterministic)

```
Phase 0  MarketDataAgent           fetch OHLCV + chain + rate
Phase 1  TechnicalAnalysisAgent  ──┐  run in parallel
         OptionsFlowAgent        ──┤
         MarketMakerPositioning  ──┘
         ↓ ConsensusEngine: cross-agent disagreement detection
Phase 2  ForecastAgent             weighted synthesis → bias + targets
Phase 3  StrategyAgent (optional)  strategy candidates
         RiskAgent    (optional)   risk flags, veto authority
Phase 4  ReportAgent               13-section analyst memo
         ↓ AnalysisMemory saved to ~/.gamma_mind/sessions/
```

### LLM agent layer (research mode)

```
Phase 1  Technical specialist  ──┐  parallel tool-use loops (Claude/GPT/Llama)
         Options specialist    ──┤  each calls the same deterministic tools
         Macro specialist      ──┘
         ↓ contradiction detection
Phase 2  Debate round (if contradictions found)
Phase 3  Orchestrator synthesis → ResearchNote
Phase 4  Strategy proposals
```

All LLM specialists call the same 17 deterministic tools (4 market + 13 analytics).
The LLM decides which tools to call and interprets the results; the tools themselves
are always deterministic.

### Provider pattern

Every external dependency is injected through a typed Protocol interface:

```python
OHLCVProvider    # fetch_bars(), fetch_context()
OptionsProvider  # fetch_chain()
RateProvider     # get_rate()
LLMProvider      # create_message()
```

Swap providers in `.env`; inject mocks in tests. The pipeline code never imports
a specific SDK directly.

### File layout

```
gamma-mind/
├── app/
│   ├── __main__.py          CLI: analyze, weekly-close, research, doctor
│   ├── orchestrator.py      Deterministic AnalysisOrchestrator
│   └── providers/           OHLCVProvider, OptionsProvider, RateProvider impls
│       ├── yfinance_provider.py   free default
│       ├── polygon_provider.py    Polygon.io OHLCV + options (requires POLYGON_API_KEY)
│       └── databento_provider.py  Databento OPRA.PILLAR options (requires DATABENTO_API_KEY)
│
├── src/gamma_mind/
│   ├── config.py            pydantic-settings (reads .env)
│   ├── schemas.py           all domain Pydantic models
│   │
│   ├── market_data/         OHLCV + options chain fetching
│   ├── options_analytics/   Black-Scholes, max pain, GEX, walls, normaliser
│   ├── technical/           EMA/RSI/MACD/BB/ATR/VWAP + regime + levels
│   ├── forecast/            composite scoring + Friday expected-move range
│   ├── strategy/            spread / condor / straddle proposals
│   ├── backtest/            walk-forward backtest: technical + options-aware (run_backtest_with_options)
│   ├── report/              10-section Markdown report generator
│   │
│   ├── agent/               LLM research pipeline (research command)
│   │   ├── llm_provider.py  AnthropicLLMProvider, OpenAICompatibleLLMProvider,
│   │   │                    build_llm_provider_from_settings()
│   │   ├── specialist.py    tool-use loop per specialist type
│   │   ├── debate.py        contradiction detection + debate round
│   │   ├── orchestrator.py  ResearchOrchestrator
│   │   └── tool_runner.py   dispatches LLM tool calls → deterministic modules
│   │
│   └── multi_agent/         deterministic multi-agent architecture
│       ├── agents/          8 specialist agent classes (BaseAgent + one per agent)
│       ├── agent_specs/     AgentInstructionSpec for each agent (role, goals, tools)
│       ├── tools/           17 tools: 4 market + 13 analytics
│       ├── schemas/         Pydantic models: base, plan, session, validation, memory
│       ├── disagreement/    ConsensusEngine, detector, resolver
│       ├── memory_store.py  disk persistence for AnalysisMemory
│       └── orchestrator.py  MultiAgentOrchestrator: phases 0–4 + memory
│
├── tests/                   667 tests; 3 files need network (yfinance)
├── docs/
│   ├── API_INTEGRATION.md         external APIs, field mapping, Greeks, fallbacks
│   ├── TOOL_INTERFACES.md         all 17 tools — I/O schemas, access control
│   ├── SETUP_AND_CONFIG.md        installation, env config, provider switching
│   └── LLM_PROVIDER_INTEGRATION.md  LLM providers, doctor command, custom endpoints
└── .env.example             annotated config template
```

---

## Outputs

### Deterministic pipeline (`analyze`)

- **Directional bias**: 5d and 10d signal with confidence (FACT + INFERENCE labels)
- **Friday close forecast**: point estimate, 1σ and 2σ confidence bands
- **Composite score**: technical 40% + options 40% + MM positioning 10% + regime 10%
- **Key levels**: support, resistance, max pain, gamma flip, call wall, put wall
- **Strategy proposals**: bull/bear spread, iron condor, straddle avoidance
- **13-section analyst memo** with epistemic labels (`[FACT]`, `[INFERENCE]`, `[RECOMMENDATION]`)
- **Session memory** at `~/.gamma_mind/sessions/TICKER/<session_id>.json`

### LLM pipeline (`research`)

All of the above, plus:
- Three specialist analyst views (technical, options, macro) with reasoning traces
- Optional debate record when specialists disagree
- Synthesis narrative from orchestrator model
- Tool call audit trail

---

## Session memory

Every analysis run saves a structured, reloadable `AnalysisMemory`:

```python
from gamma_mind.multi_agent.memory_store import MemoryStore

store = MemoryStore()

# List sessions
for s in store.list_sessions("NVDA"):
    print(s["session_id"], s["bias"], s["confidence"])

# Load most recent
memory = store.load_latest("NVDA")
print(memory.price_context.spot)
print(memory.synthesized_view.bias.value)
print([h.hypothesis for h in memory.hypotheses])
```

---

## Options analytics status

| Function | Status |
|---|---|
| `greeks.black_scholes()` | ✅ Full BS Greeks (delta, gamma, vega, theta) |
| `max_pain.compute_max_pain()` | ✅ Implemented |
| `gamma_exposure.compute_gex()` | ✅ GEX, flip level, squeeze risk |
| `walls.compute_walls()` | ✅ Call wall, put wall, OI ratio |
| `walls.oi_weighted_expected_close()` | ✅ Centre-of-mass expected close |
| `walls.estimate_pinning_probability()` | ✅ Logistic regression (v1.0-logit) |
| `walls.gamma_squeeze_probability_v2()` | ✅ 4-condition enhanced GEX model (v2.0) |
| `walls.call_wall_magnetism()` | ✅ OI×gamma/dist² gravitational pull score |
| `walls.put_wall_support()` | ✅ Sigmoid-scaled downside support score |
| `walls.iv_skew_slope()` | ✅ Linear regression on log-moneyness |
| `PolygonOHLCVProvider` | ✅ Implemented (requires `POLYGON_API_KEY`) |
| `PolygonOptionsProvider` | ✅ Implemented (supports `as_of` time-travel) |
| `DatabentoOptionsProvider` | ✅ Implemented (requires `DATABENTO_API_KEY`, OPRA.PILLAR) |
| Historical options backtest | ✅ `run_backtest_with_options()` (requires Polygon `as_of`) |

---

## Documentation

| Document | Contents |
|---|---|
| [docs/LLM_PROVIDER_INTEGRATION.md](docs/LLM_PROVIDER_INTEGRATION.md) | LLM providers, `doctor llm`, custom endpoints, connection tuning |
| [docs/API_INTEGRATION.md](docs/API_INTEGRATION.md) | Market data APIs, field mapping, Greeks, fallback strategy |
| [docs/TOOL_INTERFACES.md](docs/TOOL_INTERFACES.md) | All 17 tools — I/O schemas, access control, error handling |
| [docs/SETUP_AND_CONFIG.md](docs/SETUP_AND_CONFIG.md) | Full setup guide, env config, provider switching |

---

## License

This project is licensed under the [MIT License](LICENSE) — educational and research use only.