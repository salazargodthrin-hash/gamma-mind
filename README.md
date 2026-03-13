# NVDA Trading Research Agent

> **DISCLAIMER**: This project is for educational and research purposes only.
> It does not constitute financial advice. Trading involves substantial risk of loss.

A modular, production-grade Python framework for short-term equity analysis:
1–2 week directional bias, Friday close forecasting, options structure analysis,
automated strategy proposals, and a full multi-agent reasoning pipeline.

---

## Quick start

```bash
# Install dependencies (Python 3.11+ required)
cp .env.example .env          # fill in API keys (optional – free path works without them)
uv sync --extra dev           # or: pip install -e ".[dev]"

# Full analysis (deterministic multi-agent pipeline)
python -m app analyze --ticker NVDA --horizon 10d

# Friday close forecast only
python -m app weekly-close --ticker NVDA

# LLM agent mode (requires ANTHROPIC_API_KEY in .env)
python -m app research --ticker NVDA --horizon 10d

# Walk-forward backtest (technical signals, 12-month default)
uv run nvda-agent backtest_cmd --symbol NVDA --months 12

# Run tests
python -m pytest tests/ --ignore=tests/test_backtest.py \
  --ignore=tests/test_providers.py --ignore=tests/test_orchestrator.py -q
```

---

## How the agent system works

The multi-agent pipeline runs 8 specialist agents across 5 sequential phases:

```
Phase 0  MarketDataAgent      — fetches OHLCV, options chain, risk-free rate
Phase 1  TechnicalAnalysisAgent  — EMA/RSI/MACD/BB/ATR/VWAP → directional score
         OptionsFlowAgent        — max pain, GEX, walls, IV → options signal
         MarketMakerPositioningAgent  — dealer regime, gamma squeeze risk (optional)
  ↓  ConsensusEngine validates cross-agent signal alignment
Phase 2  ForecastAgent        — combines Phase 1 → bias + Friday price targets
Phase 3  StrategyAgent        — strategy candidates (optional)
         RiskAgent            — 6-category risk flags + scenario analysis (optional)
Phase 4  ReportAgent          — compiles 13-section analyst decision memo
  ↓  AnalysisMemory saved to ~/.nvda_agent/sessions/TICKER/<session_id>.json
```

Every agent:
- Has a formal `AgentInstructionSpec` (role, goals, constraints, failure behavior)
- Calls tools only through `ToolRegistry` (enforces access control)
- Produces a typed Pydantic output with an `AgentPlan` artifact (hypothesis, evidence, gaps)
- Records epistemic labels: `FACT` / `INFERENCE` / `RECOMMENDATION`

The `research` command adds an LLM layer (Claude tool-use) on top of the same deterministic
tools. It falls back to the deterministic pipeline when `ANTHROPIC_API_KEY` is absent.

---

## Where APIs are connected

All external data access flows through typed **Provider Protocol** interfaces
(`app/providers/base.py`). No agent or tool ever calls an API directly.

| Provider | Data | Credentials | Status |
|---|---|---|---|
| yfinance | OHLCV, options chain (no server Greeks), ^IRX rate | **None required** | ✅ Default |
| Polygon.io | OHLCV, options snapshot + Greeks, **historical options** | `POLYGON_API_KEY` | 🔲 TODO stub |
| Tradier | Options chain with **live server-side Greeks** | `TRADIER_API_KEY` | 🔲 TODO stub |
| FRED | Accurate 13-week T-bill risk-free rate | `FRED_API_KEY` | Planned |
| Anthropic Claude | LLM specialist agents + orchestrator | `ANTHROPIC_API_KEY` | ✅ Implemented |

Provider selection is automatic — set API keys in `.env` and the registry picks the
richest available option. See [`docs/API_INTEGRATION.md`](docs/API_INTEGRATION.md) for
full field mapping, Greek computation, and fallback strategy.

---

## Credential configuration

```bash
# Copy template
cp .env.example .env

# Minimum for deterministic analysis (no keys needed)
# → python -m app analyze --ticker NVDA

# Add for accurate risk-free rate
FRED_API_KEY=your_key_here

# Add for LLM agent mode
ANTHROPIC_API_KEY=your_key_here

# Override Claude models (defaults shown)
AGENT_ORCHESTRATOR_MODEL=claude-opus-4-6
AGENT_SPECIALIST_MODEL=claude-sonnet-4-6
```

See [`.env.example`](.env.example) for the complete list and
[`docs/SETUP_AND_CONFIG.md`](docs/SETUP_AND_CONFIG.md) for step-by-step setup.

---

## Project structure

```
nvda-agent/
│
├── app/                          ← Primary CLI  (python -m app)
│   ├── __main__.py               analyze, weekly-close, research commands
│   ├── orchestrator.py           Deterministic fallback pipeline
│   └── providers/
│       ├── base.py               OHLCVProvider, OptionsProvider, RateProvider protocols
│       ├── registry.py           Auto-selects best available provider
│       ├── yfinance_provider.py  Free default (no credentials)
│       ├── polygon_provider.py   TODO: Polygon.io (paid)
│       └── tradier_provider.py   TODO: Tradier (free sandbox / paid live)
│
├── src/nvda_agent/
│   ├── config.py                 pydantic-settings (reads .env)
│   ├── schemas.py                All domain Pydantic models
│   │
│   ├── market_data/              OHLCV + options chain fetching
│   ├── options_analytics/        Black-Scholes Greeks, max pain, GEX, walls
│   ├── technical/                EMA, RSI, MACD, BB, ATR, VWAP, Stochastic, regime
│   ├── forecast/                 Composite scoring + Friday expected-move range
│   ├── strategy/                 Strategy proposals (spreads, condors, straddles)
│   ├── backtest/                 Walk-forward technical backtest
│   ├── report/                   10-section Markdown report generator
│   │
│   ├── agent/                    LLM research pipeline (research command)
│   │   ├── specialist.py         Claude tool-use specialists (technical/options/macro)
│   │   ├── debate.py             Contradiction detection + debate round
│   │   └── orchestrator.py       ResearchOrchestrator: parallel → debate → synthesis
│   │
│   └── multi_agent/              Deterministic multi-agent architecture
│       ├── agents/               8 specialist agents (base.py + one file per agent)
│       ├── agent_specs/          AgentInstructionSpec for each agent (role, goals, tools)
│       ├── tools/                17 tools: 4 market (fetch) + 13 analytics
│       ├── schemas/              Pydantic models: base, plan, session, validation, memory
│       ├── disagreement/         ConsensusEngine, detector, resolver
│       ├── memory_store.py       Disk persistence for AnalysisMemory
│       └── orchestrator.py       MultiAgentOrchestrator — phases 0–4 + memory
│
├── tests/                        500+ tests; offline tests ignore test_backtest/providers/orchestrator
│   ├── conftest.py               Shared fixtures + synthetic data builders
│   ├── test_agent_specs.py       67 tests: spec schema, all 8 agents, system_prompt rendering
│   ├── test_session_memory.py    35 tests: AnalysisMemory models, MemoryStore, integration
│   ├── test_multi_agent_*.py     Agent planning, cross-agent validation, orchestrator
│   └── test_*.py                 Options analytics, technical, forecast, backtest, report
│
└── docs/
    ├── API_INTEGRATION.md        External APIs, field mapping, Greek computation, fallbacks
    ├── TOOL_INTERFACES.md        All 17 tools — input/output schemas, access control
    └── SETUP_AND_CONFIG.md       Installation, .env config, CLI workflows, provider switching
```

---

## Outputs

### `analyze` / `weekly-close`
- **Directional bias**: 5d and 10d signal with confidence score
- **Friday close forecast**: point estimate + 1σ and 2σ bands
- **Composite scoring**: technical (40%) + options (40%) + MM positioning (10%) + regime (10%)
- **Key levels**: support, resistance, max pain, gamma flip, call wall, put wall
- **Strategy proposals**: stock swing, bull/bear spread, iron condor, straddle avoidance
- **13-section analyst memo** with epistemic labels saved to `reports/`
- **Session memory** saved to `~/.nvda_agent/sessions/TICKER/<session_id>.json`

### `research` (LLM mode)
- Three specialist views (technical, options, macro) via Claude tool-use
- Cross-specialist debate round surfacing contradictions
- Synthesised `ResearchNote` with directional view and strategy candidates
- Falls back to deterministic pipeline if `ANTHROPIC_API_KEY` is absent

---

## Documentation

| Document | Contents |
|---|---|
| [`docs/API_INTEGRATION.md`](docs/API_INTEGRATION.md) | External APIs, credentials, field mapping, Greek computation, fallback strategy |
| [`docs/TOOL_INTERFACES.md`](docs/TOOL_INTERFACES.md) | All 17 tools — I/O schemas, access control, error handling |
| [`docs/SETUP_AND_CONFIG.md`](docs/SETUP_AND_CONFIG.md) | Installation, env config, CLI workflows, provider switching |

---

## Options analytics — implementation status

| Function | Status |
|---|---|
| `greeks.black_scholes()` | ✅ Implemented (full BS Greeks) |
| `greeks.enrich_chain()` | ✅ Implemented |
| `max_pain.compute_max_pain()` | ✅ Implemented |
| `gamma_exposure.compute_gex()` | ✅ Implemented (GEX, flip level, squeeze risk) |
| `walls.compute_walls()` | ✅ Implemented (call wall, put wall, OI ratio) |
| `walls.oi_weighted_expected_close()` | ✅ Implemented |
| `walls.estimate_pinning_probability()` | 🔲 TODO (logistic regression model) |
| `walls.gamma_squeeze_probability_v2()` | 🔲 TODO (enhanced GEX model) |
| `walls.call_wall_magnetism()` | 🔲 TODO |
| `walls.put_wall_support()` | 🔲 TODO |
| `walls.iv_skew_slope()` | 🔲 TODO (OTM skew regression) |
| Provider: `PolygonOHLCVProvider` | 🔲 TODO |
| Provider: `PolygonOptionsProvider` | 🔲 TODO |
| Provider: `TradierOptionsProvider` | 🔲 TODO |
| Backtest: historical options | 🔲 TODO (requires Polygon `as_of` parameter) |

---

## Architecture decisions

**Provider pattern** — All external data access uses typed Protocol interfaces. Swap
yfinance → Polygon → Tradier by setting API keys. Inject mock providers in tests
(zero network calls in 500+ offline tests).

**Pydantic everywhere** — Every cross-module data structure is a `pydantic.BaseModel`.
Internal pandas/numpy computation is fine; anything crossing a module boundary must be typed.

**No mock data in production paths** — `DataUnavailableError` is raised instead of
returning fake data. The orchestrator degrades gracefully (technical-only forecast) when
options data is unavailable.

**Epistemic labeling** — Every output section is labeled `FACT`, `INFERENCE`,
`RECOMMENDATION`, or `META`. The report preserves source agent labels; ReportAgent
never promotes its own FACT label onto reasoning sections.

**Session memory** — Every analysis run produces a serialisable `AnalysisMemory`
(Pydantic v2 JSON round-trip) saved to disk, enabling future runs to restore context
without re-fetching data.

---

## License

MIT — educational / research use only.
