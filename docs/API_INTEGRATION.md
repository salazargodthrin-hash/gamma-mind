# API Integration Guide

This document covers every external data source the system may connect to, how credentials are configured, how raw API data maps into internal schemas, and how the system degrades when a source is unavailable.

---

## Provider architecture

All external data access goes through typed **Protocol interfaces** defined in `app/providers/base.py`. No agent, tool, or analytics module ever calls an external API directly — everything flows through a provider that satisfies one of three protocols:

```
OHLCVProvider   → fetch_bars(symbol, timeframe, lookback_days) → list[OHLCVBar]
                   fetch_context(symbols, lookback_days)        → dict[str, list[OHLCVBar]]
OptionsProvider → fetch_chain(symbol, expiration, max_expirations) → OptionsChain
RateProvider    → get_rate() → float
```

The **provider registry** (`app/providers/registry.py`) inspects environment variables at startup and selects the richest available implementation for each protocol. Callers receive the protocol type, not the concrete class, so providers are fully substitutable.

---

## External data sources

### 1. yfinance (free, default)

| Property | Value |
|---|---|
| Credentials | **None required** |
| Data types | Daily OHLCV, 15m/5m intraday, options chain (basic), ^IRX T-bill rate |
| Coverage | Global equities + ETFs with options |
| Rate limits | Unofficial; ~2 000 req/day before throttling; built-in 1 s sleep between chain fetches |
| Reliability | High for OHLCV; options chain sometimes incomplete for thinly-traded names |

**Provider classes:**
- `YFinanceOHLCVProvider` — implements `OHLCVProvider`; uses `yfinance.Ticker.history()`
- `YFinanceOptionsProvider` — implements `OptionsProvider`; uses `yfinance.Ticker.option_chain()`
- `YFinanceRateProvider` — implements `RateProvider`; fetches `^IRX` close price ÷ 100

**Field mapping — OHLCV:**

| yfinance column | Internal field (`OHLCVBar`) | Notes |
|---|---|---|
| `Open` | `open: float` | |
| `High` | `high: float` | |
| `Low` | `low: float` | |
| `Close` | `close: float` | Adjusted close |
| `Volume` | `volume: float` | |
| index (DatetimeIndex) | `ts: datetime` | Converted to UTC-aware datetime |

**Field mapping — Options chain:**

| yfinance field | Internal field (`OptionsChain`) | Notes |
|---|---|---|
| `strike` | `contracts[*].strike` | |
| `lastPrice` | `contracts[*].last_price` | Often stale; IV is the primary signal |
| `bid` / `ask` | `contracts[*].bid` / `ask` | |
| `impliedVolatility` | `contracts[*].implied_volatility` | Pre-computed by yfinance; no Greeks |
| `openInterest` | `contracts[*].open_interest` | |
| `volume` | `contracts[*].volume` | |
| `contractType` | `contracts[*].option_type` | `"call"` or `"put"` |
| `expirationDate` (selected) | `expiration: date` | Top-level field |
| `underlyingPrice` | `spot_price: float` | Populated from `Ticker.info["regularMarketPrice"]` |

**Missing Greeks / IV handling:**
- yfinance does **not** provide server-side Greeks (delta, gamma, vega, theta).
- IV from yfinance is returned as-is; zero-IV rows are treated as missing.
- Greeks are computed locally via `options_analytics/greeks.py` (Black-Scholes) using the yfinance-supplied IV, spot, strike, time-to-expiry, and the current risk-free rate.
- If IV is zero or missing for a contract, that contract is excluded from GEX computation (`gamma_contracts_used` counter reflects this).

---

### 2. Polygon.io (paid — TODO stub)

| Property | Value |
|---|---|
| Credentials | `POLYGON_API_KEY` in `.env` |
| Data types | OHLCV (daily + minute), options snapshot, **historical options** (Greeks, OI, IV by date) |
| Plans | Starter (delayed), Developer, Advanced (real-time) |
| Rate limits | Tier-dependent; Starter: 5 req/min; Developer+: unlimited |
| Status | **TODO — stub in `app/providers/polygon_provider.py`** |

**Provider classes (not yet implemented):**
- `PolygonOHLCVProvider` — implements `OHLCVProvider`
- `PolygonOptionsProvider` — implements `OptionsProvider`; would use `v3/snapshot/options/{ticker}` endpoint

**Key advantage over yfinance:** Polygon provides server-side Greeks (delta, gamma, vega, theta, rho) and historical options data via the `as_of` parameter, enabling future backtesting of options strategies.

**When active:** Registry selects Polygon when `POLYGON_API_KEY` is set. Currently falls back to yfinance because the stub raises `NotImplementedError`.

---

### 3. Databento (usage-based pricing — implemented)

| Property | Value |
|---|---|
| Credentials | `DATABENTO_API_KEY` in `.env` |
| Dataset | `OPRA.PILLAR` — all US equity options via the OPRA consolidated feed |
| Data types | Options definitions (strike, expiry, option type) + daily OHLCV + open interest |
| Rate limits | Usage-based pricing; new accounts receive $125 in free credits |
| Status | **Implemented in `app/providers/databento_provider.py`** |

**Provider class:**
- `DatabentoOptionsProvider` — implements `OptionsProvider`

**Key advantage:** Full OPRA options coverage with historical time-travel via date ranges — the same code path works for live data and backtesting. Greeks are not provided by Databento; Black-Scholes is applied downstream.

**When active:** Registry selects Databento when `DATABENTO_API_KEY` is set and `POLYGON_API_KEY` is not set.

---

### 4. FRED (St. Louis Fed — optional)

| Property | Value |
|---|---|
| Credentials | `FRED_API_KEY` in `.env` (free registration) |
| Data types | 13-week T-bill yield (series `TB3MS`) for accurate risk-free rate |
| Rate limits | 1 000 req/day per key |
| Status | Planned; `config.py` reserves the key |

**Fallback chain for risk-free rate:**
1. FRED `TB3MS` series (most accurate, daily updated)
2. yfinance `^IRX` close price ÷ 100 (free, slightly delayed)
3. `RISK_FREE_RATE_DEFAULT` from config (default: `0.05`)

---

### 5. Anthropic Claude API (agent mode)

| Property | Value |
|---|---|
| Credentials | `ANTHROPIC_API_KEY` in `.env` |
| Models | Orchestrator: `claude-opus-4-6` (default); Specialists: `claude-sonnet-4-6` (default) |
| Usage | Powers `python -m app research` command (ResearchOrchestrator) |
| Rate limits | Per-plan; tool-use loops consume extra tokens |
| Status | Implemented; falls back to deterministic pipeline when key is absent |

**Model selection:**
- Override via `AGENT_ORCHESTRATOR_MODEL` and `AGENT_SPECIALIST_MODEL` env vars.
- Defaults are set in `src/gamma_mind/config.py` and documented in `.env.example`.

---

## Provider selection logic

The registry (`app/providers/registry.py`) applies this priority order:

```
OHLCV:    Polygon (if POLYGON_API_KEY set) → yfinance (always available)
Options:  Polygon (if POLYGON_API_KEY set) → Databento (if DATABENTO_API_KEY set) → yfinance
Rate:     FRED (if FRED_API_KEY set)       → yfinance ^IRX       → config default
```

When running `python -m app analyze`, the registry is invoked once at startup and the selected providers are injected into the pipeline. You can also inject providers directly for testing:

```python
from app.providers.yfinance_provider import YFinanceOHLCVProvider, YFinanceOptionsProvider, YFinanceRateProvider
from gamma_mind.multi_agent.orchestrator import MultiAgentOrchestrator

orchestrator = MultiAgentOrchestrator(
    ohlcv_provider=YFinanceOHLCVProvider(),
    options_provider=YFinanceOptionsProvider(),
    rate_provider=YFinanceRateProvider(),
)
```

---

## Exception hierarchy

Defined in `app/providers/base.py`:

```
ProviderError                 — base class for all provider failures
  DataUnavailableError        — data exists but could not be fetched (network, throttle, ticker delisted)
  CredentialsMissingError     — key required but not set; raised at registry selection time
```

The multi-agent orchestrator catches `DataUnavailableError` at each tool call and records the failure in the `AnalysisSession`. It never raises provider errors to the caller — missing data degrades output sections instead of crashing the pipeline.

---

## Internal schema normalisation

### `OHLCVBar` (Pydantic model in `src/gamma_mind/schemas.py`)

```
ts:     datetime  (UTC-aware)
open:   float
high:   float
low:    float
close:  float     (adjusted)
volume: float
```

All timestamps are normalised to UTC-aware `datetime` objects at ingestion time. yfinance returns tz-localised timestamps; the provider normalises them before constructing `OHLCVBar`.

### `OptionsChain` (Pydantic model in `src/gamma_mind/schemas.py`)

```
symbol:           str
expiration:       date
spot_price:       float
contracts:        list[OptionContract]
  .strike:        float
  .option_type:   Literal["call", "put"]
  .bid:           float
  .ask:           float
  .last_price:    float
  .implied_volatility: float    # 0.0 if unavailable
  .open_interest: int
  .volume:        int
  .delta:         Optional[float]   # None if not computed
  .gamma:         Optional[float]
  .vega:          Optional[float]
  .theta:         Optional[float]
```

Greeks fields (`delta`, `gamma`, `vega`, `theta`) are `None` when raw chain data is used. `greeks.enrich_chain()` populates them via Black-Scholes; this is always called automatically when the `FetchChainTool` runs.

### Handling missing open interest / volume

- Zero OI rows are included in the raw chain but **excluded from max pain and GEX calculations**.
- Zero volume rows are included but flagged; the `DataQualityReport` returned by `MarketDataAgent` tracks `ohlcv_bars_count` and notes when chain data is sparse.
- `ChainNormalizer` (`options_analytics/chain_normalizer.py`) deduplicates strike-expiry pairs, drops invalid IV rows, and emits a `NormalizedChain` used by all downstream analytics.

---

## Black-Scholes Greeks computation

When server-side Greeks are unavailable (yfinance path), the system computes them locally:

```
d1 = [ln(S/K) + (r + σ²/2)·T] / (σ·√T)
d2 = d1 − σ·√T

Call delta = N(d1)
Put delta  = N(d1) − 1          (equivalent to −N(−d1))
Gamma      = N′(d1) / (S·σ·√T)
Vega       = S·N′(d1)·√T / 100  (per 1% IV change)
Theta      = [−S·N′(d1)·σ / (2√T) − r·K·e^{−rT}·N(d2)] / 365  (calls)
```

Where: `S` = spot, `K` = strike, `r` = risk-free rate, `σ` = implied volatility, `T` = time-to-expiry in years.

**Edge cases:**
- `T ≤ 0` (expired contracts): delta = 1.0 (call ITM) or 0.0 (call OTM), all other Greeks = 0.0.
- `σ ≤ 0` (zero IV): gamma = 0.0, delta computed with σ = 1e-10 to avoid division by zero.
- Deep ITM/OTM contracts with extreme d1: scipy `norm.cdf` handles numerical stability.

---

## Fallback strategy summary

| Data | Primary | Fallback 1 | Fallback 2 | Fallback 3 |
|---|---|---|---|---|
| OHLCV | Polygon | yfinance | — | Error → technical-only mode |
| Options chain | Polygon | Databento | yfinance | Error → options section omitted |
| Greeks | Server (Polygon) | Black-Scholes (local) | — | Zero-IV rows excluded |
| Risk-free rate | FRED | yfinance ^IRX | Config default (0.05) | — |
| Claude models | Anthropic API | — | — | Deterministic pipeline |

The deterministic pipeline (`app/orchestrator.py`) is always available as a final fallback — it requires only yfinance and produces directional bias, Friday range, and strategy proposals without any LLM calls.
