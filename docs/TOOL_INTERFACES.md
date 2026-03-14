# Tool Interfaces Reference

This document describes all 17 internal tools available in the multi-agent pipeline.
Tools are the only way agents interact with data — no agent calls a provider or analytics
module directly.

---

## Tool system overview

Every tool is a class that inherits from `BaseTool` (`src/gamma_mind/multi_agent/tools/base.py`).
The `ToolRegistry` enforces access control: a tool call is rejected if the calling
agent's name is not in the tool's `_allowed_agents` frozenset.

```python
# Agent calls a tool through the registry
result = self._run_tool("compute_technical_indicators", bars=[...])

# ToolResult shape
result.success: bool
result.data:    Any     # tool-specific dict or scalar; None on failure
result.error:   str     # non-empty when success=False
result.elapsed_ms: float
```

All tool failures are **non-fatal** — the agent receives `ToolResult(success=False)` and
decides how to handle the gap (log to reasoning trace, use fallback, skip metric).

---

## Market data tools

Source file: `src/gamma_mind/multi_agent/tools/market.py`

### `fetch_ohlcv`

| Property | Value |
|---|---|
| Class | `FetchOHLCVTool` |
| Allowed agents | `MarketDataAgent` |
| Purpose | Fetch daily OHLCV bars for the target symbol |

**Input:**
```
symbol:        str   — ticker (e.g. "NVDA")
lookback_days: int   — calendar days of history (default 90)
```

**Output dict:**
```
bars: list[dict]   — each bar: {date, open, high, low, close, volume}
count: int         — number of bars returned
symbol: str        — echoed from input
```

**Notes:**
- Results are cached on the `ToolRegistry` by `(symbol, lookback_days)` for the lifetime of the session — subsequent calls within the same analysis run return immediately.
- Serialises `OHLCVBar.ts` as ISO-8601 string (`date` key) for JSON-safe passing between tools.

---

### `fetch_context`

| Property | Value |
|---|---|
| Class | `FetchContextTool` |
| Allowed agents | `MarketDataAgent` |
| Purpose | Fetch recent bars for peer/index symbols (QQQ, SOXX, SMH, SPY, VIX) |

**Input:**
```
symbols:       list[str]  — e.g. ["QQQ", "SOXX", "VIX"]
lookback_days: int        — calendar days (default 30)
```

**Output dict:**
```
context: dict[str, list[dict]]   — symbol → list of bar dicts (same shape as fetch_ohlcv)
symbols_fetched: list[str]
symbols_failed:  list[str]       — partial failures do not fail the whole call
```

---

### `fetch_chain`

| Property | Value |
|---|---|
| Class | `FetchChainTool` |
| Allowed agents | `MarketDataAgent` |
| Purpose | Fetch the full options chain (all expirations) with Black-Scholes Greeks |

**Input:**
```
symbol:          str           — ticker
expiration:      Optional[str] — ISO date; None = fetch all available expirations
max_expirations: int           — cap on number of expirations (default 4)
```

**Output dict:**
```
contracts_by_expiration: dict[str, list[dict]]
  "<YYYY-MM-DD>": list of contract dicts
    strike:             float
    option_type:        "call" | "put"
    bid:                float
    ask:                float
    last_price:         float
    implied_volatility: float
    open_interest:      int
    volume:             int
    delta:              float | null
    gamma:              float | null
    vega:               float | null
    theta:              float | null
spot_price:     float
symbol:         str
expirations:    list[str]       — ISO date strings, sorted ascending
```

**Notes:**
- Greeks are populated via Black-Scholes (`greeks.enrich_chain()`) on every chain fetch — not stored raw from yfinance.
- Chain is cached by `(symbol, max_expirations)` within the session.
- Contracts with zero IV are included in the output but Greeks are set to `null`.

---

### `fetch_risk_free_rate`

| Property | Value |
|---|---|
| Class | `FetchRiskFreeRateTool` |
| Allowed agents | `MarketDataAgent` |
| Purpose | Get the current annualised risk-free rate |

**Input:** none (no parameters)

**Output dict:**
```
rate:   float   — annualised rate (e.g. 0.053 = 5.3 %)
source: str     — "fred" | "yfinance_irx" | "config_default"
```

---

## Technical analytics tools

Source file: `src/gamma_mind/multi_agent/tools/analytics.py`

### `compute_technical_indicators`

| Property | Value |
|---|---|
| Allowed agents | `TechnicalAnalysisAgent`, `ForecastAgent` |
| Purpose | Full indicator suite from OHLCV bars |

**Input:**
```
bars: list[dict]   — same shape as fetch_ohlcv output
```

**Output dict:**
```
ema9:        float | null
ema21:       float | null
ema50:       float | null
ema200:      float | null
rsi14:       float | null    — 0–100 scale
macd:        float | null    — MACD line
macd_signal: float | null    — signal line
macd_hist:   float | null    — histogram (MACD − signal)
bb_upper:    float | null    — Bollinger upper band (2σ)
bb_mid:      float | null    — Bollinger mid (20-period SMA)
bb_lower:    float | null    — Bollinger lower band (2σ)
atr14:       float | null    — Average True Range, 14-period
vwap:        float | null    — Volume-Weighted Average Price
stoch_k:     float | null    — Stochastic %K (14-period)
stoch_d:     float | null    — Stochastic %D (3-period smoothed %K)
```

**Implementation notes:**
- RSI edge cases: all-gain window → 100.0; all-loss window → NaN (returned as null).
- VWAP is session-VWAP computed over the full bars window.
- Minimum bars required: EMA200 needs ≥200 bars; shorter windows return null for long EMAs only.

---

### `find_price_levels`

| Property | Value |
|---|---|
| Allowed agents | `TechnicalAnalysisAgent` |
| Purpose | Identify key support/resistance price levels |

**Input:**
```
bars: list[dict]
```

**Output dict:**
```
support_levels:    list[float]   — up to 3 swing-low levels, sorted descending
resistance_levels: list[float]   — up to 3 swing-high levels, sorted ascending
pivot:             float | null  — classic pivot point (H+L+C)/3
vpoc:              float | null  — Volume Point of Control
```

---

### `classify_market_regime`

| Property | Value |
|---|---|
| Allowed agents | `TechnicalAnalysisAgent`, `ForecastAgent` |
| Purpose | Classify macro market regime from peer/index context bars |

**Input:**
```
context_bars: dict[str, list[dict]]   — output of fetch_context
```

**Output dict:**
```
regime:        str   — "RISK_ON" | "RISK_OFF" | "NEUTRAL" | "VOLATILE"
qqq_trend:     str   — "bullish" | "bearish" | "neutral"
soxx_trend:    str   — same scale
vix_level:     str   — "low" (<18) | "normal" (18-25) | "elevated" (25-35) | "extreme" (>35)
regime_score:  float — −1.0 (full risk-off) to +1.0 (full risk-on)
```

---

### `score_technical_signals`

| Property | Value |
|---|---|
| Allowed agents | `TechnicalAnalysisAgent` |
| Purpose | Convert indicator values → composite directional signal score |

**Input:**
```
indicators: dict   — output of compute_technical_indicators
spot:       float  — current price (for relative EMA positioning)
```

**Output dict:**
```
composite_score: float        — −1.0 (strongly bearish) to +1.0 (strongly bullish)
signal:          str          — AgentSignal value string
component_scores: dict
  ema_trend: float            — weight 0.25
  rsi:       float            — weight 0.20
  macd:      float            — weight 0.20
  bollinger: float            — weight 0.15
  stochastic: float           — weight 0.10
  vwap:      float            — weight 0.10
confidence:  float            — 0.0–1.0; driven by how many indicators are non-null
```

**Scoring logic:**
- `ema_trend` (0.25): +1.0 if price > EMA9 > EMA21 > EMA50; -1.0 for reverse; partial credit for partial stacks.
- `rsi` (0.20): +1.0 if RSI < 35 (oversold recovery); −1.0 if RSI > 65 (overbought).
- `macd` (0.20): sign of MACD histogram; magnitude-scaled.
- `bollinger` (0.15): band position; < lower band = oversold, > upper = overbought.
- `stochastic` (0.10): same oversold/overbought logic as RSI.
- `vwap` (0.10): price vs VWAP direction.

---

## Options analytics tools

### `compute_max_pain`

| Property | Value |
|---|---|
| Allowed agents | `OptionsFlowAgent` |
| Purpose | Find the strike price that minimises total option seller pain at expiry |

**Input:**
```
chain: dict   — single-expiration dict from contracts_by_expiration
spot:  float
```

**Output dict:**
```
max_pain_strike: float
pain_curve:      dict[str, float]   — strike → total pain value (for charting)
distance_from_spot_pct: float       — (max_pain - spot) / spot * 100
```

---

### `compute_gex`

| Property | Value |
|---|---|
| Allowed agents | `OptionsFlowAgent`, `MarketMakerPositioningAgent` |
| Purpose | Compute dealer Gamma Exposure — sign and magnitude |

**Input:**
```
chain: dict    — single-expiration dict with delta + gamma fields populated
spot:  float
```

**Output dict:**
```
total_gex:              float   — $ per 1% move (negative = dealer short gamma)
positive_gamma:         float   — GEX from call contracts
negative_gamma:         float   — GEX from put contracts
gamma_flip_level:       float | null  — strike where net GEX crosses zero
squeeze_risk:           float   — 0.0–1.0; proximity to flip + magnitude
gamma_availability:     str     — "full" | "partial" | "unavailable"
gamma_contracts_used:   int
gamma_contracts_total:  int
```

**Interpretation:**
- `total_gex > 0`: dealers are long gamma → they sell rallies and buy dips → stabilising.
- `total_gex < 0`: dealers are short gamma → they buy rallies and sell dips → amplifying.
- `squeeze_risk > 0.65`: HIGH gamma squeeze risk flagged by RiskAgent.

---

### `compute_walls`

| Property | Value |
|---|---|
| Allowed agents | `OptionsFlowAgent`, `MarketMakerPositioningAgent` |
| Purpose | Identify call wall and put wall from OI concentration |

**Input:**
```
chain: dict    — single-expiration dict
spot:  float
```

**Output dict:**
```
call_wall:       float | null   — highest OI call strike above spot
put_wall:        float | null   — highest OI put strike below spot
oi_ratio:        float | null   — put OI / call OI at walls
call_wall_oi:    int
put_wall_oi:     int
```

---

### `compute_oi_skew`

| Property | Value |
|---|---|
| Allowed agents | `OptionsFlowAgent` |
| Purpose | Measure the put/call open interest skew across strikes |

**Input:**
```
chain: dict
spot:  float
```

**Output dict:**
```
oi_skew:             float   — put_oi / (put_oi + call_oi); 0.5 = neutral
skew_label:          str     — "put_heavy" | "neutral" | "call_heavy"
atm_window_strikes:  list[float]   — strikes within 5% of spot used for ATM computation
```

---

### `get_atm_iv`

| Property | Value |
|---|---|
| Allowed agents | `OptionsFlowAgent` |
| Purpose | Extract at-the-money implied volatility |

**Input:**
```
chain: dict
spot:  float
```

**Output dict:**
```
atm_iv:            float       — annualised IV of the ATM straddle
call_iv:           float | null
put_iv:            float | null
weekly_expected_move: float    — spot × atm_iv × √(days_to_expiry / 252)
days_to_expiry:    int
iv_environment:    str         — "low" (<0.25) | "normal" (0.25–0.45) | "high" (>0.45)
```

---

### `score_options_signals`

| Property | Value |
|---|---|
| Allowed agents | `OptionsFlowAgent` |
| Purpose | Convert options metrics → composite directional signal score |

**Input:**
```
max_pain:    float
call_wall:   float | null
put_wall:    float | null
atm_iv:      float
oi_skew:     float
spot:        float
gex:         float | null
```

**Output dict:**
```
composite_score: float          — −1.0 to +1.0
signal:          str            — AgentSignal value string
component_scores: dict
  max_pain_pull:   float        — spot vs max pain direction
  wall_channel:    float        — price within call/put wall channel
  oi_skew:         float        — skew direction (put-heavy = bearish)
  iv_regime:       float        — neutral; IV level itself is not directional
  gex_regime:      float        — positive GEX = stabilising bias
confidence:  float
```

---

### `compute_positioning_score`

| Property | Value |
|---|---|
| Allowed agents | `MarketMakerPositioningAgent` |
| Purpose | Synthesise GEX, walls, and skew into a unified MM positioning assessment |

**Input:**
```
gex:         dict    — output of compute_gex
walls:       dict    — output of compute_walls
oi_skew:     float
spot:        float
```

**Output dict:**
```
dealer_regime:      str     — "long_gamma" | "short_gamma" | "near_flip" | "neutral"
squeeze_risk:       float   — 0.0–1.0
hedging_pressure:   str     — "buy_dips" | "sell_rallies" | "amplifying" | "neutral"
key_strikes:        list[float]   — sorted union of flip_level, call_wall, put_wall
positioning_score:  float   — −1.0 to +1.0 (dealer directional pressure)
```

---

### `compute_forecast_score`

| Property | Value |
|---|---|
| Allowed agents | `ForecastAgent` |
| Purpose | Combine technical, options, and regime signals into a final directional forecast |

**Input:**
```
technical_score:  float   — from score_technical_signals
options_score:    float   — from score_options_signals
positioning:      dict    — from compute_positioning_score
regime:           dict    — from classify_market_regime
```

**Output dict:**
```
combined_score:    float          — weighted composite
bias_5d:           str            — AgentSignal string
bias_10d:          str            — AgentSignal string (longer horizon, wider uncertainty)
confidence_5d:     float
confidence_10d:    float
component_weights: dict
  technical:   0.40
  options:     0.40
  positioning: 0.10
  regime:      0.10
```

---

### `compute_price_targets`

| Property | Value |
|---|---|
| Allowed agents | `ForecastAgent` |
| Purpose | Compute point estimate and confidence intervals for the Friday close |

**Input:**
```
spot:             float
atm_iv:           float
atr14:            float | null
bias_score:       float     — from compute_forecast_score.combined_score
confidence:       float
days_to_friday:   int       — 1–5
```

**Output dict:**
```
point_estimate:   float     — spot adjusted by bias × confidence × move_size
range_low_1sigma: float     — point − 1σ move
range_high_1sigma: float    — point + 1σ move
range_low_2sigma: float
range_high_2sigma: float
expected_move:    float     — spot × atm_iv × √(days_to_friday / 252)
atr_fallback:     bool      — True when expected_move computed from ATR instead of IV
```

---

## Deterministic vs reasoning boundaries

| Boundary | Rule |
|---|---|
| **Deterministic** | All 17 tools are fully deterministic — same inputs → same outputs, no randomness, no LLM calls |
| **Reasoning** | Each agent's `run()` method decides which tools to call, in what order, and how to interpret results |
| **LLM boundary** | Only `app/agent/` (ResearchOrchestrator path) makes LLM calls; `multi_agent/` is fully rule-based |
| **Provider boundary** | Market tools call providers; analytics tools never touch external APIs |
| **Session cache** | `fetch_ohlcv` and `fetch_chain` results are cached; analytics tools are never cached (fast enough) |

---

## Error handling summary

| Scenario | Tool behaviour | Agent action |
|---|---|---|
| Provider network error | `ToolResult(success=False, error=...)` | Log to reasoning trace; skip dependent metrics |
| Zero-IV contract | Greeks set to `null` in output | GEX computation excludes the contract |
| Insufficient bars (< 14 for RSI) | Short-period indicators return `null` | Score uses only available components |
| Invalid chain dict shape | `ToolResult(success=False)` | Agent flags DATA_QUALITY_LOW risk |
| Access control violation | `ToolResult(success=False, error="access denied")` | Should never happen; indicates spec misconfiguration |

All tools wrap their computation in `self._timed(fn)` which catches all exceptions and converts them to `ToolResult(success=False)`. The agent layer never receives an uncaught exception from a tool call.
