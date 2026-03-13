# Multi-Agent Architecture — NVDA Research System

> **Educational/research use only. Not financial advice.**

---

## 1. Design Philosophy

The system is built around five principles:

| Principle | Implication |
|-----------|-------------|
| **Epistemic honesty** | Every output is labeled FACT, INFERENCE, or RECOMMENDATION — never mixed silently |
| **Bounded agents** | Each agent has a hard decision boundary; it cannot produce outputs outside its domain |
| **Typed contracts** | All inter-agent communication uses Pydantic schemas — no freeform dicts |
| **Graceful degradation** | Any agent can fail and the pipeline continues with reduced confidence |
| **Confidence calibration** | Confidence is a 4-dimensional score, not a scalar — weighted, not naïve |

---

## 2. Agent Inventory

| Agent | Layer | Input | Output | LLM? | Model |
|-------|-------|-------|--------|------|-------|
| **MarketDataAgent** | FACT | symbol, config | `MarketDataReport` | No | Deterministic |
| **TechnicalAnalysisAgent** | FACT + INFERENCE | `MarketDataReport` | `TechnicalReport` | Optional | Sonnet |
| **OptionsFlowAgent** | FACT + INFERENCE | `MarketDataReport` | `OptionsFlowReport` | Optional | Sonnet |
| **MarketMakerPositioningAgent** | INFERENCE | `OptionsFlowReport` | `MMPositioningReport` | Optional | Sonnet |
| **ForecastAgent** | INFERENCE | Technical + Options + MM | `ForecastReport` | Yes | Opus |
| **StrategyAgent** | RECOMMENDATION | `ForecastReport` + chain | `StrategyReport` | Optional | Sonnet |
| **RiskAgent** | INFERENCE + veto | `ForecastReport` + `StrategyReport` | `RiskReport` | Optional | Sonnet |
| **ReportAgent** | ALL (labeled) | Full session | `FinalReport` | Yes | Haiku |

### Decision Boundaries (what each agent CANNOT do)

```
MarketDataAgent      → cannot interpret data; only fetch, validate, flag quality
TechnicalAnalysisAgent → cannot reference options or macro; only price/volume
OptionsFlowAgent     → cannot reference technicals; only options structure
MMPositioningAgent   → cannot recommend strategies; only infer dealer positioning
ForecastAgent        → cannot recommend trade structures; only direction + magnitude
StrategyAgent        → cannot evaluate risk limits; only structure trades
RiskAgent            → cannot recommend entry; only evaluate and veto
ReportAgent          → cannot produce new analysis; only compile and label
```

---

## 3. Execution Model

### Phase DAG

```
   ┌─────────────────────────────────────────────────────────────────────┐
   │                    ANALYSIS SESSION STATE                            │
   │  (shared typed memory — all agents read/write through it)            │
   └──────────────────────────────┬──────────────────────────────────────┘
                                  │ managed by
                                  ▼
   ┌─────────────────────────────────────────────────────────────────────┐
   │              MultiAgentOrchestrator                                  │
   │  (DAG execution, phase management, retry, disagreement dispatch)     │
   └───────────────────┬─────────────────────────────────────────────────┘
                       │
   ┌───────────────────▼────────────────────────────────────────────────┐
   │  PHASE 1  │  MarketDataAgent                                        │
   │  (always) │  Fetches OHLCV, context bars, options chain, risk rate  │
   │           │  Output: MarketDataReport                               │
   └───────────┴───────────────────────────────────────────────────────┘
                       │ if data quality OK
                       ▼
   ┌───────────────────────────────────────────────────────────────────┐
   │  PHASE 2  │  Parallel (ThreadPoolExecutor)                         │
   │           │  ┌─────────────────────┐  ┌─────────────────────────┐ │
   │           │  │ TechnicalAnalysis   │  │ OptionsFlowAgent        │ │
   │           │  │ Agent               │  │ (skipped if no chain)   │ │
   │           │  │ TechnicalReport     │  │ OptionsFlowReport       │ │
   │           │  └─────────────────────┘  └─────────────────────────┘ │
   └───────────┴───────────────────────────────────────────────────────┘
                       │
                       ▼
   ┌───────────────────────────────────────────────────────────────────┐
   │  PHASE 3a │  MarketMakerPositioningAgent                           │
   │           │  (needs OptionsFlowReport; skipped if unavailable)     │
   │           │  MMPositioningReport                                   │
   └───────────┴───────────────────────────────────────────────────────┘
                       │
                       ▼
   ┌───────────────────────────────────────────────────────────────────┐
   │  PHASE 3b │  DisagreementDetector                                  │
   │           │  Compares Phase 2 outputs for contradictions           │
   │           │  → DisagreementRecord[] logged to session              │
   │           │  → DisagreementResolver (LLM) if contradictions found  │
   └───────────┴───────────────────────────────────────────────────────┘
                       │
                       ▼
   ┌───────────────────────────────────────────────────────────────────┐
   │  PHASE 4  │  ForecastAgent                                         │
   │           │  Synthesises all Phase 2-3 outputs                    │
   │           │  Reads disagreement records to calibrate confidence    │
   │           │  ForecastReport (with price targets + invalidations)  │
   └───────────┴───────────────────────────────────────────────────────┘
                       │
                       ▼
   ┌───────────────────────────────────────────────────────────────────┐
   │  PHASE 5  │  Parallel                                              │
   │           │  ┌─────────────────────┐  ┌─────────────────────────┐ │
   │           │  │ StrategyAgent       │  │ RiskAgent               │ │
   │           │  │ (structures trades) │  │ (evaluates risk)        │ │
   │           │  │ StrategyReport      │  │ RiskReport (may veto)   │ │
   │           │  └─────────────────────┘  └─────────────────────────┘ │
   └───────────┴───────────────────────────────────────────────────────┘
                       │
                       ▼ Risk veto applied: remove vetoed strategies
   ┌───────────────────────────────────────────────────────────────────┐
   │  PHASE 6  │  ReportAgent                                           │
   │           │  Compiles full session into labeled FinalReport        │
   │           │  FACT / INFERENCE / RECOMMENDATION sections           │
   └───────────┴───────────────────────────────────────────────────────┘
```

### Failure Handling

- Any Phase 1 failure → raise (no data = no analysis)
- Any Phase 2 failure → continue with partial data, mark agent as FAILED, reduce ForecastAgent confidence
- Phase 3a failure → skip MM positioning; ForecastAgent uses lower options weight
- Phase 4 failure → raise (no forecast = no strategy)
- Phase 5 failure → continue without strategy/risk; ReportAgent notes the gap
- Phase 6 failure → return partial session with error in execution log

---

## 4. Schema Hierarchy

```
BaseAgentOutput (base for all agent outputs)
├── MarketDataReport       [FACT]
├── TechnicalReport        [FACT + INFERENCE]
│   ├── TechnicalSignalSet    (raw readings — FACT)
│   └── TechnicalInterpretation (trend assessment — INFERENCE)
├── OptionsFlowReport      [FACT + INFERENCE]
│   ├── OptionsSnapshot       (raw chain metrics — FACT)
│   └── OptionsInterpretation (flow assessment — INFERENCE)
├── MMPositioningReport    [INFERENCE]
│   └── PositioningModel      (dealer behavior — INFERENCE)
├── ForecastReport         [INFERENCE]
│   ├── PriceTargets          (point + bands — INFERENCE)
│   └── SignalContributions   (what drove the forecast — INFERENCE)
├── StrategyReport         [RECOMMENDATION]
│   └── StrategyCandidate[]   (specific trade structures — RECOMMENDATION)
├── RiskReport             [INFERENCE]
│   └── RiskFlag[]            (labeled risks with severity — INFERENCE)
└── FinalReport            [ALL — labeled per section]
    ├── ReportSection (FACT)
    ├── ReportSection (INFERENCE)
    └── ReportSection (RECOMMENDATION)

Supporting schemas:
├── ConfidenceScore        (4-dimensional: value, evidence_weight, signal_alignment, data_quality)
├── AgentSignal            (strongly_bullish → strongly_bearish + inconclusive)
├── EpistemicLabel         (FACT | INFERENCE | RECOMMENDATION)
├── AnalysisSession        (shared state; all agent outputs + disagreements + log)
└── DisagreementRecord     (agent_a vs agent_b; type, signals, resolved, resolution)
```

---

## 5. Confidence Scoring Model

### Four Dimensions

```
ConfidenceScore:
  value: float              # Raw analyst confidence from signal synthesis (0.0–1.0)
  evidence_weight: float    # How much supporting data volume exists (0.0–1.0)
  signal_alignment: float   # Internal signal consistency within agent (0.0–1.0)
  data_quality: float       # Input data freshness + completeness (0.0–1.0)

Adjusted confidence (used for disagreement detection and synthesis weighting):
  adjusted = value × (0.40 × evidence_weight + 0.30 × signal_alignment + 0.30 × data_quality)
  Clamped to [0.10, 0.90] — never 0 (some signal) or 1 (never certain)
```

### Calibration Rules (enforced per agent)

| Condition | Max `value` |
|-----------|-------------|
| All sub-signals agree strongly | 0.85 |
| 3 of 4 sub-signals agree | 0.70 |
| 2 of 4 agree (split) | 0.55 |
| Conflicting primary signals | 0.50 |
| `data_quality` < 0.50 | subtract 0.15 |
| Agent upstream failed | 0.35 |

### Confidence Propagation

When multiple agents feed ForecastAgent:
```
forecast_confidence = weighted_average(
    technical.confidence.adjusted  × weight_technical,
    options.confidence.adjusted    × weight_options,    # 0 if unavailable
    mm.confidence.adjusted         × weight_mm,          # 0 if unavailable
    macro.confidence.adjusted      × weight_macro,
)
# Then apply disagreement penalty:
forecast_confidence -= sum(d.confidence_penalty for d in session.disagreements)
forecast_confidence = clamp(forecast_confidence, 0.10, 0.90)
```

---

## 6. Disagreement Resolution Protocol

### Detection Rules

Disagreements are detected **after Phase 2** and **after Phase 5** (risk veto):

```
DIRECTIONAL disagreement:
  Two agents have opposite-signed AgentSignal AND both adjusted_confidence > 0.55
  Examples: technical=BULLISH(0.70) vs options=BEARISH(0.65)

MAGNITUDE disagreement:
  Two agents agree in direction but their magnitude differs by > 0.40
  Examples: technical=STRONGLY_BULLISH(0.85) vs options=MILDLY_BULLISH(0.40)

PRICE_TARGET disagreement:
  ForecastReport target is outside RiskReport's safe operating zone by > 5%

RISK_VETO:
  RiskAgent sets severity=CRITICAL for a strategy StrategyAgent marked as primary
  → Hard veto: strategy removed from recommendations
```

### Resolution Steps

```
1. Log DisagreementRecord to session (always)
2. Apply automatic confidence penalty to ForecastAgent inputs
3. If LLM available → run DisagreementResolver:
   a. Present both views and their supporting evidence to Claude
   b. Claude identifies which view has higher-quality evidence
   c. Returns: resolution narrative + per-agent confidence_delta
   d. Apply deltas to that agent's output.confidence.value
4. ForecastAgent always reads session.disagreements to adjust synthesis
5. ReportAgent always surfaces unresolved disagreements in the risk section
```

### Conservative Fallback (no LLM)

```
If no LLM resolver available and DIRECTIONAL disagreement detected:
  → Both agents' confidence.value reduced by 0.10
  → ForecastAgent bias moves toward NEUTRAL by 1 step
  → uncertainty_level raised by 1 level
```

---

## 7. Epistemic Layer Separation

Every piece of analysis is tagged with its epistemic status. This is enforced in schemas — not convention.

### FACT (directly observed or computed from data, no interpretation)

```python
# Examples of FACT outputs:
TechnicalSignalSet.rsi_14 = 58.3           # computed, not interpreted
OptionsSnapshot.atm_iv = 0.45             # measured, not assessed
MarketDataReport.current_price = 127.50   # observed
OptionsSnapshot.max_pain_strike = 125.00  # computed from data
```

### INFERENCE (derived conclusion from facts — requires reasoning or model)

```python
# Examples of INFERENCE outputs:
TechnicalInterpretation.trend_direction = AgentSignal.BULLISH    # requires judgment
MMPositioningReport.dealer_hedge_bias = AgentSignal.MILDLY_BEARISH
ForecastReport.consensus_signal = AgentSignal.BULLISH
RiskReport.overall_risk_level = RiskSeverity.MEDIUM
```

### RECOMMENDATION (actionable — requires knowledge of investor intent)

```python
# Examples of RECOMMENDATION outputs:
StrategyCandidate.strategy_type = StrategyType.BULL_CALL_SPREAD
StrategyCandidate.legs = [...]
RiskReport.position_size_recommendation = "half"
```

### Labeling in the Final Report

```markdown
## [FACT] Technical Readings
RSI-14: 58.3 | EMA-9: $128.20 > EMA-21: $125.40 ✓ | MACD hist: +0.42 ✓

## [INFERENCE] Technical Assessment
Trend: BULLISH (confidence: 68%). EMA stack aligned bullish. RSI not yet overbought.
Contradicting evidence: MACD histogram showing deceleration.

## [RECOMMENDATION] Strategy Proposals
NOT FINANCIAL ADVICE — educational illustration only.
Primary: Bull Call Spread ($125/$130, 14 DTE) — conviction 64%
```

---

## 8. Tool Abstraction Layer

Tools are typed Python callables registered in a `ToolRegistry`. Agents declare their `allowed_tools` as a class-level `frozenset`; the base class enforces this at call time.

```
ToolRegistry
├── fetch_ohlcv                  → allowed: [market_data]
├── fetch_context                → allowed: [market_data]
├── fetch_options_chain          → allowed: [market_data, options_flow]
├── fetch_risk_free_rate         → allowed: [market_data]
├── compute_technical_indicators → allowed: [technical]
├── find_price_levels            → allowed: [technical, forecast]
├── classify_market_regime       → allowed: [technical, forecast]
├── compute_max_pain             → allowed: [options_flow]
├── compute_gex                  → allowed: [options_flow, mm_positioning]
├── compute_walls                → allowed: [options_flow, mm_positioning]
├── compute_oi_skew              → allowed: [options_flow]
├── get_atm_iv                   → allowed: [options_flow]
├── compute_iv_surface           → allowed: [options_flow]
├── run_forecast_engine          → allowed: [forecast]
└── suggest_strategies           → allowed: [strategy]
```

Each tool returns a `ToolResult`:
```python
ToolResult(
    tool_name: str,
    success: bool,
    data: dict,           # serializable output
    error: Optional[str],
    latency_ms: int,
    epistemic_output: EpistemicLabel,  # what kind of output this tool produces
)
```

---

## 9. Session State (Shared Memory)

`AnalysisSession` is the single source of truth for an analysis run. It is:
- **Created** by the orchestrator before Phase 1
- **Passed** to every agent's `run(session)` method (read + write)
- **Returned** to the caller as the complete run record

```python
AnalysisSession:
  # Identity
  session_id: str
  symbol: str
  horizon_days: int
  started_at: datetime

  # Phase outputs (populated as pipeline runs)
  market_data_report: Optional[MarketDataReport]
  technical_report: Optional[TechnicalReport]
  options_flow_report: Optional[OptionsFlowReport]
  mm_positioning_report: Optional[MMPositioningReport]
  forecast_report: Optional[ForecastReport]
  strategy_report: Optional[StrategyReport]
  risk_report: Optional[RiskReport]
  final_report: Optional[FinalReport]

  # Cross-agent coordination
  disagreements: list[DisagreementRecord]
  execution_log: list[AgentExecutionEntry]

  # Statistics
  total_tool_calls: int
  total_llm_calls: int
  total_latency_ms: int

  # Configuration
  include_options: bool
  llm_enabled: bool
  models_config: dict[str, str]
```

---

## 10. Per-Agent Specifications

### 10.1 MarketDataAgent

```
Role:    Fetch, validate, and package raw market data into a clean FACT report.
         Does NOT interpret data in any way.

Inputs:  symbol (str), horizon_days (int), include_options (bool)
Outputs: MarketDataReport

Tools:   fetch_ohlcv, fetch_context, fetch_options_chain, fetch_risk_free_rate

Decision boundary:
  ✓ Fetch OHLCV bars for symbol and context (QQQ, SOXX, ^VIX)
  ✓ Fetch options chain (if include_options=True)
  ✓ Validate data completeness, freshness, OHLCV sanity
  ✓ Report data gaps and quality flags
  ✗ Cannot compute any indicator or assess any signal

Data quality scoring:
  completeness: (rows_received / expected_rows)
  staleness:    1.0 if as_of within 1 trading day, else penalised
  ohlcv_sanity: all high >= low, no negative volumes, etc.
  data_quality = mean(completeness, staleness, ohlcv_sanity)

Confidence:
  value = data_quality (this agent has no analytical uncertainty)
  evidence_weight = completeness
  signal_alignment = 1.0 (no signal to align)
  data_quality = data_quality
```

### 10.2 TechnicalAnalysisAgent

```
Role:    Compute all technical indicators from OHLCV data, identify key levels,
         and produce a structured technical interpretation.

Inputs:  MarketDataReport (specifically: daily_bars, context)
Outputs: TechnicalReport
         ├── TechnicalSignalSet  [FACT]  — raw indicator readings
         └── TechnicalInterpretation [INFERENCE] — trend + momentum assessment

Tools:   compute_technical_indicators, find_price_levels, classify_market_regime

Decision boundary:
  ✓ EMA cross, RSI zone, MACD direction, BB position, ATR, VWAP, Stochastic
  ✓ Support/resistance level detection
  ✓ Market regime (QQQ/SOXX/VIX classification)
  ✗ Cannot reference options data
  ✗ Cannot recommend trades

Confidence calibration:
  EMA stack (9>21>50>200): +0.15 signal_alignment
  RSI 40-60 (neutral zone): signal_alignment unchanged
  RSI <30 or >70 (extremes): evidence_weight increases
  MACD histogram direction: +0.10 signal_alignment if agrees with EMA
  RSI/MACD conflict: signal_alignment capped at 0.55
  Regime score ±0.5+: evidence_weight +0.10
```

### 10.3 OptionsFlowAgent

```
Role:    Analyse the options chain structure: max pain, GEX, walls, OI skew, IV.
         Produce a structured options market assessment.

Inputs:  MarketDataReport (specifically: options_chain, risk_free_rate)
Outputs: OptionsFlowReport
         ├── OptionsSnapshot [FACT]  — max pain, GEX, walls, atm_iv, oi_skew
         └── OptionsInterpretation [INFERENCE] — positioning assessment

Tools:   compute_max_pain, compute_gex, compute_walls, compute_oi_skew, get_atm_iv

Decision boundary:
  ✓ Max pain, GEX regime, call/put walls, IV level, OI balance
  ✗ Cannot reference technicals
  ✗ Cannot recommend trades

Confidence calibration:
  gamma_availability = "full": data_quality = 0.90
  gamma_availability = "partial": data_quality = 0.65
  gamma_availability = "unavailable": data_quality = 0.35
  GEX + max pain + walls all point same direction: signal_alignment = 0.85
  2 of 3 agree: signal_alignment = 0.60
  All disagree: signal_alignment = 0.35
```

### 10.4 MarketMakerPositioningAgent

```
Role:    Infer probable dealer (market maker) positioning and hedging behavior
         from GEX data. Assess pinning probability, squeeze risk, move amplification.

Inputs:  OptionsFlowReport, MarketDataReport (current price + OHLCV)
Outputs: MMPositioningReport [INFERENCE]

Tools:   compute_gex, compute_walls (re-called with session-cached data)

Decision boundary:
  ✓ Gamma flip level interpretation
  ✓ Dealer hedging direction (long/short gamma → buy/sell spot to delta-hedge)
  ✓ Pinning probability at expiration
  ✓ Squeeze risk score
  ✓ Expected move amplification/dampening
  ✗ Cannot recommend trades
  ✗ Cannot comment on fundamentals

Key models:
  Positive GEX → dealers long gamma → they sell into rallies, buy dips → pinning
  Negative GEX → dealers short gamma → they buy into rallies, sell dips → amplification
  Near gamma flip → regime change risk → uncertainty spike
  Large call wall OI → dealers short calls → significant hedging pressure at that strike
```

### 10.5 ForecastAgent

```
Role:    Synthesise inputs from Technical, Options, and MM Positioning into a
         single directional forecast with price targets and confidence bands.
         Must read disagreement records from session and adjust accordingly.

Inputs:  TechnicalReport, OptionsFlowReport, MMPositioningReport, session.disagreements
Outputs: ForecastReport [INFERENCE]

Tools:   run_forecast_engine, find_price_levels

LLM:     Yes (Opus). Runs tool-use loop then calls submit_forecast.

Decision boundary:
  ✓ Directional bias (strongly_bullish → strongly_bearish)
  ✓ Price target (point estimate + 1σ/2σ bands)
  ✓ Time horizon bias (5-day vs 10-day)
  ✓ Bull/bear case narratives with specific evidence
  ✓ Invalidation levels (where the thesis breaks)
  ✗ Cannot recommend trade structures
  ✗ Cannot evaluate risk limits

Signal weights (adjustable):
  technical: 0.40 (reduced to 0.30 if regime_availability < 0.5)
  options:   0.40 (0 if options_flow_report missing)
  mm:        0.10 (0 if mm_positioning_report missing)
  macro:     0.10 (always via technical's regime classification)

Confidence reduction for disagreements:
  DIRECTIONAL disagreement: −0.10 per disagreement
  MAGNITUDE disagreement:   −0.05 per disagreement
  Minimum forecast confidence: 0.25
```

### 10.6 StrategyAgent

```
Role:    Translate the forecast into concrete, structured trade proposals.
         Each proposal includes entry, exit, legs, max P&L, and conviction.

Inputs:  ForecastReport, OptionsFlowReport (for IV environment)
Outputs: StrategyReport [RECOMMENDATION]

Tools:   suggest_strategies (wraps existing strategy engine)

LLM:     Optional (enhances rationale and leg selection)

Decision boundary:
  ✓ Strategy type selection (long stock, spreads, condor, etc.)
  ✓ Leg construction (strikes, expiration, bid/ask)
  ✓ Max profit/loss, breakeven, conviction
  ✓ Explicit avoid flags with reasons
  ✗ Cannot evaluate whether the forecast is good
  ✗ Cannot set position size (that's RiskAgent)
  ✗ Cannot evaluate tail risk scenarios

NOT FINANCIAL ADVICE disclaimer is embedded in every StrategyReport.
```

### 10.7 RiskAgent

```
Role:    Evaluate forecast + strategy proposals against risk parameters.
         Can veto strategies it deems too risky (CRITICAL severity = hard veto).

Inputs:  ForecastReport, StrategyReport, OptionsFlowReport (for IV/liquidity)
Outputs: RiskReport [INFERENCE]

Tools:   (reads directly from session — no external data needed)

LLM:     Optional (enhances scenario analysis)

Decision boundary:
  ✓ Flag earnings announcements, FOMC, macro events within horizon
  ✓ Flag high IV (inflated premium risk)
  ✓ Flag low options liquidity (wide spreads, thin OI)
  ✓ Flag gamma squeeze risk
  ✓ Recommend position sizing (full/half/quarter/avoid)
  ✓ Veto specific strategies (CRITICAL flag)
  ✗ Cannot recommend alternative strategies
  ✗ Cannot change the forecast direction

Risk flag types:
  EARNINGS_RISK          — earnings event within horizon
  HIGH_IV_ENVIRONMENT    — ATM IV > 50%
  LOW_OPTIONS_LIQUIDITY  — wide bid/ask spreads, thin OI
  GAMMA_SQUEEZE_RISK     — squeeze_risk > 0.70
  MACRO_EVENT_RISK       — FOMC/CPI/geopolitical within horizon
  REGIME_UNCERTAINTY     — VIX > 30 or regime transitioning
  DIRECTIONAL_CONFLICT   — unresolved disagreement between analysts
  OVERCONFIDENCE         — forecast confidence > 0.80 without strong evidence
```

### 10.8 ReportAgent

```
Role:    Compile all session outputs into a structured, labeled final report.
         Does not produce any new analysis — only compiles, formats, and labels.

Inputs:  Complete AnalysisSession
Outputs: FinalReport [ALL layers, labeled per section]

LLM:     Yes (Haiku — fast, formatting-focused)

Decision boundary:
  ✓ Structure content from session into report sections
  ✓ Apply epistemic labels to every section
  ✓ Surface disagreements and unresolved conflicts in risk section
  ✓ Add [NOT FINANCIAL ADVICE] to every RECOMMENDATION section
  ✗ Cannot produce analysis not present in other agent outputs
  ✗ Cannot resolve disagreements
  ✗ Cannot change any agent's output

Report structure:
  1. [FACT]           Market Snapshot (price, OHLCV summary, options overview)
  2. [FACT]           Technical Readings (indicator table)
  3. [FACT]           Options Structure (max pain, GEX, walls, IV)
  4. [INFERENCE]      Technical Assessment (trend, momentum, regime)
  5. [INFERENCE]      Options Flow Assessment (positioning interpretation)
  6. [INFERENCE]      Market Maker Positioning (dealer behavior)
  7. [INFERENCE]      Forecast Synthesis (directional view + price targets)
  8. [INFERENCE]      Risk Assessment (flags, severity, scenarios)
  9. [RECOMMENDATION] Strategy Proposals (labeled NOT FINANCIAL ADVICE)
  10. [META]          Disagreements & Epistemic Caveats
```

---

## 11. Implementation Notes

### Package Location

```
src/nvda_agent/multi_agent/
  schemas/
    base.py         — EpistemicLabel, ConfidenceScore, AgentSignal, BaseAgentOutput
    session.py      — AnalysisSession, DisagreementRecord, AgentExecutionEntry
    market_data.py  — MarketDataReport, DataQualityReport
    technical.py    — TechnicalReport, TechnicalSignalSet, TechnicalInterpretation
    options.py      — OptionsFlowReport, OptionsSnapshot, OptionsInterpretation
    positioning.py  — MMPositioningReport, PositioningModel
    forecast.py     — ForecastReport, PriceTargets, SignalContributions
    strategy.py     — StrategyReport, StrategyCandidate, StrategyMetrics
    risk.py         — RiskReport, RiskFlag, RiskFlagType, RiskSeverity
    report.py       — FinalReport, ReportSection
  tools/
    base.py         — Tool (Protocol), ToolResult, ToolRegistry
    market.py       — FetchOHLCVTool, FetchContextTool, FetchChainTool, FetchRateTool
    analytics.py    — technical and options analytics tools
  agents/
    base.py         — BaseAgent (ABC), with tool access control
    market_data.py  — MarketDataAgent
    technical.py    — TechnicalAnalysisAgent
    options.py      — OptionsFlowAgent
    positioning.py  — MarketMakerPositioningAgent
    forecast.py     — ForecastAgent
    strategy.py     — StrategyAgent
    risk.py         — RiskAgent
    report.py       — ReportAgent
  disagreement/
    detector.py     — DisagreementDetector
    resolver.py     — DisagreementResolver
  orchestrator.py   — MultiAgentOrchestrator
  __init__.py       — public exports
```

### Relationship to Phase 1 Agent System

The Phase 1 system (`src/nvda_agent/agent/`) is preserved as-is and continues to serve as:
- The fallback when no `ANTHROPIC_API_KEY` is set
- The backend for the existing `analyze` and `weekly-close` CLI commands

The multi-agent system (`src/nvda_agent/multi_agent/`) is a separate, more structured architecture that:
- Uses `AnalysisSession` as shared state instead of passing dicts
- Has stricter agent boundaries with FACT/INFERENCE/RECOMMENDATION separation
- Has typed schemas for every inter-agent message
- Has a dedicated RiskAgent with veto authority
- Has a dedicated MarketMakerPositioningAgent
- Uses the existing computation modules as tools (not re-implementing them)

### Running

```python
from nvda_agent.multi_agent import MultiAgentOrchestrator, build_tool_registry
from nvda_agent.agent.llm_provider import AnthropicLLMProvider

registry = build_tool_registry()          # wires up all tools with providers
llm = AnthropicLLMProvider(api_key)

orch = MultiAgentOrchestrator(
    tool_registry=registry,
    llm_provider=llm,
)
session = orch.analyse("NVDA", horizon_days=10)
print(session.final_report.full_markdown)
```
