"""Pydantic schemas for GammaMind.

All cross-module data structures are defined here so that every layer
shares a single, validated type contract.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from gamma_mind.compliance import RESEARCH_DISCLAIMER, STRATEGY_DISCLAIMER, neutralize_marketing_language


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class Timeframe(str, Enum):
    DAILY = "1d"
    FIFTEEN_MIN = "15m"
    FIVE_MIN = "5m"


class Bias(str, Enum):
    BULLISH = "bullish"
    NEUTRAL = "neutral"
    BEARISH = "bearish"


class OptionType(str, Enum):
    CALL = "call"
    PUT = "put"


class StrategyType(str, Enum):
    LONG_STOCK = "long_stock"
    SHORT_STOCK = "short_stock"
    BULL_CALL_SPREAD = "bull_call_spread"
    BEAR_PUT_SPREAD = "bear_put_spread"
    BULL_PUT_SPREAD = "bull_put_spread"
    BEAR_CALL_SPREAD = "bear_call_spread"
    CALENDAR_SPREAD = "calendar_spread"
    IRON_CONDOR = "iron_condor"
    STRADDLE = "straddle"
    LONG_CALL = "long_call"
    LONG_PUT = "long_put"


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------


class OHLCVBar(BaseModel):
    """Single OHLCV candlestick bar."""

    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

    @model_validator(mode="after")
    def _check_prices(self) -> OHLCVBar:
        if self.low > self.high:
            raise ValueError("low must be <= high")
        return self


class OptionContract(BaseModel):
    """Single option contract row from an options chain snapshot."""

    strike: float
    expiration: date
    option_type: OptionType
    bid: float
    ask: float
    last: float
    volume: int = 0
    open_interest: int = 0

    # Implied volatility (annualised decimal, e.g. 0.45 = 45%)
    iv: float = 0.0

    # Black-Scholes Greeks (None until enriched by options_analytics.greeks)
    delta: Optional[float] = None
    gamma: Optional[float] = None
    theta: Optional[float] = None  # per calendar day
    vega: Optional[float] = None   # per 1% change in IV
    rho: Optional[float] = None    # per 1% change in rate

    underlying_price: float = 0.0

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def is_call(self) -> bool:
        return self.option_type == OptionType.CALL

    @property
    def is_put(self) -> bool:
        return self.option_type == OptionType.PUT


class OptionsChain(BaseModel):
    """Full options chain snapshot for a single symbol."""

    symbol: str
    as_of: datetime
    underlying_price: float
    contracts: list[OptionContract] = Field(default_factory=list)
    expirations: list[date] = Field(default_factory=list)

    def calls(self, expiration: Optional[date] = None) -> list[OptionContract]:
        return [
            c for c in self.contracts
            if c.is_call and (expiration is None or c.expiration == expiration)
        ]

    def puts(self, expiration: Optional[date] = None) -> list[OptionContract]:
        return [
            c for c in self.contracts
            if c.is_put and (expiration is None or c.expiration == expiration)
        ]

    def nearest_expiration(self) -> Optional[date]:
        return min(self.expirations) if self.expirations else None


# ---------------------------------------------------------------------------
# Technical analysis
# ---------------------------------------------------------------------------


class TechnicalSignals(BaseModel):
    """Technical indicator readings as of a specific bar."""

    as_of: datetime
    close: float

    # Trend / moving averages
    ema_9: Optional[float] = None
    ema_21: Optional[float] = None
    ema_50: Optional[float] = None
    ema_200: Optional[float] = None

    # Momentum
    rsi_14: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_hist: Optional[float] = None

    # Volatility / mean-reversion
    bb_upper: Optional[float] = None
    bb_mid: Optional[float] = None
    bb_lower: Optional[float] = None
    atr_14: Optional[float] = None

    # Volume
    vwap: Optional[float] = None
    volume_ma_20: Optional[float] = None

    # Stochastic
    stoch_k: Optional[float] = None
    stoch_d: Optional[float] = None


class PriceLevel(BaseModel):
    """A significant price level identified by technical or options analysis."""

    price: float
    level_type: str  # support | resistance | call_wall | put_wall | gamma_wall | max_pain
    strength: float = Field(ge=0.0, le=1.0)
    description: str


class MarketRegime(BaseModel):
    """Macro regime context derived from QQQ, SOXX, VIX."""

    as_of: datetime

    qqq_trend: str   # uptrend | downtrend | sideways
    soxx_trend: str  # uptrend | downtrend | sideways
    vix_level: float
    # low (<15) | normal (15-25) | elevated (25-35) | high (>35)
    vix_regime: str

    # Optional: rising | falling | stable
    rate_regime: Optional[str] = None

    # Composite score: +1 = full risk-on, -1 = full risk-off
    regime_score: float = 0.0


# ---------------------------------------------------------------------------
# Options analytics
# ---------------------------------------------------------------------------


class GammaExposure(BaseModel):
    """Dealer gamma exposure (GEX) across strikes."""

    as_of: datetime
    underlying_price: float

    # Net dealer GEX per strike in $ millions
    by_strike: dict[float, float] = Field(default_factory=dict)

    total_call_gex: float = 0.0   # positive  → dealers long gamma via calls
    total_put_gex: float = 0.0    # negative  → dealers short gamma via puts
    net_gex: float = 0.0

    # Level where cumulative GEX crosses zero (gamma flip)
    gamma_flip_level: Optional[float] = None

    # Strike with highest absolute dealer gamma concentration
    largest_positive_gamma_strike: Optional[float] = None
    largest_negative_gamma_strike: Optional[float] = None

    # Regime flags
    is_positive_gamma: bool = True   # True  → pinning / mean-reversion
    gamma_squeeze_risk: float = 0.0  # 0-1 scale

    # Gamma data availability
    # "full"        – all contracts had gamma (BS-enriched or provider-supplied)
    # "partial"     – some contracts had gamma; GEX computed on subset
    # "unavailable" – no contracts had gamma; GEX is unreliable / skipped
    gamma_availability: str = "full"
    gamma_contracts_used: int = 0    # number of contracts that contributed to GEX
    gamma_contracts_total: int = 0   # total contracts in the chain/expiry slice


class WallsAnalysis(BaseModel):
    """Options call/put wall structure (Pydantic form stored in AgentReport).

    Mirrors the WallsResult dataclass in options_analytics.walls but
    satisfies the Pydantic contract required by AgentReport.
    """

    expiration: date
    underlying_price: float

    call_wall_strike: float         # strike with highest call OI
    call_wall_oi: int
    put_wall_strike: float          # strike with highest put OI
    put_wall_oi: int

    top_call_strikes: list[tuple[float, int]] = Field(default_factory=list)
    top_put_strikes:  list[tuple[float, int]] = Field(default_factory=list)

    total_call_oi: int = 0
    total_put_oi: int = 0
    call_put_oi_ratio: float = 1.0

    interpretation: str = ""


class MaxPainResult(BaseModel):
    """Max-pain analysis for a specific expiration."""

    as_of: datetime
    expiration: date
    max_pain_strike: float
    # strike → total ITM dollar value of all options at that settlement price
    pain_by_strike: dict[float, float] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------


class ForecastResult(BaseModel):
    """Primary output of the forecast engine."""

    as_of: datetime
    symbol: str
    current_price: float

    # Directional bias
    bias_5d: Bias
    bias_10d: Bias
    confidence_5d: float = Field(ge=0.0, le=1.0)
    confidence_10d: float = Field(ge=0.0, le=1.0)

    # Friday close point estimate and confidence bands
    target_friday_close: float
    friday_range_low: float    # ~1σ lower bound
    friday_range_high: float   # ~1σ upper bound
    friday_range_low_2s: float # ~2σ lower bound
    friday_range_high_2s: float

    # Significant price levels (max pain, gamma wall, sup/res, etc.)
    key_levels: list[PriceLevel] = Field(default_factory=list)

    # Sub-scores (each −1 to +1)
    technical_score: float = 0.0
    options_score: float = 0.0
    regime_score: float = 0.0
    composite_score: float = 0.0

    # Blend weights used
    technical_weight: float = 0.40
    options_weight: float = 0.40
    regime_weight: float = 0.20

    # Narrative
    bull_case: str = ""
    bear_case: str = ""
    key_risks: list[str] = Field(default_factory=list)

    # Invalidation levels
    bull_invalidation: float  # price below which bullish thesis fails
    bear_invalidation: float  # price above which bearish thesis fails


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------


class StrategyLeg(BaseModel):
    """Single leg of an options or stock strategy."""

    instrument: str        # e.g. "NVDA 130 CALL 2024-01-19"
    action: str            # buy | sell
    quantity: int = 1
    strike: Optional[float] = None
    expiration: Optional[date] = None
    option_type: Optional[OptionType] = None
    entry_price: Optional[float] = None


class StrategyProposal(BaseModel):
    """A single strategy suggestion from the strategy engine."""

    strategy_type: StrategyType
    rationale: str
    legs: list[StrategyLeg] = Field(default_factory=list)

    max_profit: Optional[float] = None   # None = theoretically unlimited
    max_loss: Optional[float] = None     # None = theoretically unlimited
    breakeven_prices: list[float] = Field(default_factory=list)

    # Conviction score 0-1
    conviction: float = Field(ge=0.0, le=1.0, default=0.5)

    # If True this strategy is explicitly NOT recommended right now
    avoid: bool = False
    avoid_reason: Optional[str] = None
    disclaimer: str = STRATEGY_DISCLAIMER

    @field_validator("rationale")
    @classmethod
    def _sanitize_rationale(cls, value: str) -> str:
        return neutralize_marketing_language(value)

    @field_validator("avoid_reason")
    @classmethod
    def _sanitize_avoid_reason(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return neutralize_marketing_language(value)


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------


class BacktestWeek(BaseModel):
    """Single week result in the backtest."""

    week_start: date
    week_end: date  # Friday
    friday_close_actual: float
    friday_close_predicted: float
    friday_close_error: float        # |actual - predicted|
    friday_close_pct_error: float    # error / actual

    bias_predicted: Bias
    bias_actual: Bias
    bias_correct: bool

    return_5d_actual: float          # pct return Mon open → Fri close
    strategy_pnl: Optional[float] = None  # None if not simulated


class BacktestResult(BaseModel):
    """Aggregate backtest performance over the full evaluation period."""

    symbol: str
    start_date: date
    end_date: date
    weeks_tested: int

    # Friday close accuracy
    mean_close_error: float          # mean absolute $ error
    median_close_error: float
    mean_close_pct_error: float      # mean absolute % error

    # Directional accuracy
    directional_hit_rate_5d: float   # 0-1
    directional_hit_rate_10d: Optional[float] = None

    # Strategy PnL (None when options backtest not available)
    total_strategy_pnl: Optional[float] = None
    sharpe_ratio: Optional[float] = None
    max_drawdown: Optional[float] = None

    weeks: list[BacktestWeek] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Top-level report
# ---------------------------------------------------------------------------


class AgentReport(BaseModel):
    """Complete research report generated by one agent run."""

    generated_at: datetime
    symbol: str
    data_as_of: datetime

    forecast: ForecastResult
    strategies: list[StrategyProposal] = Field(default_factory=list)
    backtest_summary: Optional[BacktestResult] = None

    # Snapshot data included in the report
    technical_signals: TechnicalSignals
    market_regime: MarketRegime
    gamma_exposure: Optional[GammaExposure] = None
    max_pain: Optional[MaxPainResult] = None
    walls: Optional[WallsAnalysis] = None          # call/put wall structure
    oi_weighted_close: Optional[float] = None      # OI centre-of-mass expected close

    # Calendar events (earnings, FOMC, CPI, etc.) within the next 2 weeks
    upcoming_events: list[dict[str, Any]] = Field(default_factory=list)

    # Attribution
    data_sources: list[str] = Field(default_factory=list)
    disclaimer: str = RESEARCH_DISCLAIMER
