"""TechnicalReport — FACT + INFERENCE output from TechnicalAnalysisAgent."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from gamma_mind.multi_agent.schemas.base import (
    AgentSignal,
    BaseAgentOutput,
    EpistemicLabel,
)


class TechnicalSignalSet(BaseModel):
    """Raw computed indicator readings — pure FACT, no interpretation."""

    close: float = 0.0

    # Moving averages (simple names, no underscores)
    ema9: Optional[float] = None
    ema21: Optional[float] = None
    ema50: Optional[float] = None
    ema200: Optional[float] = None

    # Momentum
    rsi14: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_hist: Optional[float] = None
    stoch_k: Optional[float] = None
    stoch_d: Optional[float] = None

    # Volatility
    bb_upper: Optional[float] = None
    bb_mid: Optional[float] = None
    bb_lower: Optional[float] = None
    atr14: Optional[float] = None

    # Volume
    vwap: Optional[float] = None

    # Price levels
    support_levels: list[float] = Field(default_factory=list)
    resistance_levels: list[float] = Field(default_factory=list)
    pivot: Optional[float] = None

    # Regime
    market_regime: Optional[str] = None


class TechnicalInterpretation(BaseModel):
    """Analyst interpretation of the indicator readings — INFERENCE."""

    bias: AgentSignal
    raw_score: float = 0.0
    """Absolute magnitude of composite score (0–1)."""

    signal_agreement: float = 0.5
    """Fraction of sub-signals pointing the same direction as the composite."""

    score_components: dict[str, float] = Field(default_factory=dict)
    """Per-indicator weighted scores."""

    key_findings: list[str] = Field(default_factory=list)
    contradicting_signals: list[str] = Field(default_factory=list)

    confidence_capped: bool = False
    """True when EMA trend and MACD disagree, capping confidence at 0.55."""

    regime: str = "unknown"


class TechnicalReport(BaseAgentOutput):
    """Technical analysis output — FACT readings + INFERENCE interpretation."""

    epistemic_layer: EpistemicLabel = EpistemicLabel.INFERENCE

    signals: TechnicalSignalSet = Field(default_factory=TechnicalSignalSet)
    interpretation: TechnicalInterpretation = Field(
        default_factory=lambda: TechnicalInterpretation(bias=AgentSignal.INCONCLUSIVE)
    )
