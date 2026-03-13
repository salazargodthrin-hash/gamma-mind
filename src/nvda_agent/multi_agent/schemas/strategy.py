"""StrategyReport — RECOMMENDATION from StrategyAgent."""

from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel, Field

from nvda_agent.multi_agent.schemas.base import (
    AgentSignal,
    BaseAgentOutput,
    EpistemicLabel,
)
from nvda_agent.schemas import OptionType, StrategyType


class StrategyLegDetail(BaseModel):
    """Single leg of a structured trade — RECOMMENDATION."""

    instrument: str
    action: str  # "buy" | "sell"
    quantity: int = 1
    strike: Optional[float] = None
    expiration: Optional[date] = None
    option_type: Optional[OptionType] = None
    entry_price: Optional[float] = None

    @property
    def label(self) -> str:
        prefix = "+" if self.action == "buy" else "-"
        return f"{prefix}{self.quantity} {self.instrument}"


class StrategyMetrics(BaseModel):
    """Risk/reward metrics for a strategy — RECOMMENDATION."""

    max_profit: Optional[float] = None
    """None = theoretically unlimited."""

    max_loss: Optional[float] = None
    """None = theoretically unlimited."""

    breakeven_prices: list[float] = Field(default_factory=list)
    net_debit_credit: Optional[float] = None
    """Positive = credit received; negative = debit paid."""

    reward_risk_ratio: Optional[float] = None
    """max_profit / max_loss when both are finite."""

    days_to_expiration: Optional[int] = None


class StrategyCandidate(BaseModel):
    """A single concrete trade proposal — pure RECOMMENDATION."""

    strategy_type: StrategyType
    rationale: str
    legs: list[StrategyLegDetail] = Field(default_factory=list)
    metrics: StrategyMetrics = Field(default_factory=StrategyMetrics)

    # Recommendation quality
    conviction: float = Field(ge=0.0, le=1.0, default=0.5)
    iv_environment_match: str = ""
    """Why this strategy fits the current IV environment."""

    # Veto flags
    is_primary_recommendation: bool = False
    avoid: bool = False
    avoid_reason: Optional[str] = None

    # Epistemic label per candidate
    epistemic_layer: EpistemicLabel = EpistemicLabel.RECOMMENDATION

    @property
    def label(self) -> str:
        return self.strategy_type.value.replace("_", " ").upper()


class StrategyReport(BaseAgentOutput):
    """Strategy proposals — pure RECOMMENDATION layer.

    All candidates are labeled NOT FINANCIAL ADVICE.
    """

    epistemic_layer: EpistemicLabel = EpistemicLabel.RECOMMENDATION

    candidates: list[StrategyCandidate] = Field(default_factory=list)
    primary_recommendation: Optional[StrategyCandidate] = None

    iv_environment: str = "normal"
    """'low' | 'normal' | 'high' — affects which strategy types are appropriate."""

    strategies_avoided: list[str] = Field(default_factory=list)
    """Strategy types explicitly marked avoid with their reasons."""

    disclaimer: str = (
        "NOT FINANCIAL ADVICE. These strategy illustrations are for educational "
        "and research purposes only. Trading options involves substantial risk of loss."
    )

    @property
    def recommended_candidates(self) -> list[StrategyCandidate]:
        return [c for c in self.candidates if not c.avoid]

    @property
    def avoided_candidates(self) -> list[StrategyCandidate]:
        return [c for c in self.candidates if c.avoid]
