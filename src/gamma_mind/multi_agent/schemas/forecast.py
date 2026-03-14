"""ForecastReport — INFERENCE from ForecastAgent."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from gamma_mind.multi_agent.schemas.base import (
    AgentSignal,
    BaseAgentOutput,
    EpistemicLabel,
)


class PriceTargets(BaseModel):
    """Point estimate and confidence bands for Friday close — INFERENCE."""

    point_estimate: float
    """Analyst's best-guess Friday close price."""

    range_1sigma_low: float
    range_1sigma_high: float
    """~68% confidence interval."""

    range_2sigma_low: float
    range_2sigma_high: float
    """~95% confidence interval."""

    bull_invalidation: float
    """Price level where the bullish thesis is broken (close below = invalidated)."""

    bear_invalidation: float
    """Price level where the bearish thesis is broken (close above = invalidated)."""

    iv_based: bool = True
    """True if bands used ATM IV formula; False if ATR-based fallback."""

    @property
    def range_width_1s(self) -> float:
        return self.range_1sigma_high - self.range_1sigma_low

    @property
    def range_midpoint(self) -> float:
        return (self.range_1sigma_low + self.range_1sigma_high) / 2


class SignalContributions(BaseModel):
    """How much each input agent contributed to the forecast — for transparency."""

    technical_weight: float = 0.40
    options_weight: float = 0.40
    mm_weight: float = 0.10
    macro_weight: float = 0.10

    technical_signal: Optional[AgentSignal] = None
    options_signal: Optional[AgentSignal] = None
    mm_signal: Optional[AgentSignal] = None
    macro_signal: Optional[AgentSignal] = None

    technical_confidence: Optional[float] = None
    options_confidence: Optional[float] = None
    mm_confidence: Optional[float] = None

    disagreement_penalty: float = 0.0
    """Total confidence reduction applied due to cross-agent disagreements."""

    composite_score: float = 0.0
    """Weighted average of magnitudes: -1 to +1."""


class ForecastReport(BaseAgentOutput):
    """Directional synthesis across Technical + Options + MM Positioning.

    Pure INFERENCE — does not recommend trade structures.
    """

    epistemic_layer: EpistemicLabel = EpistemicLabel.INFERENCE

    # Primary view
    bias_5d: AgentSignal
    bias_10d: AgentSignal
    confidence_5d: float = Field(ge=0.0, le=1.0)
    confidence_10d: float = Field(ge=0.0, le=1.0)

    # Price targets
    price_targets: PriceTargets

    # Signal breakdown
    contributions: SignalContributions

    # Narrative
    bull_case: str = ""
    bear_case: str = ""
    key_risks: list[str] = Field(default_factory=list)

    # Epistemic caveats
    key_uncertainties: list[str] = Field(default_factory=list)
    invalidation_triggers: list[str] = Field(default_factory=list)
    """Human-readable conditions that would invalidate this forecast."""

    # Disagreements that affected this forecast
    disagreements_considered: int = 0
    confidence_reduced_by: float = 0.0

    @property
    def current_price(self) -> float:
        return self.price_targets.point_estimate

    @property
    def target_friday_close(self) -> float:
        return self.price_targets.point_estimate
