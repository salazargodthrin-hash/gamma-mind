"""MMPositioningReport — INFERENCE from MarketMakerPositioningAgent."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from nvda_agent.multi_agent.schemas.base import (
    AgentSignal,
    BaseAgentOutput,
    EpistemicLabel,
)


class PositioningModel(BaseModel):
    """Inferred dealer positioning model — all INFERENCE."""

    gamma_regime: str
    """'positive_gamma' | 'negative_gamma' | 'near_flip' | 'unavailable'."""

    dealer_spot_hedge_bias: AgentSignal
    """Direction dealers must buy/sell spot to delta-hedge their options book.

    Positive GEX → dealers sell into rallies, buy dips (stabilizing).
    Negative GEX → dealers buy into rallies, sell dips (destabilizing).
    This is the DEALER's hedging direction, not a trade recommendation.
    """

    squeeze_risk: float = Field(ge=0.0, le=1.0)
    """Probability of a gamma squeeze event (0–1)."""

    pinning_probability: float = Field(ge=0.0, le=1.0)
    """Probability that price pins near max pain / key strike by expiration (0–1)."""

    expected_move_amplification: float = 1.0
    """Multiplier on expected move.

    > 1.0: moves amplified (negative GEX regime)
    < 1.0: moves dampened (positive GEX regime)
    = 1.0: neutral / unavailable
    """

    regime_transition_risk: float = Field(ge=0.0, le=1.0, default=0.0)
    """Risk that price crosses the gamma flip level this week."""

    key_strikes: list[float] = Field(default_factory=list)
    """Notable strikes: gamma flip, largest call wall, largest put wall."""

    # Evidence
    reasoning: list[str] = Field(default_factory=list)
    """Bullet-point reasoning chain used to derive positioning."""


class MMPositioningReport(BaseAgentOutput):
    """Market maker positioning inference — pure INFERENCE layer."""

    epistemic_layer: EpistemicLabel = EpistemicLabel.INFERENCE

    positioning: PositioningModel

    # Quick-access aliases
    @property
    def squeeze_risk(self) -> float:
        return self.positioning.squeeze_risk

    @property
    def is_positive_gex_regime(self) -> bool:
        return self.positioning.gamma_regime == "positive_gamma"

    @property
    def is_negative_gex_regime(self) -> bool:
        return self.positioning.gamma_regime == "negative_gamma"
