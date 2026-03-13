"""OptionsFlowReport — FACT + INFERENCE from OptionsFlowAgent."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from nvda_agent.multi_agent.schemas.base import (
    AgentSignal,
    BaseAgentOutput,
    EpistemicLabel,
)


class OptionsSnapshot(BaseModel):
    """Raw options metrics — FACT (computed directly from OI/volume data)."""

    spot_price: float = 0.0

    # Max pain
    max_pain: Optional[float] = None

    # GEX
    total_gex: Optional[float] = None
    gamma_flip: Optional[float] = None
    gamma_regime: Optional[str] = None
    """'positive_gamma' | 'negative_gamma' | 'near_flip' | 'unavailable'."""

    # Walls
    call_wall: Optional[float] = None
    put_wall: Optional[float] = None
    oi_weighted_close: Optional[float] = None

    # OI skew
    put_call_oi_ratio: Optional[float] = None
    oi_skew_interpretation: Optional[str] = None
    """'call_heavy' | 'put_heavy' | 'balanced'."""

    # IV
    atm_iv: Optional[float] = None
    weekly_expected_move: Optional[float] = None
    iv_environment: Optional[str] = None
    """'low' | 'normal' | 'high'."""


class OptionsInterpretation(BaseModel):
    """Assessment of options market structure — INFERENCE."""

    bias: AgentSignal
    composite_score: float = 0.0
    signal_agreement: float = 0.5

    key_findings: list[str] = Field(default_factory=list)
    contradicting_signals: list[str] = Field(default_factory=list)

    iv_environment: str = "normal"
    max_pain_distance_pct: Optional[float] = None
    expected_weekly_move: Optional[float] = None


class OptionsFlowReport(BaseAgentOutput):
    """Options chain analysis — FACT snapshot + INFERENCE interpretation."""

    epistemic_layer: EpistemicLabel = EpistemicLabel.INFERENCE

    snapshot: OptionsSnapshot = Field(default_factory=OptionsSnapshot)
    interpretation: OptionsInterpretation = Field(
        default_factory=lambda: OptionsInterpretation(bias=AgentSignal.INCONCLUSIVE)
    )
