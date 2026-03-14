"""RiskReport — INFERENCE from RiskAgent (with veto authority)."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from gamma_mind.multi_agent.schemas.base import (
    AgentSignal,
    BaseAgentOutput,
    EpistemicLabel,
)


class RiskFlagType(str, Enum):
    """Category of risk identified by the RiskAgent."""

    EARNINGS_RISK = "earnings_risk"
    HIGH_IV_ENVIRONMENT = "high_iv_environment"
    LOW_OPTIONS_LIQUIDITY = "low_options_liquidity"
    GAMMA_SQUEEZE_RISK = "gamma_squeeze_risk"
    MACRO_EVENT_RISK = "macro_event_risk"
    REGIME_UNCERTAINTY = "regime_uncertainty"
    DIRECTIONAL_CONFLICT = "directional_conflict"
    OVERCONFIDENCE = "overconfidence"
    DATA_QUALITY_LOW = "data_quality_low"
    VETO_STRATEGY = "veto_strategy"
    """Hard veto on a specific strategy candidate."""


class RiskSeverity(str, Enum):
    """Risk severity — CRITICAL enables strategy veto."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    """Only CRITICAL triggers a hard strategy veto."""

    def weight(self) -> float:
        return {"LOW": 0.1, "MEDIUM": 0.3, "HIGH": 0.6, "CRITICAL": 1.0}[self.value]


class RiskFlag(BaseModel):
    """A single identified risk — INFERENCE."""

    flag_type: RiskFlagType
    severity: RiskSeverity
    description: str
    mitigation: str
    """Suggested mitigation action (informational only)."""

    vetoes_strategy: Optional[str] = None
    """If flag_type = VETO_STRATEGY, this names the strategy_type being vetoed."""

    epistemic_layer: EpistemicLabel = EpistemicLabel.INFERENCE


class ScenarioAnalysis(BaseModel):
    """Simple scenario analysis — INFERENCE."""

    scenario: str  # "base" | "bull" | "bear" | "tail_risk"
    probability: float = Field(ge=0.0, le=1.0)
    price_target: float
    description: str
    strategy_pnl_estimate: Optional[float] = None


class RiskReport(BaseAgentOutput):
    """Risk assessment with veto authority over strategy proposals.

    Layer: INFERENCE — evaluates and flags risks, recommends sizing.
    A CRITICAL RiskFlag on a strategy triggers a hard veto.
    """

    epistemic_layer: EpistemicLabel = EpistemicLabel.INFERENCE

    risk_flags: list[RiskFlag] = Field(default_factory=list)

    overall_risk_level: RiskSeverity = RiskSeverity.MEDIUM
    """Composite risk level, driven by highest-severity flag."""

    position_size_recommendation: str = "full"
    """'full' | 'half' | 'quarter' | 'avoid' — sizing recommendation."""

    strategies_vetoed: list[str] = Field(default_factory=list)
    """Strategy types removed from recommendations by CRITICAL flags."""

    strategies_approved: list[str] = Field(default_factory=list)
    """Strategy types cleared by this risk assessment."""

    scenarios: list[ScenarioAnalysis] = Field(default_factory=list)

    risk_narrative: str = ""
    """Paragraph summarising the overall risk environment."""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def has_critical_flags(self) -> bool:
        return any(f.severity == RiskSeverity.CRITICAL for f in self.risk_flags)

    @property
    def critical_flags(self) -> list[RiskFlag]:
        return [f for f in self.risk_flags if f.severity == RiskSeverity.CRITICAL]

    @property
    def high_flags(self) -> list[RiskFlag]:
        return [f for f in self.risk_flags if f.severity in {RiskSeverity.HIGH, RiskSeverity.CRITICAL}]

    def veto(self, strategy_type: str, reason: str) -> None:
        """Add a veto for a specific strategy type."""
        self.strategies_vetoed.append(strategy_type)
        self.risk_flags.append(
            RiskFlag(
                flag_type=RiskFlagType.VETO_STRATEGY,
                severity=RiskSeverity.CRITICAL,
                description=f"Strategy '{strategy_type}' vetoed: {reason}",
                mitigation="Select a lower-risk strategy structure.",
                vetoes_strategy=strategy_type,
            )
        )
