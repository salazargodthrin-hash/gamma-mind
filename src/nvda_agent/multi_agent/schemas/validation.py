"""Cross-agent validation schemas.

Produced by ConsensusEngine after Phase 1 agents complete.
Stored on AnalysisSession and consumed by ForecastAgent and DisagreementResolver.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class SignalWeight(BaseModel):
    """Confidence-weighted signal contribution from one agent."""

    agent_name: str
    signal: str
    """AgentSignal.value, e.g. 'bullish'."""
    confidence: float = Field(ge=0.0, le=1.0, description="Agent's adjusted confidence")
    weight: float = Field(ge=0.0, le=1.0, description="Prior allocation weight (0–1)")
    weighted_magnitude: float = Field(
        description="Signed contribution to composite: signal_magnitude * weight * confidence"
    )


class AgreementPoint(BaseModel):
    """A point of agreement identified across two or more agents."""

    agents: list[str]
    description: str
    signal: str
    """Agreed AgentSignal.value."""
    strength: float = Field(ge=0.0, le=1.0, description="Average adjusted confidence of agreeing agents")


class ConflictPoint(BaseModel):
    """A detected conflict between two agents."""

    agent_a: str
    agent_b: str
    description: str
    conflict_type: str
    """One of: 'directional', 'magnitude', 'price_target', 'risk_veto'."""
    severity: str
    """One of: 'CRITICAL', 'HIGH', 'MEDIUM', 'LOW'."""
    resolution: Optional[str] = None
    """How this conflict was resolved, if at all."""


class ValidationReport(BaseModel):
    """Structured output of cross-agent signal synthesis and disagreement resolution.

    Produced by ConsensusEngine after Phase 1 completes.
    Stored on AnalysisSession.validation_report.
    Consumed by ForecastAgent (overrides raw weighted average with validated consensus).
    """

    symbol: str

    # Per-agent signal weights
    signal_weights: list[SignalWeight] = Field(default_factory=list)

    # Agreement / conflict analysis
    agreement_points: list[AgreementPoint] = Field(default_factory=list)
    conflict_points: list[ConflictPoint] = Field(default_factory=list)

    # Consensus result
    consensus_signal: str = "inconclusive"
    """AgentSignal.value of the confidence-weighted consensus."""
    consensus_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    """Confidence of the consensus after applying disagreement penalties."""
    weighted_composite_score: float = 0.0
    """Signed composite in [-1, +1]. Positive = bullish, negative = bearish."""
    total_evidence_weight: float = 0.0
    """Sum of (weight * confidence) for all contributing agents."""
    disagreement_penalty_applied: float = 0.0
    """Total confidence penalty applied from detected disagreements."""

    # Narrative
    validation_narrative: str = ""
    """Human-readable one-paragraph summary of agreements, conflicts, and consensus."""

    # Metadata
    agents_considered: list[str] = Field(default_factory=list)
    agents_missing: list[str] = Field(default_factory=list)

    # ------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------

    @property
    def has_strong_consensus(self) -> bool:
        """True when consensus confidence exceeds 0.60 and no directional conflicts."""
        directional = [c for c in self.conflict_points if c.conflict_type == "directional"]
        return self.consensus_confidence >= 0.60 and len(directional) == 0

    @property
    def n_agreements(self) -> int:
        return len(self.agreement_points)

    @property
    def n_conflicts(self) -> int:
        return len(self.conflict_points)
