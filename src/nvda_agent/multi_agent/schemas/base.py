"""Base schemas shared across all agents.

EpistemicLabel  — FACT | INFERENCE | RECOMMENDATION (enforced, not convention)
ConfidenceScore — 4-dimensional score; adjusted property gives evidence-weighted value
AgentSignal     — granular directional signal enum with magnitude helpers
BaseAgentOutput — base class for all 8 agent output schemas
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Epistemic layer
# ---------------------------------------------------------------------------


class EpistemicLabel(str, Enum):
    """What kind of claim is this output making?"""

    FACT = "FACT"
    """Directly observed or computed from data with no subjective interpretation.
    Examples: RSI reading, current price, max pain strike computed from OI data."""

    INFERENCE = "INFERENCE"
    """A conclusion derived from facts using a model or judgment.
    Examples: 'trend is bullish', 'dealers are long gamma', 'risk is elevated'."""

    RECOMMENDATION = "RECOMMENDATION"
    """An actionable proposal requiring knowledge of the investor's intent.
    Examples: 'buy a bull call spread', 'size position at 50%'.
    Always labeled NOT FINANCIAL ADVICE."""

    META = "META"
    """Meta-level information about the analysis itself — disagreements, caveats, methodology."""


# ---------------------------------------------------------------------------
# Directional signal
# ---------------------------------------------------------------------------


class AgentSignal(str, Enum):
    """Granular 7-level directional signal with inconclusive fallback."""

    STRONGLY_BULLISH = "strongly_bullish"
    BULLISH = "bullish"
    MILDLY_BULLISH = "mildly_bullish"
    NEUTRAL = "neutral"
    MILDLY_BEARISH = "mildly_bearish"
    BEARISH = "bearish"
    STRONGLY_BEARISH = "strongly_bearish"
    INCONCLUSIVE = "inconclusive"

    # -- Directional helpers -------------------------------------------------

    def is_bullish(self) -> bool:
        return self in {
            AgentSignal.STRONGLY_BULLISH,
            AgentSignal.BULLISH,
            AgentSignal.MILDLY_BULLISH,
        }

    def is_bearish(self) -> bool:
        return self in {
            AgentSignal.STRONGLY_BEARISH,
            AgentSignal.BEARISH,
            AgentSignal.MILDLY_BEARISH,
        }

    def is_neutral(self) -> bool:
        return self in {AgentSignal.NEUTRAL, AgentSignal.INCONCLUSIVE}

    def magnitude(self) -> float:
        """Return signed magnitude in [-1, +1]. Bullish = positive."""
        _map = {
            AgentSignal.STRONGLY_BULLISH: 0.90,
            AgentSignal.BULLISH: 0.65,
            AgentSignal.MILDLY_BULLISH: 0.35,
            AgentSignal.NEUTRAL: 0.00,
            AgentSignal.MILDLY_BEARISH: -0.35,
            AgentSignal.BEARISH: -0.65,
            AgentSignal.STRONGLY_BEARISH: -0.90,
            AgentSignal.INCONCLUSIVE: 0.00,
        }
        return _map[self]

    def is_opposite(self, other: "AgentSignal") -> bool:
        """True when the two signals point in opposite directions."""
        return self.is_bullish() and other.is_bearish() or self.is_bearish() and other.is_bullish()

    def step_toward_neutral(self) -> "AgentSignal":
        """Return the next signal closer to neutral (for conservative fallback)."""
        _step = {
            AgentSignal.STRONGLY_BULLISH: AgentSignal.BULLISH,
            AgentSignal.BULLISH: AgentSignal.MILDLY_BULLISH,
            AgentSignal.MILDLY_BULLISH: AgentSignal.NEUTRAL,
            AgentSignal.NEUTRAL: AgentSignal.NEUTRAL,
            AgentSignal.MILDLY_BEARISH: AgentSignal.NEUTRAL,
            AgentSignal.BEARISH: AgentSignal.MILDLY_BEARISH,
            AgentSignal.STRONGLY_BEARISH: AgentSignal.BEARISH,
            AgentSignal.INCONCLUSIVE: AgentSignal.INCONCLUSIVE,
        }
        return _step[self]

    @classmethod
    def from_magnitude(cls, mag: float) -> "AgentSignal":
        """Convert a signed score in [-1, +1] to an AgentSignal."""
        if mag >= 0.75:
            return cls.STRONGLY_BULLISH
        elif mag >= 0.45:
            return cls.BULLISH
        elif mag >= 0.15:
            return cls.MILDLY_BULLISH
        elif mag >= -0.15:
            return cls.NEUTRAL
        elif mag >= -0.45:
            return cls.MILDLY_BEARISH
        elif mag >= -0.75:
            return cls.BEARISH
        else:
            return cls.STRONGLY_BEARISH


# ---------------------------------------------------------------------------
# Confidence scoring
# ---------------------------------------------------------------------------


class ConfidenceScore(BaseModel):
    """4-dimensional evidence-weighted confidence score.

    Use the `.adjusted` property for all cross-agent comparisons and synthesis.
    Raw `.value` is the agent's self-reported certainty before weighting.
    """

    value: float = Field(ge=0.0, le=1.0, description="Raw agent confidence (0–1)")
    evidence_weight: float = Field(
        ge=0.0, le=1.0, description="Volume of supporting evidence (0–1)"
    )
    signal_alignment: float = Field(
        ge=0.0, le=1.0, description="Internal signal consistency (0–1)"
    )
    data_quality: float = Field(
        ge=0.0, le=1.0, description="Input data freshness and completeness (0–1)"
    )
    rationale: str = Field(default="", description="Plain-language explanation")

    @property
    def adjusted(self) -> float:
        """Evidence-weighted confidence; clamped to [0.10, 0.90]."""
        weight = (
            0.40 * self.evidence_weight
            + 0.30 * self.signal_alignment
            + 0.30 * self.data_quality
        )
        return round(min(0.90, max(0.10, self.value * weight)), 3)

    # -- Factory shortcuts ---------------------------------------------------

    @classmethod
    def low(cls, rationale: str = "") -> "ConfidenceScore":
        return cls(
            value=0.35,
            evidence_weight=0.40,
            signal_alignment=0.40,
            data_quality=0.60,
            rationale=rationale,
        )

    @classmethod
    def medium(cls, rationale: str = "") -> "ConfidenceScore":
        return cls(
            value=0.60,
            evidence_weight=0.65,
            signal_alignment=0.65,
            data_quality=0.80,
            rationale=rationale,
        )

    @classmethod
    def high(cls, rationale: str = "") -> "ConfidenceScore":
        return cls(
            value=0.80,
            evidence_weight=0.85,
            signal_alignment=0.85,
            data_quality=0.90,
            rationale=rationale,
        )

    @classmethod
    def unavailable(cls, reason: str = "data unavailable") -> "ConfidenceScore":
        return cls(
            value=0.20,
            evidence_weight=0.10,
            signal_alignment=0.10,
            data_quality=0.10,
            rationale=reason,
        )

    def penalise(self, delta: float) -> "ConfidenceScore":
        """Return a new score with `value` reduced by `delta`."""
        return self.model_copy(update={"value": max(0.10, self.value - delta)})


# ---------------------------------------------------------------------------
# Base agent output
# ---------------------------------------------------------------------------


class BaseAgentOutput(BaseModel):
    """Base schema for all 8 agent output types.

    Subclasses add their domain-specific fields.
    `signal` (alias: `primary_signal`) is the canonical signal used for disagreement detection.
    """

    # Identity — all have defaults so subclasses can construct without boilerplate
    agent_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_name: str = Field(default="")
    agent_type: str = Field(default="")
    """Populated automatically from agent_name if not set."""
    symbol: str = ""
    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc)
    )

    # Epistemic contract — every output must declare its layer
    epistemic_layer: EpistemicLabel = EpistemicLabel.FACT

    # Confidence — every output must score itself
    confidence: ConfidenceScore = Field(default_factory=ConfidenceScore.unavailable)

    # Primary signal — canonical signal for disagreement detection
    signal: AgentSignal = AgentSignal.INCONCLUSIVE
    primary_signal: AgentSignal = AgentSignal.INCONCLUSIVE
    """Alias kept for schema compatibility; mirrors `signal`."""

    # Audit trail
    processing_time_ms: int = 0
    tools_called: list[str] = Field(default_factory=list)
    llm_calls_made: int = 0

    # Health flags
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    data_gaps: list[str] = Field(default_factory=list)

    # Planning artifact — set by each agent after calling _make_plan()
    # Typed as Any to avoid circular-import issues; actual type is AgentPlan.
    plan: Optional[object] = Field(default=None)

    @model_validator(mode="after")
    def _sync_signal_aliases(self) -> "BaseAgentOutput":
        """Keep signal / primary_signal in sync; use agent_name as agent_type fallback."""
        if self.signal != AgentSignal.INCONCLUSIVE and self.primary_signal == AgentSignal.INCONCLUSIVE:
            self.primary_signal = self.signal
        elif self.primary_signal != AgentSignal.INCONCLUSIVE and self.signal == AgentSignal.INCONCLUSIVE:
            self.signal = self.primary_signal
        if not self.agent_type and self.agent_name:
            self.agent_type = self.agent_name
        elif not self.agent_name and self.agent_type:
            self.agent_name = self.agent_type
        return self

    # ------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------

    @property
    def is_reliable(self) -> bool:
        """True when no errors and data quality is acceptable."""
        return len(self.errors) == 0 and self.confidence.data_quality >= 0.50

    @property
    def is_bullish(self) -> bool:
        return self.primary_signal.is_bullish()

    @property
    def is_bearish(self) -> bool:
        return self.primary_signal.is_bearish()

    @property
    def adjusted_confidence(self) -> float:
        return self.confidence.adjusted
