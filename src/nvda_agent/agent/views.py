"""Agent-specific Pydantic schemas.

AnalystView      – structured output from each specialist agent
DebateRecord     – result of the contradiction-resolution debate
ResearchNote     – final synthesised research output
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class UncertaintyLevel(str, Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    VERY_HIGH = "VERY_HIGH"


class AnalystView(BaseModel):
    """Structured output from a specialist analyst agent."""

    analyst_type: str  # "technical" | "options" | "macro"
    bias: str          # "bullish" | "bearish" | "neutral"
    confidence: float = Field(ge=0.0, le=1.0)
    headline: str = ""

    # Supporting evidence
    key_findings: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    uncertainty_flags: list[str] = Field(default_factory=list)
    data_quality_notes: list[str] = Field(default_factory=list)

    # Optional price targets the analyst identified
    price_target: Optional[float] = None
    support_level: Optional[float] = None
    resistance_level: Optional[float] = None

    # Audit trail
    tools_called: list[str] = Field(default_factory=list)
    reasoning_steps: list[str] = Field(default_factory=list)


class DebateRecord(BaseModel):
    """Record of the cross-analyst debate phase."""

    views_presented: list[str] = Field(default_factory=list)
    contradictions_identified: list[str] = Field(default_factory=list)
    resolution: str = ""
    confidence_adjustment: float = 0.0  # negative = lower confidence
    debate_rounds: int = 1


class ResearchNote(BaseModel):
    """Final synthesised research output from the agent pipeline."""

    symbol: str
    consensus_bias: str  # "bullish" | "bearish" | "neutral"
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty_level: UncertaintyLevel = UncertaintyLevel.MODERATE

    # Per-specialist views
    technical_view: Optional[AnalystView] = None
    options_view: Optional[AnalystView] = None
    macro_view: Optional[AnalystView] = None

    # Debate (populated only if contradictions were detected)
    debate: Optional[DebateRecord] = None

    # Forecast
    friday_close_target: Optional[float] = None
    friday_close_range_low: Optional[float] = None
    friday_close_range_high: Optional[float] = None

    # Output
    strategy_suggestions: list[dict] = Field(default_factory=list)
    key_uncertainties: list[str] = Field(default_factory=list)
    invalidation_triggers: list[str] = Field(default_factory=list)
    synthesis_narrative: str = ""
    executive_summary: list[str] = Field(default_factory=list)

    # Metadata
    total_tool_calls: int = 0
    specialist_agents_used: list[str] = Field(default_factory=list)
    model_used: str = ""
