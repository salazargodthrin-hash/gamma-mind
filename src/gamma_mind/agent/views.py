"""Agent-specific Pydantic schemas.

AnalystView      – structured output from each specialist agent
DebateRecord     – result of the contradiction-resolution debate
ResearchNote     – final synthesised research output
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

from gamma_mind.compliance import RESEARCH_DISCLAIMER, STRATEGY_DISCLAIMER, neutralize_marketing_language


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

    @field_validator("headline")
    @classmethod
    def _sanitize_headline(cls, value: str) -> str:
        return neutralize_marketing_language(value)

    @field_validator(
        "key_findings",
        "contradicting_evidence",
        "uncertainty_flags",
        "data_quality_notes",
        "reasoning_steps",
    )
    @classmethod
    def _sanitize_analyst_lists(cls, values: list[str]) -> list[str]:
        return [neutralize_marketing_language(v) for v in values]


class DebateRecord(BaseModel):
    """Record of the cross-analyst debate phase."""

    views_presented: list[str] = Field(default_factory=list)
    contradictions_identified: list[str] = Field(default_factory=list)
    resolution: str = ""
    confidence_adjustment: float = 0.0  # negative = lower confidence
    debate_rounds: int = 1

    @field_validator("resolution")
    @classmethod
    def _sanitize_resolution(cls, value: str) -> str:
        return neutralize_marketing_language(value)

    @field_validator("views_presented", "contradictions_identified")
    @classmethod
    def _sanitize_debate_lists(cls, values: list[str]) -> list[str]:
        return [neutralize_marketing_language(v) for v in values]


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
    strategy_suggestions: list[dict[str, Any]] = Field(default_factory=list)
    key_uncertainties: list[str] = Field(default_factory=list)
    invalidation_triggers: list[str] = Field(default_factory=list)
    synthesis_narrative: str = ""
    executive_summary: list[str] = Field(default_factory=list)
    disclaimer: str = RESEARCH_DISCLAIMER
    strategy_disclaimer: str = STRATEGY_DISCLAIMER

    # Metadata
    total_tool_calls: int = 0
    specialist_agents_used: list[str] = Field(default_factory=list)
    model_used: str = ""

    @field_validator("synthesis_narrative")
    @classmethod
    def _sanitize_narrative(cls, value: str) -> str:
        return neutralize_marketing_language(value)

    @field_validator("executive_summary", "key_uncertainties", "invalidation_triggers")
    @classmethod
    def _sanitize_lists(cls, values: list[str]) -> list[str]:
        return [neutralize_marketing_language(v) for v in values]

    @field_validator("strategy_suggestions")
    @classmethod
    def _sanitize_strategy_suggestions(cls, values: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        for item in values:
            updated = dict(item)
            for key in ("rationale", "avoid_reason"):
                if isinstance(updated.get(key), str):
                    updated[key] = neutralize_marketing_language(updated[key])
            updated.setdefault("disclaimer", STRATEGY_DISCLAIMER)
            cleaned.append(updated)
        return cleaned
