"""AgentPlan schema — captures intermediate reasoning produced by each agent.

EvidenceItem  — one piece of evidence required or obtained
NextStepType  — what the agent recommends as its next step
AgentPlan     — full planning artifact attached to every BaseAgentOutput
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class NextStepType(str, Enum):
    TOOL_CALL = "tool_call"
    """Agent wants another tool run to fill a gap."""
    AGENT_REQUEST = "agent_request"
    """Agent wants another agent to run for additional context."""
    CONCLUDE = "conclude"
    """Sufficient evidence obtained; emit final output."""
    INSUFFICIENT_DATA = "insufficient_data"
    """Critical evidence missing; output is degraded."""


class EvidenceItem(BaseModel):
    """One piece of evidence that an agent required or obtained."""

    description: str
    """Human-readable label, e.g. 'RSI14 reading'."""
    source: str
    """Tool name or agent name that provides this evidence."""
    obtained: bool = False
    value_summary: Optional[str] = None
    """Brief repr for logs, e.g. '62.3'."""
    missing_reason: Optional[str] = None
    """Why this item was unavailable, if not obtained."""


class AgentPlan(BaseModel):
    """Full planning artifact produced by each agent alongside its output.

    Captures: hypothesis, evidence required/obtained, gaps, confidence,
    and a concrete next-step recommendation.
    """

    agent_name: str
    symbol: str
    current_hypothesis: str
    """Working belief before evidence was gathered."""
    required_evidence: list[EvidenceItem]
    """All evidence items the agent declared it needs."""
    evidence_obtained: list[EvidenceItem]
    """Evidence items that were successfully collected."""
    gaps_identified: list[str]
    """Human-readable descriptions of missing evidence."""
    confidence_level: float
    """0–1 ratio of obtained/required evidence (not a ConfidenceScore)."""
    next_step: str
    """Human-readable recommendation for what should happen next."""
    next_step_type: NextStepType
    next_tool_call: Optional[str] = None
    """Tool name to call if next_step_type == TOOL_CALL."""
    next_tool_kwargs: dict[str, Any] = Field(default_factory=dict)
    next_agent_request: Optional[str] = None
    """Agent name to invoke if next_step_type == AGENT_REQUEST."""
    next_agent_reason: Optional[str] = None
    """Why another agent is needed."""
    reasoning_trace: list[str] = Field(default_factory=list)
    """Ordered log of reasoning steps taken during run()."""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
