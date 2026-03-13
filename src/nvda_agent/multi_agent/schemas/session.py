"""AnalysisSession — shared mutable state for the entire pipeline run.

The session is created by the orchestrator before Phase 1 and passed to every
agent's run() method. Agents read earlier outputs and write their own output.
On completion it is returned to the caller as the full run record.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Optional

from pydantic import BaseModel, Field

from nvda_agent.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel

if TYPE_CHECKING:
    # Avoid circular imports — actual models imported in type hints only
    from nvda_agent.multi_agent.schemas.forecast import ForecastReport
    from nvda_agent.multi_agent.schemas.market_data import MarketDataReport
    from nvda_agent.multi_agent.schemas.options import OptionsFlowReport
    from nvda_agent.multi_agent.schemas.positioning import MMPositioningReport
    from nvda_agent.multi_agent.schemas.report import FinalReport
    from nvda_agent.multi_agent.schemas.risk import RiskReport
    from nvda_agent.multi_agent.schemas.strategy import StrategyReport
    from nvda_agent.multi_agent.schemas.technical import TechnicalReport


# ---------------------------------------------------------------------------
# Agent execution status
# ---------------------------------------------------------------------------


class AgentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"
    SKIPPED = "skipped"


class AgentExecutionEntry(BaseModel):
    """Audit log entry for a single agent run."""

    agent_type: str
    started_at: datetime
    completed_at: Optional[datetime] = None
    status: AgentStatus = AgentStatus.RUNNING
    error: Optional[str] = None
    tool_calls_made: int = 0
    llm_calls_made: int = 0

    @property
    def latency_ms(self) -> Optional[int]:
        if self.completed_at is None:
            return None
        return int((self.completed_at - self.started_at).total_seconds() * 1000)


# ---------------------------------------------------------------------------
# Disagreement records
# ---------------------------------------------------------------------------


class DisagreementType(str, Enum):
    DIRECTIONAL = "directional"
    """Two agents have opposite primary_signal with confidence > threshold."""

    MAGNITUDE = "magnitude"
    """Same direction but magnitude differs by > 0.40."""

    PRICE_TARGET = "price_target"
    """Forecast target falls outside Risk's safe operating zone."""

    RISK_VETO = "risk_veto"
    """RiskAgent CRITICAL flag applies to a strategy StrategyAgent marked primary."""


class DisagreementRecord(BaseModel):
    """Records a detected conflict between two agents."""

    detected_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc)
    )
    disagreement_type: DisagreementType
    agent_a: str
    agent_b: str
    description: str

    # Signal comparison (all optional for flexibility)
    agent_a_signal: AgentSignal = AgentSignal.INCONCLUSIVE
    agent_b_signal: AgentSignal = AgentSignal.INCONCLUSIVE
    agent_a_adjusted_confidence: float = 0.0
    agent_b_adjusted_confidence: float = 0.0

    # Human-readable values (alternative to signal fields for non-directional disagreements)
    agent_a_value: str = ""
    agent_b_value: str = ""

    # Resolution
    resolved: bool = False
    resolution_narrative: Optional[str] = None
    confidence_penalty: float = 0.0
    """Applied to ForecastAgent confidence during synthesis (negative effect)."""

    @property
    def severity(self) -> str:
        if self.disagreement_type == DisagreementType.RISK_VETO:
            return "CRITICAL"
        if self.disagreement_type == DisagreementType.DIRECTIONAL:
            return "HIGH"
        if self.disagreement_type == DisagreementType.MAGNITUDE:
            return "MEDIUM"
        return "LOW"


# ---------------------------------------------------------------------------
# Analysis session
# ---------------------------------------------------------------------------


class AnalysisSession(BaseModel):
    """Shared mutable state for one full analysis pipeline run.

    Created by MultiAgentOrchestrator before Phase 1.
    All 8 agents read from and write to this object.
    Returned to the caller as the complete run record.
    """

    model_config = {"arbitrary_types_allowed": True}

    # Identity
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str
    horizon_days: int = 5
    started_at: datetime = Field(
        default_factory=lambda: datetime.now(tz=timezone.utc)
    )
    created_at: Optional[datetime] = None
    """Alias for started_at; accepted on construction for convenience."""
    completed_at: Optional[datetime] = None

    # Phase outputs — populated as pipeline progresses
    market_data_report: Optional[object] = None   # MarketDataReport
    technical_report: Optional[object] = None      # TechnicalReport
    options_flow_report: Optional[object] = None   # OptionsFlowReport
    mm_positioning_report: Optional[object] = None # MMPositioningReport
    forecast_report: Optional[object] = None       # ForecastReport
    strategy_report: Optional[object] = None       # StrategyReport
    risk_report: Optional[object] = None           # RiskReport
    final_report: Optional[object] = None          # FinalReport

    # Cross-agent coordination
    disagreements: list[DisagreementRecord] = Field(default_factory=list)
    execution_log: list[AgentExecutionEntry] = Field(default_factory=list)
    validation_report: Optional[object] = None  # ValidationReport, set after Phase 1
    memory: Optional[object] = None  # AnalysisMemory, populated by orchestrator after pipeline completes

    # Run statistics
    total_tool_calls: int = 0
    total_llm_calls: int = 0

    # Configuration flags
    include_options: bool = True
    llm_enabled: bool = True
    models_config: dict[str, str] = Field(default_factory=dict)

    # ------------------------------------------------------------------
    # Session management helpers
    # ------------------------------------------------------------------

    def record_agent_start(self, agent_type: str) -> AgentExecutionEntry:
        """Create and register an execution log entry. Returns the entry."""
        entry = AgentExecutionEntry(
            agent_type=agent_type,
            started_at=datetime.now(tz=timezone.utc),
            status=AgentStatus.RUNNING,
        )
        self.execution_log.append(entry)
        return entry

    def record_agent_complete(
        self,
        agent_type_or_entry,
        output=None,
        elapsed_ms: float = 0.0,
        tool_calls: int = 0,
        llm_calls: int = 0,
    ) -> None:
        """Mark an agent as complete. Accepts either an AgentExecutionEntry or agent_type str."""
        entry = self._resolve_entry(agent_type_or_entry)
        if entry is None:
            return
        entry.completed_at = datetime.now(tz=timezone.utc)
        entry.status = AgentStatus.COMPLETE
        entry.tool_calls_made = tool_calls
        entry.llm_calls_made = llm_calls
        self.total_tool_calls += tool_calls
        self.total_llm_calls += llm_calls

    def record_agent_failed(
        self,
        agent_type_or_entry,
        error: str = "",
        elapsed_ms: float = 0.0,
    ) -> None:
        """Mark an agent as failed. Accepts either an AgentExecutionEntry or agent_type str."""
        entry = self._resolve_entry(agent_type_or_entry)
        if entry is None:
            # Create a stub entry
            entry = AgentExecutionEntry(
                agent_type=str(agent_type_or_entry),
                started_at=datetime.now(tz=timezone.utc),
            )
            self.execution_log.append(entry)
        entry.completed_at = datetime.now(tz=timezone.utc)
        entry.status = AgentStatus.FAILED
        entry.error = error

    def _resolve_entry(self, agent_type_or_entry) -> Optional[AgentExecutionEntry]:
        """Return the AgentExecutionEntry whether given an entry or a string."""
        if isinstance(agent_type_or_entry, AgentExecutionEntry):
            return agent_type_or_entry
        # Search by agent_type string (most recent RUNNING entry)
        for entry in reversed(self.execution_log):
            if entry.agent_type == agent_type_or_entry and entry.status == AgentStatus.RUNNING:
                return entry
        return None

    def record_agent_skipped(self, agent_type: str, reason: str) -> None:
        entry = AgentExecutionEntry(
            agent_type=agent_type,
            started_at=datetime.now(tz=timezone.utc),
            completed_at=datetime.now(tz=timezone.utc),
            status=AgentStatus.SKIPPED,
            error=reason,
        )
        self.execution_log.append(entry)

    def add_disagreement(self, disagreement: DisagreementRecord) -> None:
        self.disagreements.append(disagreement)

    # ------------------------------------------------------------------
    # Derived state helpers
    # ------------------------------------------------------------------

    @property
    def has_unresolved_disagreements(self) -> bool:
        return any(not d.resolved for d in self.disagreements)

    @property
    def directional_disagreements(self) -> list[DisagreementRecord]:
        return [d for d in self.disagreements if d.disagreement_type == DisagreementType.DIRECTIONAL]

    @property
    def total_confidence_penalty(self) -> float:
        return sum(d.confidence_penalty for d in self.disagreements)

    @property
    def is_complete(self) -> bool:
        return self.final_report is not None

    @property
    def agent_statuses(self) -> dict[str, AgentStatus]:
        result: dict[str, AgentStatus] = {}
        for entry in self.execution_log:
            result[entry.agent_type] = entry.status
        return result

    @property
    def has_options_data(self) -> bool:
        return self.options_flow_report is not None

    @property
    def has_mm_data(self) -> bool:
        return self.mm_positioning_report is not None

    def disagreement_summaries(self) -> list[str]:
        """Return human-readable summaries of all disagreements."""
        return [
            f"[{d.disagreement_type.value}] {d.agent_a} vs {d.agent_b}: {d.description}"
            for d in self.disagreements
        ]

    def summary(self) -> str:
        """One-line diagnostic summary."""
        agents_done = sum(
            1 for e in self.execution_log if e.status == AgentStatus.COMPLETE
        )
        agents_failed = sum(
            1 for e in self.execution_log if e.status == AgentStatus.FAILED
        )
        disagree_count = len(self.disagreements)
        return (
            f"Session {self.session_id[:8]} | {self.symbol} | "
            f"{agents_done} agents OK, {agents_failed} failed | "
            f"{disagree_count} disagreements | "
            f"{'complete' if self.is_complete else 'in progress'}"
        )
