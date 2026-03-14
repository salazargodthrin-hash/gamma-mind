"""Orchestration schemas — objective-driven, gap-aware execution models.

These schemas model the new MultiAgentOrchestrator's lifecycle:
  AnalysisRequest → AnalysisObjective → OrchestrationPlan
  → (execution loop) → ConclusionSet → OrchestrationResult
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel, Field

from gamma_mind.multi_agent.schemas.base import EpistemicLabel
from gamma_mind.multi_agent.schemas.report import FinalReport
from gamma_mind.multi_agent.schemas.session import AnalysisSession

if TYPE_CHECKING:
    from gamma_mind.multi_agent.schemas.plan import AgentPlan


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AnalysisFocus(str, Enum):
    FULL_ANALYSIS = "full_analysis"
    TECHNICAL_ONLY = "technical_only"
    OPTIONS_FLOW = "options_flow"
    WEEKLY_PRICE_TARGET = "weekly_price_target"
    RISK_ASSESSMENT = "risk_assessment"
    EARNINGS_SETUP = "earnings_setup"


class GapType(str, Enum):
    NO_OPTIONS_DATA = "no_options_data"
    INSUFFICIENT_HISTORY = "insufficient_history"
    LOW_CONFIDENCE = "low_confidence"
    CONFLICTING_SIGNALS = "conflicting_signals"
    AGENT_FAILURE = "agent_failure"
    ALL_STRATEGIES_VETOED = "all_strategies_vetoed"
    DATA_QUALITY_LOW = "data_quality_low"


class GapSeverity(str, Enum):
    BLOCKING = "blocking"
    """Pipeline cannot produce reliable output without resolving this gap."""
    DEGRADING = "degrading"
    """Output is less reliable but still usable."""
    ACCEPTABLE = "acceptable"
    """Known limitation, documented."""


class AgentSpecStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Analysis request / objective
# ---------------------------------------------------------------------------


class AnalysisRequest(BaseModel):
    """User-facing input to the orchestrator."""

    symbol: str
    query: str = ""
    """Free text; used to infer focus if focus is not explicitly set."""
    horizon_days: int = 5
    focus: Optional[AnalysisFocus] = None
    """If None, inferred from query."""
    include_options: bool = True
    include_strategy: bool = True
    fast_mode: bool = False
    """If True, skip positioning + strategy agents."""


class AnalysisObjective(BaseModel):
    """Structured representation of what the analysis must answer."""

    symbol: str
    horizon_days: int
    focus: AnalysisFocus
    required_agents: list[str]
    """Failure of any of these agents is BLOCKING."""
    optional_agents: list[str]
    """Failure of any of these agents is DEGRADING."""
    key_questions: list[str]
    constraints: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Execution plan
# ---------------------------------------------------------------------------


class AgentSpec(BaseModel):
    """Specification for one agent in the execution plan."""

    agent_name: str
    priority: int
    """Lower number = earlier execution group."""
    dependencies: list[str] = Field(default_factory=list)
    is_optional: bool = False
    skip_condition: Optional[GapType] = None
    """Skip this agent if the given gap type has been detected."""
    context_keys: list[str] = Field(default_factory=list)
    """Which output keys from earlier agents to pass as kwargs."""
    rationale: str = ""
    status: AgentSpecStatus = AgentSpecStatus.PENDING
    invocation_count: int = 0
    max_retries: int = 1


class OrchestrationPlan(BaseModel):
    """Mutable execution plan — updated as agents complete or are skipped."""

    objective: AnalysisObjective
    specs: list[AgentSpec]
    max_followup_iterations: int = 2
    current_iteration: int = 0

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_spec(self, name: str) -> Optional[AgentSpec]:
        for s in self.specs:
            if s.agent_name == name:
                return s
        return None

    def ready_specs(self, completed: set[str], skipped: set[str]) -> list[AgentSpec]:
        """Return specs whose dependencies are all complete/skipped and that are still PENDING."""
        resolved = completed | skipped
        return [
            s
            for s in self.specs
            if s.status == AgentSpecStatus.PENDING
            and all(dep in resolved for dep in s.dependencies)
        ]

    # ------------------------------------------------------------------
    # Mutation helpers
    # ------------------------------------------------------------------

    def mark_done(self, name: str) -> None:
        spec = self.get_spec(name)
        if spec:
            spec.status = AgentSpecStatus.DONE

    def mark_skipped(self, name: str, reason: str = "") -> None:
        spec = self.get_spec(name)
        if spec:
            spec.status = AgentSpecStatus.SKIPPED
            if reason and not spec.rationale:
                spec.rationale = reason

    def mark_failed(self, name: str, reason: str = "") -> None:
        spec = self.get_spec(name)
        if spec:
            spec.status = AgentSpecStatus.FAILED
            if reason:
                spec.rationale = reason

    def add_spec(self, spec: AgentSpec) -> None:
        """Add a follow-up spec (e.g. retry or additional agent)."""
        # Avoid duplicate by agent_name + invocation_count
        existing = self.get_spec(spec.agent_name)
        if existing and existing.status == AgentSpecStatus.FAILED:
            existing.status = AgentSpecStatus.PENDING
            existing.invocation_count += 1
            existing.rationale = spec.rationale
        else:
            self.specs.append(spec)

    def is_complete(self) -> bool:
        """True when no spec is still PENDING or RUNNING."""
        return all(
            s.status not in (AgentSpecStatus.PENDING, AgentSpecStatus.RUNNING)
            for s in self.specs
        )


# ---------------------------------------------------------------------------
# Knowledge models
# ---------------------------------------------------------------------------


class Conclusion(BaseModel):
    """A typed finding extracted from one agent's output."""

    source_agent: str
    claim: str
    epistemic_label: EpistemicLabel = EpistemicLabel.INFERENCE
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    tags: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    contradicted_by: list[str] = Field(default_factory=list)


class InformationGap(BaseModel):
    """Detected missing or insufficient information in the analysis."""

    gap_id: str
    gap_type: GapType
    description: str
    severity: GapSeverity
    affected_agents: list[str] = Field(default_factory=list)
    resolution_agent: Optional[str] = None
    resolved: bool = False
    resolution_note: str = ""


class FollowUpRequest(BaseModel):
    """Request for additional computation from an agent."""

    requesting_agent: str
    target_agent: str
    reason: str
    additional_context: dict[str, Any] = Field(default_factory=dict)
    priority: int = 5


class ConclusionSet(BaseModel):
    """Accumulated knowledge state across all agents."""

    conclusions: list[Conclusion] = Field(default_factory=list)
    gaps: list[InformationGap] = Field(default_factory=list)
    answered_questions: dict[str, str] = Field(default_factory=dict)
    """question → answering agent name"""
    open_questions: list[str] = Field(default_factory=list)
    follow_up_requests: list[FollowUpRequest] = Field(default_factory=list)

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add(self, conclusion: Conclusion) -> None:
        self.conclusions.append(conclusion)

    def add_gap(self, gap: InformationGap) -> None:
        self.gaps.append(gap)

    def mark_question_answered(self, question: str, agent: str) -> None:
        self.answered_questions[question] = agent
        if question in self.open_questions:
            self.open_questions.remove(question)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_by_agent(self, name: str) -> list[Conclusion]:
        return [c for c in self.conclusions if c.source_agent == name]

    def get_blocking_gaps(self) -> list[InformationGap]:
        return [g for g in self.gaps if g.severity == GapSeverity.BLOCKING and not g.resolved]

    def has_resolvable_gaps(self) -> bool:
        """True if any unresolved gap has a resolution_agent assigned."""
        return any(
            not g.resolved and g.resolution_agent is not None
            for g in self.gaps
        )

    def summary(self) -> str:
        n_conclusions = len(self.conclusions)
        n_gaps = len(self.gaps)
        n_blocking = len(self.get_blocking_gaps())
        n_answered = len(self.answered_questions)
        n_open = len(self.open_questions)
        return (
            f"{n_conclusions} conclusions, {n_gaps} gaps ({n_blocking} blocking), "
            f"{n_answered} questions answered, {n_open} open"
        )


# ---------------------------------------------------------------------------
# Decision log
# ---------------------------------------------------------------------------


class OrchestrationDecision(BaseModel):
    """Logged decision made by the orchestrator during execution."""

    decision_type: str
    """One of: parse_request, determine_objective, build_plan, invoke_agent,
    skip_agent, detect_gap, plan_followup, synthesize"""
    rationale: str
    affected_agents: list[str] = Field(default_factory=list)
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Final result
# ---------------------------------------------------------------------------


class OrchestrationResult(BaseModel):
    """Full result returned to the caller after analyze() completes."""

    model_config = {"arbitrary_types_allowed": True}

    request: AnalysisRequest
    objective: AnalysisObjective
    plan: OrchestrationPlan
    session: AnalysisSession
    conclusions: ConclusionSet
    decision_log: list[OrchestrationDecision] = Field(default_factory=list)
    final_report: Optional[FinalReport] = None
    followup_iterations: int = 0
    agent_outputs: dict[str, Any] = Field(default_factory=dict)
    """Raw outputs keyed by agent name; populated by the orchestrator."""

    # ------------------------------------------------------------------
    # Derived properties
    # ------------------------------------------------------------------

    @property
    def gaps_detected(self) -> list[InformationGap]:
        return self.conclusions.gaps

    @property
    def gaps_resolved(self) -> list[InformationGap]:
        return [g for g in self.conclusions.gaps if g.resolved]

    @property
    def agents_run(self) -> list[str]:
        return [s.agent_name for s in self.plan.specs if s.status == AgentSpecStatus.DONE]

    @property
    def agents_skipped(self) -> list[str]:
        return [s.agent_name for s in self.plan.specs if s.status == AgentSpecStatus.SKIPPED]

    @property
    def agent_plans(self) -> "dict[str, AgentPlan]":
        """Extract AgentPlan artifacts from all agent outputs (agent-name keys only)."""
        # Filter to canonical agent names (those ending in "Agent") to avoid
        # duplicate short-key entries (e.g. "technical" == "TechnicalAnalysisAgent").
        plans: dict[str, Any] = {}
        for agent_name, output in self.agent_outputs.items():
            if not agent_name.endswith("Agent"):
                continue  # skip short keys like "technical", "options", etc.
            if output is not None and hasattr(output, "plan") and output.plan is not None:
                plans[agent_name] = output.plan
        return plans

    @property
    def validation_report(self):
        """ValidationReport from cross-agent consensus synthesis, or None."""
        return getattr(self.session, "validation_report", None)
