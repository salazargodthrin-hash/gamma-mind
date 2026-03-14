"""BaseAgent — abstract base class for all multi-agent architecture agents."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

from gamma_mind.multi_agent.schemas.base import BaseAgentOutput
from gamma_mind.multi_agent.schemas.plan import AgentPlan, EvidenceItem, NextStepType
from gamma_mind.multi_agent.schemas.session import AnalysisSession

if TYPE_CHECKING:
    from gamma_mind.multi_agent.agent_specs.schema import AgentInstructionSpec
    from gamma_mind.multi_agent.tools.base import ToolRegistry


class BaseAgent(ABC):
    """Abstract base for all specialist agents.

    Each agent:
    - Has a fixed ``agent_name`` (matches ToolRegistry access-control strings).
    - Receives a ``ToolRegistry`` on construction; calls tools via ``self._run_tool()``.
    - Must implement ``run()`` returning a typed ``BaseAgentOutput`` subclass.
    - Records its own execution to the shared ``AnalysisSession``.
    """

    agent_name: str = "BaseAgent"

    def __init__(self, registry: "ToolRegistry") -> None:
        self._registry = registry

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def execute(self, symbol: str, session: AnalysisSession, **kwargs) -> Optional[BaseAgentOutput]:
        """Run the agent and record result in the session."""
        session.record_agent_start(self.agent_name)
        t0 = time.perf_counter()
        try:
            output = self.run(symbol=symbol, session=session, **kwargs)
            elapsed = (time.perf_counter() - t0) * 1000
            session.record_agent_complete(self.agent_name, output, elapsed_ms=elapsed)
            return output
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000
            session.record_agent_failed(self.agent_name, str(exc), elapsed_ms=elapsed)
            return None

    @abstractmethod
    def run(self, symbol: str, session: AnalysisSession, **kwargs) -> BaseAgentOutput:
        """Agent-specific computation. Must return a typed BaseAgentOutput subclass."""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Spec / prompt access
    # ------------------------------------------------------------------

    @property
    def spec(self) -> Optional["AgentInstructionSpec"]:
        """Return the AgentInstructionSpec for this agent, or None if not registered."""
        from gamma_mind.multi_agent.agent_specs import AGENT_SPECS  # local import — avoids circular
        return AGENT_SPECS.get(self.agent_name)

    def system_prompt(self, symbol: Optional[str] = None) -> Optional[str]:
        """Render the instruction spec as a structured system-prompt string.

        Returns None if no spec is registered for this agent.

        Args:
            symbol: Optional ticker to embed in the prompt (e.g. 'NVDA').
        """
        s = self.spec
        if s is None:
            return None
        return s.to_system_prompt(symbol=symbol)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _run_tool(self, tool_name: str, **kwargs):
        """Call a tool through the registry with this agent's access control."""
        return self._registry.run(tool_name, self.agent_name, **kwargs)

    def _tool_data(self, tool_name: str, **kwargs):
        """Run a tool and return its .data, or None on failure."""
        result = self._run_tool(tool_name, **kwargs)
        if result.success:
            return result.data
        return None

    def _make_plan(
        self,
        symbol: str,
        current_hypothesis: str,
        required_evidence: list[EvidenceItem],
        evidence_obtained: list[EvidenceItem],
        reasoning_trace: list[str],
        *,
        next_agent_request: Optional[str] = None,
        next_agent_reason: Optional[str] = None,
        next_tool_call: Optional[str] = None,
        next_tool_kwargs: Optional[dict] = None,
    ) -> AgentPlan:
        """Build an AgentPlan from the agent's evidence state."""
        gaps = [e.description for e in required_evidence if not e.obtained]
        n_req = len(required_evidence)
        n_got = sum(1 for e in required_evidence if e.obtained)
        confidence_level = max(0.1, n_got / max(n_req, 1))

        if next_agent_request:
            next_step_type = NextStepType.AGENT_REQUEST
            next_step = (
                f"Request {next_agent_request}: "
                f"{next_agent_reason or 'additional context needed'}"
            )
        elif next_tool_call:
            next_step_type = NextStepType.TOOL_CALL
            next_step = f"Call tool '{next_tool_call}' for missing evidence"
        elif gaps:
            next_step_type = NextStepType.INSUFFICIENT_DATA
            next_step = "Missing: " + "; ".join(gaps[:3])
        else:
            next_step_type = NextStepType.CONCLUDE
            next_step = "All required evidence obtained; conclude analysis."

        return AgentPlan(
            agent_name=self.agent_name,
            symbol=symbol,
            current_hypothesis=current_hypothesis,
            required_evidence=required_evidence,
            evidence_obtained=evidence_obtained,
            gaps_identified=gaps,
            confidence_level=confidence_level,
            next_step=next_step,
            next_step_type=next_step_type,
            next_agent_request=next_agent_request,
            next_agent_reason=next_agent_reason,
            next_tool_call=next_tool_call,
            next_tool_kwargs=next_tool_kwargs or {},
            reasoning_trace=reasoning_trace,
        )
