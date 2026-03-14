"""Agent-based multi-specialist research orchestrator.

Public API::

    from gamma_mind.agent import ResearchOrchestrator, ResearchNote, AnalystView

    orch = ResearchOrchestrator.from_env()
    note = orch.research("NVDA", horizon_days=10)
"""

from gamma_mind.agent.orchestrator import ResearchOrchestrator
from gamma_mind.agent.views import AnalystView, DebateRecord, ResearchNote, UncertaintyLevel

__all__ = [
    "ResearchOrchestrator",
    "ResearchNote",
    "AnalystView",
    "DebateRecord",
    "UncertaintyLevel",
]
