"""Agent-based multi-specialist research orchestrator.

Public API::

    from nvda_agent.agent import ResearchOrchestrator, ResearchNote, AnalystView

    orch = ResearchOrchestrator.from_env()
    note = orch.research("NVDA", horizon_days=10)
"""

from nvda_agent.agent.orchestrator import ResearchOrchestrator
from nvda_agent.agent.views import AnalystView, DebateRecord, ResearchNote, UncertaintyLevel

__all__ = [
    "ResearchOrchestrator",
    "ResearchNote",
    "AnalystView",
    "DebateRecord",
    "UncertaintyLevel",
]
