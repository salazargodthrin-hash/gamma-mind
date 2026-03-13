"""Agent specs registry — maps agent_name → AgentInstructionSpec.

Usage:
    from nvda_agent.multi_agent.agent_specs import AGENT_SPECS, get_spec, get_system_prompt

    spec = get_spec("TechnicalAnalysisAgent")
    prompt = get_system_prompt("TechnicalAnalysisAgent", symbol="NVDA")
"""

from __future__ import annotations

from typing import Optional

from nvda_agent.multi_agent.agent_specs.schema import AgentInstructionSpec
from nvda_agent.multi_agent.agent_specs.market_data import MARKET_DATA_AGENT_SPEC
from nvda_agent.multi_agent.agent_specs.technical import TECHNICAL_AGENT_SPEC
from nvda_agent.multi_agent.agent_specs.options import OPTIONS_AGENT_SPEC
from nvda_agent.multi_agent.agent_specs.positioning import POSITIONING_AGENT_SPEC
from nvda_agent.multi_agent.agent_specs.forecast import FORECAST_AGENT_SPEC
from nvda_agent.multi_agent.agent_specs.strategy import STRATEGY_AGENT_SPEC
from nvda_agent.multi_agent.agent_specs.risk import RISK_AGENT_SPEC
from nvda_agent.multi_agent.agent_specs.report import REPORT_AGENT_SPEC


AGENT_SPECS: dict[str, AgentInstructionSpec] = {
    "MarketDataAgent": MARKET_DATA_AGENT_SPEC,
    "TechnicalAnalysisAgent": TECHNICAL_AGENT_SPEC,
    "OptionsFlowAgent": OPTIONS_AGENT_SPEC,
    "MarketMakerPositioningAgent": POSITIONING_AGENT_SPEC,
    "ForecastAgent": FORECAST_AGENT_SPEC,
    "StrategyAgent": STRATEGY_AGENT_SPEC,
    "RiskAgent": RISK_AGENT_SPEC,
    "ReportAgent": REPORT_AGENT_SPEC,
}

# Ordered by execution phase then priority for documentation and iteration use
AGENT_SPECS_ORDERED: list[AgentInstructionSpec] = [
    MARKET_DATA_AGENT_SPEC,
    TECHNICAL_AGENT_SPEC,
    OPTIONS_AGENT_SPEC,
    POSITIONING_AGENT_SPEC,
    FORECAST_AGENT_SPEC,
    STRATEGY_AGENT_SPEC,
    RISK_AGENT_SPEC,
    REPORT_AGENT_SPEC,
]


def get_spec(agent_name: str) -> Optional[AgentInstructionSpec]:
    """Return the AgentInstructionSpec for *agent_name*, or None if unknown."""
    return AGENT_SPECS.get(agent_name)


def get_system_prompt(agent_name: str, symbol: Optional[str] = None) -> Optional[str]:
    """Render the system prompt for *agent_name* as a string, or None if unknown.

    Args:
        agent_name: Exact agent class name (e.g. 'TechnicalAnalysisAgent').
        symbol: Optional ticker symbol to embed in the prompt (e.g. 'NVDA').
    """
    spec = get_spec(agent_name)
    if spec is None:
        return None
    return spec.to_system_prompt(symbol=symbol)


__all__ = [
    "AgentInstructionSpec",
    "AGENT_SPECS",
    "AGENT_SPECS_ORDERED",
    "get_spec",
    "get_system_prompt",
]
