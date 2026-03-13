"""Instruction spec for RiskAgent — Phase 3 risk assessment with veto authority."""

from nvda_agent.multi_agent.agent_specs.schema import (
    AgentInstructionSpec,
    FailureBehavior,
    RequiredInput,
)
from nvda_agent.multi_agent.schemas.base import EpistemicLabel

RISK_AGENT_SPEC = AgentInstructionSpec(
    agent_name="RiskAgent",
    phase=3,
    priority=4,
    is_optional=True,
    dependencies=["ForecastAgent"],

    role=(
        "Identifies and flags trading risks across six categories and holds veto authority "
        "over strategy proposals — only CRITICAL-severity flags trigger an actual veto."
    ),

    goals=[
        "Check IV risk: flag MEDIUM (IV>0.45) or HIGH (IV>0.65) for elevated premium cost.",
        "Check gamma squeeze risk: flag MEDIUM (squeeze>0.40) or HIGH (squeeze>0.65).",
        "Check regime uncertainty: flag MEDIUM when ≥2 cross-agent disagreements or "
        "forecast confidence <0.40.",
        "Check directional conflict: flag HIGH when TA and Options oppose at >0.55 confidence each.",
        "Check data quality: flag HIGH if market_data is absent; MEDIUM if quality <0.40.",
        "Check overconfidence: flag MEDIUM when forecast confidence >0.85.",
        "Determine overall risk level (highest-severity flag wins).",
        "Recommend position sizing: full (LOW/MEDIUM), half (HIGH), quarter (CRITICAL).",
        "Apply CRITICAL veto to all strategy candidates when any CRITICAL flag is active.",
        "Build four scenario analyses: base (50%), bull (25%), bear (20%), tail_risk (5%).",
    ],

    epistemic_layer=EpistemicLabel.INFERENCE,

    allowed_tools=[],  # No tool calls — evaluates upstream reports directly

    required_inputs=[
        RequiredInput(
            name="market_data",
            source="MarketDataAgent",
            required=False,
            description="Data quality score for the DATA_QUALITY_LOW risk check.",
        ),
        RequiredInput(
            name="technical",
            source="TechnicalAnalysisAgent",
            required=False,
            description="Technical signal for DIRECTIONAL_CONFLICT check.",
        ),
        RequiredInput(
            name="options",
            source="OptionsFlowAgent",
            required=False,
            description="ATM IV for HIGH_IV_ENVIRONMENT check.",
        ),
        RequiredInput(
            name="positioning",
            source="MarketMakerPositioningAgent",
            required=False,
            description="squeeze_risk for GAMMA_SQUEEZE_RISK check.",
        ),
        RequiredInput(
            name="forecast",
            source="ForecastAgent",
            required=False,
            description="confidence_5d and price_targets for OVERCONFIDENCE and scenario analysis.",
        ),
        RequiredInput(
            name="strategy",
            source="StrategyAgent",
            required=False,
            description="Strategy candidates subject to CRITICAL veto.",
        ),
    ],

    output_schema="RiskReport",

    constraints=[
        "Only CRITICAL severity flags trigger a strategy veto — MEDIUM and HIGH do not.",
        "Never recommends alternative strategies — veto authority is binary (approve/veto).",
        "Signal is always INCONCLUSIVE; the risk agent is directional-signal-agnostic.",
        "Position sizing is a recommendation, not a mandate; final sizing is the operator's decision.",
        "next_step_type is always CONCLUDE — risk assessment is always the terminal step.",
        "Is optional — but strongly recommended for FULL_ANALYSIS and EARNINGS_SETUP modes.",
    ],

    failure_behavior=FailureBehavior(
        on_missing_inputs=(
            "Assess only the reports that were provided. "
            "Missing inputs are noted in the reasoning trace but do not block output. "
            "A missing market_data always triggers a DATA_QUALITY_LOW HIGH flag."
        ),
        on_tool_failure=(
            "Not applicable — this agent makes no tool calls."
        ),
        fallback_output=(
            "RiskReport with a DATA_QUALITY_LOW HIGH flag, "
            "overall_risk_level=HIGH, and position_size='half'."
        ),
        min_data_required=(
            "None — RiskAgent can produce a minimal risk assessment from the session "
            "disagreement log alone."
        ),
    ),

    notes=(
        "Risk severity ladder: LOW → MEDIUM → HIGH → CRITICAL. "
        "Strategy veto threshold is CRITICAL only. "
        "The session.disagreements list is checked directly (not via a tool)."
    ),
)
