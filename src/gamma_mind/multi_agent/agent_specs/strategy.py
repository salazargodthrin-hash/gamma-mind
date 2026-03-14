"""Instruction spec for StrategyAgent — Phase 3 trade structure proposals."""

from gamma_mind.multi_agent.agent_specs.schema import (
    AgentInstructionSpec,
    FailureBehavior,
    RequiredInput,
)
from gamma_mind.multi_agent.schemas.base import EpistemicLabel

STRATEGY_AGENT_SPEC = AgentInstructionSpec(
    agent_name="StrategyAgent",
    phase=3,
    priority=4,
    is_optional=True,
    dependencies=["ForecastAgent"],

    role=(
        "Proposes illustrative, risk-bounded options and stock trade structures "
        "based on the directional bias and IV environment — "
        "all output is labeled NOT FINANCIAL ADVICE."
    ),

    goals=[
        "Select strategy type from: BULLISH (bull_call_spread, long_call, cash_secured_put), "
        "BEARISH (bear_put_spread, long_put), or NEUTRAL (iron_condor, long_straddle).",
        "Use IV environment to choose between high-IV (spread/credit) and low/normal-IV "
        "(outright/debit) structures.",
        "Generate 2–4 StrategyCandidate objects with legs, metrics, and rationale.",
        "Mark the highest-conviction, non-avoided candidate as the primary recommendation.",
        "Request RiskAgent review when forecast confidence is below 0.35.",
        "Never propose naked options (uncovered short calls or puts).",
    ],

    epistemic_layer=EpistemicLabel.RECOMMENDATION,

    allowed_tools=[],  # No tool calls — operates directly on upstream inputs

    required_inputs=[
        RequiredInput(
            name="forecast",
            source="ForecastAgent",
            required=True,
            description=(
                "Directional bias, confidence, and price targets. "
                "Without this, no strategies can be generated."
            ),
        ),
        RequiredInput(
            name="options_report",
            source="OptionsFlowAgent",
            required=False,
            description=(
                "IV environment label and ATM IV for strategy type selection. "
                "Defaults to 'normal' IV environment if absent."
            ),
        ),
    ],

    output_schema="StrategyReport",

    constraints=[
        "ALL output must carry the NOT FINANCIAL ADVICE disclaimer.",
        "Never produces executable buy/sell orders — only illustrative structures.",
        "IV environment drives strategy type: high IV → spreads/credit; low/normal → outrights.",
        "Naked options (uncovered short calls or puts) are explicitly avoided.",
        "Returns empty candidates list with 'unavailable' note if ForecastReport is absent.",
        "Is optional — skipped in TECHNICAL_ONLY focus mode and when ForecastAgent failed.",
        "avoid flag on a candidate requires a non-empty avoid_reason.",
    ],

    failure_behavior=FailureBehavior(
        on_missing_inputs=(
            "If forecast is absent, return StrategyReport with candidates=[] "
            "and strategies_avoided=['All strategies: forecast unavailable']."
        ),
        on_tool_failure=(
            "Not applicable — this agent makes no tool calls. "
            "All logic is derived from upstream inputs."
        ),
        fallback_output=(
            "StrategyReport with candidates=[], signal=INCONCLUSIVE, "
            "and confidence=ConfidenceScore.unavailable()."
        ),
        min_data_required=(
            "ForecastReport is the only hard requirement. "
            "IV environment defaults to 'normal' if OptionsFlowReport is absent."
        ),
    ),

    notes=(
        "Strategy types map to StrategyType enum: "
        "BULL_CALL_SPREAD, LONG_CALL, CASH_SECURED_PUT (bullish); "
        "BEAR_PUT_SPREAD, LONG_PUT (bearish); "
        "IRON_CONDOR, LONG_STRADDLE (neutral). "
        "Metrics (max_profit, max_loss) are approximate illustrative values only."
    ),
)
