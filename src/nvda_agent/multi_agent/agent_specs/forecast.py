"""Instruction spec for ForecastAgent — Phase 2 directional synthesis."""

from nvda_agent.multi_agent.agent_specs.schema import (
    AgentInstructionSpec,
    FailureBehavior,
    RequiredInput,
)
from nvda_agent.multi_agent.schemas.base import EpistemicLabel

FORECAST_AGENT_SPEC = AgentInstructionSpec(
    agent_name="ForecastAgent",
    phase=2,
    priority=3,
    is_optional=False,
    dependencies=["MarketDataAgent"],

    role=(
        "Synthesises directional bias and price targets from Phase 1 signals using a "
        "weighted model: Technical 40%, Options 40%, MM Positioning 10%, Macro 10%."
    ),

    goals=[
        "Compute the weighted composite signal score from all available Phase 1 outputs.",
        "If a ConsensusEngine ValidationReport is available on the session, use its "
        "consensus_signal and consensus_confidence instead of the raw weighted average.",
        "Apply cross-agent disagreement confidence penalties (−0.10 per disagreement, floor 0.30).",
        "Derive 5-day and 10-day directional biases (10-day is one step toward neutral).",
        "Build price targets: point estimate, 1σ/2σ confidence bands, bull/bear invalidation levels.",
        "Use ATM IV formula for price bands when IV is available; fall back to ATR14.",
        "Generate bull case and bear case narratives from Phase 1 key findings.",
        "List invalidation triggers as human-readable price conditions.",
        "Request RiskAgent review when disagreement penalty exceeds 0.20.",
    ],

    epistemic_layer=EpistemicLabel.INFERENCE,

    allowed_tools=[
        "aggregate_forecast_signals",
        "estimate_weekly_move",
        "fetch_ohlcv",  # spot price fallback when market_data is absent
    ],

    required_inputs=[
        RequiredInput(
            name="market_data",
            source="MarketDataAgent",
            required=False,
            description="Spot price, data quality score. Falls back to fetch_ohlcv if absent.",
        ),
        RequiredInput(
            name="technical",
            source="TechnicalAnalysisAgent",
            required=False,
            description="Technical bias and confidence (40% weight in composite).",
        ),
        RequiredInput(
            name="options",
            source="OptionsFlowAgent",
            required=False,
            description="Options bias, ATM IV, and expected move (40% weight in composite).",
        ),
        RequiredInput(
            name="positioning",
            source="MarketMakerPositioningAgent",
            required=False,
            description="Dealer hedge bias (10% weight in composite).",
        ),
    ],

    output_schema="ForecastReport",

    constraints=[
        "Never recommends trade structures — that is StrategyAgent's role.",
        "Confidence is clamped to [0.30, 0.90] after all penalties.",
        "Disagreement penalty is 0.10 per unresolved cross-agent disagreement in the session.",
        "ConsensusEngine ValidationReport overrides raw weighted composite when present.",
        "10-day bias is one AgentSignal step toward neutral relative to 5-day bias.",
        "Price targets are INFERENCE — they use IV or ATR estimates, not deterministic prices.",
        "bull_case and bear_case are assembled from Phase 1 key_findings, not generated text.",
    ],

    failure_behavior=FailureBehavior(
        on_missing_inputs=(
            "Produce forecast with only the agents that did run. "
            "Missing inputs are weighted as zero contribution — the composite is rescaled."
        ),
        on_tool_failure=(
            "If aggregate_forecast_signals fails, average raw signal magnitudes directly. "
            "If estimate_weekly_move fails, use 0.5 × spot × ATR14/spot as fallback range."
        ),
        fallback_output=(
            "ForecastReport with bias_5d=INCONCLUSIVE, confidence_5d=0.40, "
            "and price_targets derived from spot with zero directional adjustment."
        ),
        min_data_required=(
            "At least one Phase 1 agent report (Technical or Options) for a non-trivial forecast. "
            "Spot price (from market_data or direct fetch) is needed for price targets."
        ),
    ),

    notes=(
        "ForecastAgent is a hard dependency of both ReportAgent and StrategyAgent. "
        "The orchestrator will not run those agents if ForecastAgent failed or was skipped."
    ),
)
