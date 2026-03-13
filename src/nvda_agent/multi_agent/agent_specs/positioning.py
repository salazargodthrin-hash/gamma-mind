"""Instruction spec for MarketMakerPositioningAgent — Phase 1 dealer dynamics."""

from nvda_agent.multi_agent.agent_specs.schema import (
    AgentInstructionSpec,
    FailureBehavior,
    RequiredInput,
)
from nvda_agent.multi_agent.schemas.base import EpistemicLabel

POSITIONING_AGENT_SPEC = AgentInstructionSpec(
    agent_name="MarketMakerPositioningAgent",
    phase=1,
    priority=2,
    is_optional=True,
    dependencies=["MarketDataAgent", "OptionsFlowAgent"],

    role=(
        "Infers market maker (dealer) delta-hedging dynamics from GEX and options wall data, "
        "modelling the stabilising or amplifying force dealers exert on price movement."
    ),

    goals=[
        "Determine the current gamma regime: positive_gamma, negative_gamma, near_flip, or unavailable.",
        "Infer the dealer's delta-hedge bias direction and its directional market impact.",
        "Estimate the probability of a gamma squeeze event (0–1).",
        "Estimate the pinning probability near max pain and key GEX strikes (0–1).",
        "Compute expected move amplification (>1 = amplified, <1 = dampened, 1 = neutral).",
        "Estimate regime transition risk — probability price crosses the gamma flip this week.",
        "List key strikes: gamma flip level, largest call wall, largest put wall.",
    ],

    epistemic_layer=EpistemicLabel.INFERENCE,

    allowed_tools=[
        "compute_gex",
        "compute_walls",
        "get_atm_iv",
        "compute_positioning_metrics",
        "fetch_options_chain",  # fallback when market_data.options_chain is empty
    ],

    required_inputs=[
        RequiredInput(
            name="market_data",
            source="MarketDataAgent",
            required=False,
            description="Options chain and spot price. Fetched directly if absent.",
        ),
        RequiredInput(
            name="options_report",
            source="OptionsFlowAgent",
            required=False,
            description=(
                "OptionsSnapshot provides max_pain and gamma_flip for positioning model. "
                "Positioning proceeds without it but with reduced evidence weight."
            ),
        ),
    ],

    output_schema="MMPositioningReport",

    constraints=[
        "Models DEALER hedging dynamics only — never retail or institutional sentiment.",
        "dealer_spot_hedge_bias is the direction dealers hedge (OPPOSITE to amplified market move).",
        "Never recommends trade structures.",
        "GEX unavailability lowers data_quality to 0.30 but does not prevent output.",
        "Is optional — orchestrator skips this agent when NO_OPTIONS_DATA gap is detected.",
        "Signal is the dealer_spot_hedge_bias, NOT a directional trade call.",
    ],

    failure_behavior=FailureBehavior(
        on_missing_inputs=(
            "If market_data or options_chain is absent, attempt direct fetch_options_chain. "
            "If that also fails, proceed with empty chain — all metrics will be 'unavailable'."
        ),
        on_tool_failure=(
            "Return PositioningModel with gamma_regime='unavailable', "
            "squeeze_risk=0, pinning_probability=0, and amplification=1.0."
        ),
        fallback_output=(
            "MMPositioningReport with gamma_regime='unavailable', "
            "confidence ~0.30, and an explanatory reasoning bullet."
        ),
        min_data_required=(
            "Options chain with at least one expiration. "
            "Full GEX requires gamma-enriched contracts; "
            "partial GEX (strike-level only) is accepted with reduced confidence."
        ),
    ),

    notes=(
        "This agent is a Phase 1 dependency of ForecastAgent (10% weight). "
        "It is included in all focus modes that use options data. "
        "Skipped automatically in TECHNICAL_ONLY focus mode."
    ),
)
