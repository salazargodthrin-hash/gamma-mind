"""Instruction spec for OptionsFlowAgent — Phase 1 options analytics."""

from gamma_mind.multi_agent.agent_specs.schema import (
    AgentInstructionSpec,
    FailureBehavior,
    RequiredInput,
)
from gamma_mind.multi_agent.schemas.base import EpistemicLabel

OPTIONS_AGENT_SPEC = AgentInstructionSpec(
    agent_name="OptionsFlowAgent",
    phase=1,
    priority=1,
    is_optional=False,
    dependencies=["MarketDataAgent"],

    role=(
        "Computes options chain analytics (max pain, GEX, walls, IV) "
        "and interprets market-maker positioning signals embedded in the options market structure."
    ),

    goals=[
        "Compute max pain strike from open interest across all expirations.",
        "Compute gamma exposure (GEX) and identify the gamma flip level.",
        "Identify the call wall and put wall (highest net OI concentration per side).",
        "Compute ATM implied volatility and derive the weekly expected move.",
        "Compute the put/call OI ratio and classify OI skew (call_heavy / put_heavy / balanced).",
        "Score all metrics into a composite directional bias with signal agreement.",
        "Label the IV environment: 'low' (IV<0.25), 'normal' (0.25–0.45), 'high' (>0.45).",
    ],

    epistemic_layer=EpistemicLabel.INFERENCE,

    allowed_tools=[
        "compute_max_pain",
        "compute_gex",
        "compute_walls",
        "compute_oi_skew",
        "get_atm_iv",
        "score_options_signals",
        "fetch_options_chain",      # fallback when market_data.options_chain is empty
        "fetch_risk_free_rate",     # fallback when market_data.risk_free_rate is absent
    ],

    required_inputs=[
        RequiredInput(
            name="market_data",
            source="MarketDataAgent",
            required=False,
            description=(
                "Options chain dict and risk-free rate. "
                "If absent or chain is empty, agent fetches both directly via tools."
            ),
        ),
    ],

    output_schema="OptionsFlowReport",

    constraints=[
        "Only uses the options chain and risk-free rate — never touches OHLCV bars.",
        "Never recommends trade structures (that is StrategyAgent's role).",
        "Returns INCONCLUSIVE signal when the options chain is unavailable or empty.",
        "IV environment thresholds: low=IV<0.25, normal=0.25≤IV≤0.45, high=IV>0.45.",
        "OI skew interpretation must be one of: 'call_heavy', 'put_heavy', 'balanced'.",
        "gamma_regime must be one of: 'positive_gamma', 'negative_gamma', 'near_flip', 'unavailable'.",
    ],

    failure_behavior=FailureBehavior(
        on_missing_inputs=(
            "If market_data is absent or options_chain is empty, "
            "call 'fetch_options_chain' and 'fetch_risk_free_rate' directly. "
            "If the direct fetch also fails, return the unavailable fallback."
        ),
        on_tool_failure=(
            "Skip the failing metric; record it as a gap in the AgentPlan. "
            "Proceed with available metrics — partial OptionsSnapshot is valid."
        ),
        fallback_output=(
            "OptionsFlowReport with signal=INCONCLUSIVE, "
            "confidence=ConfidenceScore.unavailable(), "
            "and key_findings=['Options chain data unavailable']."
        ),
        min_data_required=(
            "Non-empty options chain with at least one expiration. "
            "GEX computation additionally requires contracts with gamma values "
            "(chain must be enriched with greeks)."
        ),
    ),

    notes=(
        "GEX requires greeks-enriched contracts (iv, delta, gamma populated). "
        "The yfinance provider does not supply gamma; GEX will be 'unavailable' "
        "unless a paid provider is configured."
    ),
)
