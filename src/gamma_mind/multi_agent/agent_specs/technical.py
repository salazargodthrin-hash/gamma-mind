"""Instruction spec for TechnicalAnalysisAgent — Phase 1 OHLCV analysis."""

from gamma_mind.multi_agent.agent_specs.schema import (
    AgentInstructionSpec,
    FailureBehavior,
    RequiredInput,
)
from gamma_mind.multi_agent.schemas.base import EpistemicLabel

TECHNICAL_AGENT_SPEC = AgentInstructionSpec(
    agent_name="TechnicalAnalysisAgent",
    phase=1,
    priority=1,
    is_optional=False,
    dependencies=["MarketDataAgent"],

    role=(
        "Computes technical indicators from OHLCV bars and derives a composite directional bias "
        "(FACT layer: raw indicator values → INFERENCE layer: scored interpretation)."
    ),

    goals=[
        "Compute EMA (9, 21, 50, 200), RSI14, MACD histogram, Bollinger Bands, ATR14, VWAP, and Stochastic.",
        "Identify key support and resistance levels and the daily pivot.",
        "Classify the current market regime (trending / ranging / transitional).",
        "Score all indicators into a composite bias with per-indicator contributions and signal agreement.",
        "Cap confidence at 0.55 and request RiskAgent review when EMA trend and MACD disagree.",
        "Return INCONCLUSIVE with unavailable confidence when fewer than 20 bars are available.",
    ],

    epistemic_layer=EpistemicLabel.INFERENCE,

    allowed_tools=[
        "compute_technical_indicators",
        "find_price_levels",
        "classify_market_regime",
        "score_technical_signals",
        "fetch_ohlcv",  # fallback when market_data.ohlcv_bars is empty
    ],

    required_inputs=[
        RequiredInput(
            name="market_data",
            source="MarketDataAgent",
            required=False,
            description=(
                "OHLCV bars (≥20 required for any computation; ≥60 recommended for EMA200). "
                "If absent, agent falls back to a direct fetch_ohlcv tool call."
            ),
        ),
    ],

    output_schema="TechnicalReport",

    constraints=[
        "Only uses OHLCV price/volume data — never touches the options chain.",
        "Never recommends trade structures (that is StrategyAgent's role).",
        "Confidence is capped at 0.55 when EMA trend and MACD histogram disagree.",
        "Minimum bar threshold is 20; fewer returns INCONCLUSIVE immediately.",
        "Signal (bias) is derived solely from indicator scoring — never from operator hints.",
        "market_regime is read-only context; it does not override indicator scores.",
    ],

    failure_behavior=FailureBehavior(
        on_missing_inputs=(
            "If market_data is absent or has empty ohlcv_bars, "
            "call the 'fetch_ohlcv' tool directly with lookback_days=90."
        ),
        on_tool_failure=(
            "If compute_technical_indicators fails, proceed with whichever individual indicators "
            "are available. Mark unavailable ones as gaps in the AgentPlan."
        ),
        fallback_output=(
            "TechnicalReport with signal=INCONCLUSIVE, "
            "confidence=ConfidenceScore.unavailable(), and key_findings=['Insufficient OHLCV data']."
        ),
        min_data_required=(
            "Minimum 20 OHLCV bars to compute any indicator. "
            "EMA200 requires ≥200 bars; it is None if unavailable."
        ),
    ),

    notes=(
        "TechnicalSignalSet fields are all Optional[float] — downstream agents must "
        "null-check before consuming them."
    ),
)
