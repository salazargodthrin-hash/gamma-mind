"""Instruction spec for MarketDataAgent — Phase 0 data acquisition."""

from nvda_agent.multi_agent.agent_specs.schema import AgentInstructionSpec, FailureBehavior
from nvda_agent.multi_agent.schemas.base import EpistemicLabel

MARKET_DATA_AGENT_SPEC = AgentInstructionSpec(
    agent_name="MarketDataAgent",
    phase=0,
    priority=0,
    is_optional=False,
    dependencies=[],

    role=(
        "Fetches and validates all raw market data for the requested symbol — "
        "the FACT foundation that every downstream agent depends on."
    ),

    goals=[
        "Fetch at least 60 OHLCV bars (default 90-day lookback) for technical computation.",
        "Fetch the full options chain for up to 4 expirations.",
        "Retrieve the current risk-free rate (T-bill proxy).",
        "Fetch peer context (SPY, QQQ, SMH) for macro/regime assessment.",
        "Assess and score data quality across all three dimensions: OHLCV, options, rate.",
        "Derive the spot price from the most recent OHLCV close or chain's underlying price.",
    ],

    epistemic_layer=EpistemicLabel.FACT,

    allowed_tools=[
        "fetch_ohlcv",
        "fetch_options_chain",
        "fetch_risk_free_rate",
        "fetch_market_context",
        "assess_data_quality",
    ],

    required_inputs=[],  # Phase 0 — no upstream agents

    output_schema="MarketDataReport",

    constraints=[
        "Never interprets or scores data — pure fetch, validate, and package only.",
        "Signal is always INCONCLUSIVE; data agents take no directional view.",
        "OHLCV quality is 'good' (≥60 bars), 'partial' (≥30), or 'poor' (<30).",
        "Options quality is 'good' (≥20 contracts) or 'poor' otherwise.",
        "Must always return a MarketDataReport — even on complete fetch failure.",
        "Spot price is derived from last OHLCV close; falls back to chain's underlying_price.",
    ],

    failure_behavior=FailureBehavior(
        on_missing_inputs=(
            "Phase 0 has no upstream inputs. "
            "All data is fetched directly via tools."
        ),
        on_tool_failure=(
            "Continue with partial data; mark the affected quality fields as 'poor'. "
            "Empty collections ([] for bars, {} for chain) are valid — they signal data gaps."
        ),
        fallback_output=(
            "MarketDataReport with empty ohlcv_bars=[], options_chain={}, "
            "spot_price=None, and DataQualityReport.overall < 0.30."
        ),
        min_data_required=(
            "No strict minimum — an empty report is always valid. "
            "Downstream agents check quality flags before consuming this output."
        ),
    ),

    notes=(
        "peer_symbols defaults to ['SPY', 'QQQ', 'SMH']. "
        "lookback_days defaults to 90 but can be overridden on construction."
    ),
)
