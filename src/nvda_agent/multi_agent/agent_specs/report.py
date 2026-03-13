"""Instruction spec for ReportAgent — Phase 4 analyst memo compilation."""

from nvda_agent.multi_agent.agent_specs.schema import (
    AgentInstructionSpec,
    FailureBehavior,
    RequiredInput,
)
from nvda_agent.multi_agent.schemas.base import EpistemicLabel

REPORT_AGENT_SPEC = AgentInstructionSpec(
    agent_name="ReportAgent",
    phase=4,
    priority=5,
    is_optional=False,
    dependencies=["ForecastAgent"],

    role=(
        "Compiles all specialist agent outputs into a 13-section structured analyst decision memo "
        "with epistemic labels, disagreement summary, and a mandatory NOT FINANCIAL ADVICE disclaimer."
    ),

    goals=[
        "Build the memo header: symbol, date, horizon, consensus signal and confidence.",
        "Compile Section I (Objective): purpose, agents run, failures, disagreement count.",
        "Compile Section II (Market Facts): FACT table with spot, expected range, data quality, rate.",
        "Compile Section III (Technical Findings): indicator table with EMA, RSI, MACD, ATR, VWAP reads.",
        "Compile Section IV (Options Structure): FACT table with max pain, walls, IV, GEX, gamma flip.",
        "Compile Section V (MM/Gamma): INFERENCE summary of dealer regime and hedging dynamics.",
        "Compile Section VI (Competing Scenarios): probability-weighted scenario table from RiskAgent.",
        "Compile Section VII (Base/Alt Case): bull and bear narrative from ForecastAgent.",
        "Compile Section VIII (Friday Range): price targets and confidence intervals.",
        "Compile Section IX (Directional Forecast): 5d/10d bias and confidence table.",
        "Compile Section X (Trade Ideas): strategy candidates with legs, metrics, and NFMA disclaimer.",
        "Compile Section XI (Risk Controls): risk flags table and position sizing recommendation.",
        "Compile Section XII (Invalidation Conditions): bull/bear invalidation price levels.",
        "Compile Section XIII (Uncertainty Notes): disagreements, penalties, validation summary.",
        "Produce a single FinalReport even when most agents did not run.",
    ],

    epistemic_layer=EpistemicLabel.FACT,

    allowed_tools=[],  # No tool calls — compilation only

    required_inputs=[
        RequiredInput(
            name="market_data",
            source="MarketDataAgent",
            required=False,
            description="Spot price, data quality, and risk-free rate for Sections II and XI.",
        ),
        RequiredInput(
            name="technical",
            source="TechnicalAnalysisAgent",
            required=False,
            description="Indicator readings and interpretation for Section III.",
        ),
        RequiredInput(
            name="options",
            source="OptionsFlowAgent",
            required=False,
            description="Options snapshot metrics for Section IV.",
        ),
        RequiredInput(
            name="positioning",
            source="MarketMakerPositioningAgent",
            required=False,
            description="Dealer positioning model for Section V.",
        ),
        RequiredInput(
            name="forecast",
            source="ForecastAgent",
            required=True,
            description=(
                "Consensus signal, confidence, price targets, and narratives. "
                "Hard dependency — memo header and Sections VII–IX require this."
            ),
        ),
        RequiredInput(
            name="strategy",
            source="StrategyAgent",
            required=False,
            description="Strategy candidates for Section X.",
        ),
        RequiredInput(
            name="risk",
            source="RiskAgent",
            required=False,
            description="Risk flags and scenarios for Sections VI and XI.",
        ),
    ],

    output_schema="FinalReport",

    constraints=[
        "Never produces new signals or analysis — compilation and formatting only.",
        "Never overrides other agents' epistemic labels in the report.",
        "All RECOMMENDATION sections (Section X) must carry the NOT FINANCIAL ADVICE disclaimer.",
        "Must produce a FinalReport even when most agents failed — sections degrade to placeholders.",
        "ForecastReport is a hard dependency (orchestrator enforces this via _HARD_DEP_AGENTS).",
        "Section epistemic labels are set to the source agent's layer, not to FACT.",
    ],

    failure_behavior=FailureBehavior(
        on_missing_inputs=(
            "Render each missing section with an italicised '_data unavailable_' placeholder. "
            "The memo remains structurally complete regardless of which agents ran."
        ),
        on_tool_failure=(
            "Not applicable — this agent makes no tool calls."
        ),
        fallback_output=(
            "FinalReport with full_markdown containing all 13 section headers "
            "and placeholder content, plus the META disclaimer."
        ),
        min_data_required=(
            "ForecastReport is the only hard requirement for a non-trivial memo. "
            "All other sections degrade gracefully to placeholder text."
        ),
    ),

    notes=(
        "The orchestrator enforces ForecastAgent as a hard dependency: "
        "ReportAgent is not invoked if ForecastAgent failed or was skipped. "
        "Section XIII surfaces the ConsensusEngine ValidationReport when present on the session."
    ),
)
