"""Tests for the agent_specs package: schema, per-agent specs, system prompt rendering,
registry functions, and BaseAgent integration.

All tests are fully offline — no providers, no network, no yfinance.
"""

from __future__ import annotations

import pytest

from nvda_agent.multi_agent.agent_specs import (
    AGENT_SPECS,
    AGENT_SPECS_ORDERED,
    get_spec,
    get_system_prompt,
)
from nvda_agent.multi_agent.agent_specs.schema import (
    AgentInstructionSpec,
    FailureBehavior,
    RequiredInput,
)
from nvda_agent.multi_agent.schemas.base import EpistemicLabel


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALL_AGENT_NAMES = [
    "MarketDataAgent",
    "TechnicalAnalysisAgent",
    "OptionsFlowAgent",
    "MarketMakerPositioningAgent",
    "ForecastAgent",
    "StrategyAgent",
    "RiskAgent",
    "ReportAgent",
]

# Agents that make no tool calls (logic is driven by upstream inputs)
NO_TOOL_AGENTS = {"StrategyAgent", "RiskAgent", "ReportAgent"}

# Agents that are optional in the pipeline
OPTIONAL_AGENTS = {"MarketMakerPositioningAgent", "StrategyAgent", "RiskAgent"}

# Agents whose primary epistemic layer is RECOMMENDATION
RECOMMENDATION_AGENTS = {"StrategyAgent"}

# Agents whose primary epistemic layer is FACT
FACT_AGENTS = {"MarketDataAgent", "ReportAgent"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_minimal_spec() -> AgentInstructionSpec:
    return AgentInstructionSpec(
        agent_name="TestAgent",
        phase=99,
        priority=99,
        role="Test role.",
        goals=["Do something."],
        epistemic_layer=EpistemicLabel.INFERENCE,
        output_schema="TestReport",
        constraints=["Never do bad things."],
        failure_behavior=FailureBehavior(
            on_missing_inputs="Skip.",
            on_tool_failure="Log and continue.",
            fallback_output="TestReport with defaults.",
            min_data_required="At least one row.",
        ),
    )


# ===========================================================================
# TestSchemaModels — Pydantic round-trips
# ===========================================================================


class TestSchemaModels:
    def test_required_input_roundtrip(self):
        ri = RequiredInput(
            name="market_data",
            source="MarketDataAgent",
            required=True,
            description="OHLCV bars and chain.",
        )
        restored = RequiredInput.model_validate_json(ri.model_dump_json())
        assert restored == ri

    def test_failure_behavior_roundtrip(self):
        fb = FailureBehavior(
            on_missing_inputs="Fetch directly.",
            on_tool_failure="Skip metric.",
            fallback_output="Empty report.",
            min_data_required="1 bar.",
        )
        restored = FailureBehavior.model_validate_json(fb.model_dump_json())
        assert restored == fb

    def test_agent_instruction_spec_roundtrip(self):
        spec = _make_minimal_spec()
        json_str = spec.model_dump_json()
        restored = AgentInstructionSpec.model_validate_json(json_str)
        assert restored.agent_name == spec.agent_name
        assert restored.goals == spec.goals
        assert restored.constraints == spec.constraints

    def test_spec_with_required_inputs_roundtrip(self):
        spec = _make_minimal_spec()
        spec.required_inputs = [
            RequiredInput(name="foo", source="FooAgent", required=True, description="foo input"),
        ]
        spec.allowed_tools = ["compute_foo"]
        restored = AgentInstructionSpec.model_validate_json(spec.model_dump_json())
        assert len(restored.required_inputs) == 1
        assert restored.required_inputs[0].name == "foo"
        assert restored.allowed_tools == ["compute_foo"]

    def test_spec_optional_fields_default(self):
        spec = _make_minimal_spec()
        assert spec.is_optional is False
        assert spec.dependencies == []
        assert spec.allowed_tools == []
        assert spec.required_inputs == []
        assert spec.notes is None


# ===========================================================================
# TestAllSpecsDefined — all 8 agents registered
# ===========================================================================


class TestAllSpecsDefined:
    def test_all_8_agents_in_registry(self):
        for name in ALL_AGENT_NAMES:
            assert name in AGENT_SPECS, f"{name} missing from AGENT_SPECS"

    def test_registry_has_exactly_8_entries(self):
        assert len(AGENT_SPECS) == 8

    def test_ordered_list_has_8_entries(self):
        assert len(AGENT_SPECS_ORDERED) == 8

    def test_each_spec_has_non_empty_role(self):
        for name, spec in AGENT_SPECS.items():
            assert spec.role.strip(), f"{name}: role is empty"

    def test_each_spec_has_at_least_3_goals(self):
        for name, spec in AGENT_SPECS.items():
            assert len(spec.goals) >= 3, f"{name}: fewer than 3 goals ({len(spec.goals)})"

    def test_each_spec_has_at_least_3_constraints(self):
        for name, spec in AGENT_SPECS.items():
            assert len(spec.constraints) >= 3, f"{name}: fewer than 3 constraints"

    def test_each_spec_has_failure_behavior(self):
        for name, spec in AGENT_SPECS.items():
            fb = spec.failure_behavior
            assert fb.on_missing_inputs.strip(), f"{name}: on_missing_inputs empty"
            assert fb.on_tool_failure.strip(), f"{name}: on_tool_failure empty"
            assert fb.fallback_output.strip(), f"{name}: fallback_output empty"
            assert fb.min_data_required.strip(), f"{name}: min_data_required empty"

    def test_each_spec_agent_name_matches_key(self):
        for key, spec in AGENT_SPECS.items():
            assert spec.agent_name == key, f"Key {key!r} != spec.agent_name {spec.agent_name!r}"

    def test_each_spec_has_valid_output_schema(self):
        for name, spec in AGENT_SPECS.items():
            assert spec.output_schema.endswith("Report"), (
                f"{name}: output_schema {spec.output_schema!r} should end with 'Report'"
            )


# ===========================================================================
# TestSpecContents — per-agent correctness
# ===========================================================================


class TestSpecContents:
    def test_market_data_agent_no_required_inputs(self):
        spec = AGENT_SPECS["MarketDataAgent"]
        assert spec.required_inputs == [], "MarketDataAgent should have no required inputs (phase 0)"

    def test_market_data_agent_is_fact_layer(self):
        assert AGENT_SPECS["MarketDataAgent"].epistemic_layer == EpistemicLabel.FACT

    def test_technical_agent_only_ohlcv_tools(self):
        """TechnicalAnalysisAgent must not list any options-only tools."""
        options_tools = {"compute_max_pain", "compute_gex", "compute_walls",
                         "compute_oi_skew", "get_atm_iv", "score_options_signals"}
        spec = AGENT_SPECS["TechnicalAnalysisAgent"]
        overlap = set(spec.allowed_tools) & options_tools
        assert not overlap, f"TechnicalAnalysisAgent uses options tools: {overlap}"

    def test_options_agent_no_ohlcv_tools(self):
        """OptionsFlowAgent must not list OHLCV-specific analytics tools."""
        ohlcv_tools = {
            "compute_technical_indicators", "find_price_levels",
            "classify_market_regime", "score_technical_signals",
        }
        spec = AGENT_SPECS["OptionsFlowAgent"]
        overlap = set(spec.allowed_tools) & ohlcv_tools
        assert not overlap, f"OptionsFlowAgent uses OHLCV tools: {overlap}"

    def test_no_tool_agents_have_empty_allowed_tools(self):
        for name in NO_TOOL_AGENTS:
            spec = AGENT_SPECS[name]
            assert spec.allowed_tools == [], f"{name} should have no allowed_tools"

    def test_optional_agents_marked_correctly(self):
        for name in OPTIONAL_AGENTS:
            assert AGENT_SPECS[name].is_optional is True, f"{name} should be is_optional=True"

    def test_mandatory_agents_not_optional(self):
        mandatory = set(ALL_AGENT_NAMES) - OPTIONAL_AGENTS
        for name in mandatory:
            assert AGENT_SPECS[name].is_optional is False, f"{name} should be is_optional=False"

    def test_recommendation_agents_labeled_correctly(self):
        for name in RECOMMENDATION_AGENTS:
            assert AGENT_SPECS[name].epistemic_layer == EpistemicLabel.RECOMMENDATION

    def test_fact_agents_labeled_correctly(self):
        for name in FACT_AGENTS:
            assert AGENT_SPECS[name].epistemic_layer == EpistemicLabel.FACT

    def test_inference_agents_labeled(self):
        inference_agents = {
            "TechnicalAnalysisAgent", "OptionsFlowAgent",
            "MarketMakerPositioningAgent", "ForecastAgent", "RiskAgent",
        }
        for name in inference_agents:
            assert AGENT_SPECS[name].epistemic_layer == EpistemicLabel.INFERENCE

    def test_priority_ordering_respects_phases(self):
        """Lower phase should imply lower or equal priority value."""
        for spec in AGENT_SPECS_ORDERED:
            # phase 0 → priority 0, phase 1 → 1-2, phase 2 → 3, etc.
            assert spec.priority >= spec.phase, (
                f"{spec.agent_name}: priority {spec.priority} < phase {spec.phase}"
            )

    def test_forecast_agent_has_4_inputs(self):
        inputs = AGENT_SPECS["ForecastAgent"].required_inputs
        assert len(inputs) == 4

    def test_strategy_agent_forecast_is_required_input(self):
        inputs = AGENT_SPECS["StrategyAgent"].required_inputs
        hard = [i for i in inputs if i.required]
        assert any(i.name == "forecast" for i in hard), (
            "StrategyAgent must list 'forecast' as a required input"
        )

    def test_risk_agent_checks_all_upstream_agents(self):
        sources = {i.source for i in AGENT_SPECS["RiskAgent"].required_inputs}
        expected = {
            "MarketDataAgent", "TechnicalAnalysisAgent", "OptionsFlowAgent",
            "MarketMakerPositioningAgent", "ForecastAgent", "StrategyAgent",
        }
        assert expected.issubset(sources), f"RiskAgent missing sources: {expected - sources}"

    def test_market_data_agent_has_5_tools(self):
        spec = AGENT_SPECS["MarketDataAgent"]
        assert len(spec.allowed_tools) == 5

    def test_constraints_are_non_empty_strings(self):
        for name, spec in AGENT_SPECS.items():
            for c in spec.constraints:
                assert isinstance(c, str) and c.strip(), (
                    f"{name}: empty constraint string found"
                )

    def test_goals_are_non_empty_strings(self):
        for name, spec in AGENT_SPECS.items():
            for g in spec.goals:
                assert isinstance(g, str) and g.strip(), (
                    f"{name}: empty goal string found"
                )


# ===========================================================================
# TestSystemPromptRendering
# ===========================================================================


class TestSystemPromptRendering:
    def test_to_system_prompt_returns_string(self):
        spec = get_spec("TechnicalAnalysisAgent")
        assert spec is not None
        result = spec.to_system_prompt()
        assert isinstance(result, str)
        assert len(result) > 100

    def test_to_system_prompt_contains_role(self):
        spec = get_spec("TechnicalAnalysisAgent")
        prompt = spec.to_system_prompt()
        assert "OHLCV" in prompt or "indicator" in prompt.lower()

    def test_to_system_prompt_contains_goals_section(self):
        for name in ALL_AGENT_NAMES:
            prompt = get_spec(name).to_system_prompt()
            assert "GOALS" in prompt, f"{name}: GOALS section missing"
            assert "1." in prompt, f"{name}: goal numbering missing"

    def test_to_system_prompt_contains_constraints_section(self):
        for name in ALL_AGENT_NAMES:
            prompt = get_spec(name).to_system_prompt()
            assert "CONSTRAINTS" in prompt, f"{name}: CONSTRAINTS section missing"

    def test_to_system_prompt_contains_failure_behavior_section(self):
        for name in ALL_AGENT_NAMES:
            prompt = get_spec(name).to_system_prompt()
            assert "FAILURE BEHAVIOR" in prompt, f"{name}: FAILURE BEHAVIOR section missing"

    def test_to_system_prompt_contains_tools_section(self):
        for name in ALL_AGENT_NAMES:
            prompt = get_spec(name).to_system_prompt()
            assert "ALLOWED TOOLS" in prompt, f"{name}: ALLOWED TOOLS section missing"

    def test_to_system_prompt_with_symbol_embeds_ticker(self):
        prompt = get_spec("ForecastAgent").to_system_prompt(symbol="NVDA")
        assert "NVDA" in prompt

    def test_to_system_prompt_without_symbol_no_ticker(self):
        prompt = get_spec("ForecastAgent").to_system_prompt()
        # Generic prompt should not contain a symbol placeholder artefact
        assert "CURRENT SYMBOL" not in prompt

    def test_no_tool_agents_show_no_tools_message(self):
        for name in NO_TOOL_AGENTS:
            prompt = get_spec(name).to_system_prompt()
            assert "No tool calls" in prompt or "No tools" in prompt.lower() or "operates on upstream" in prompt

    def test_market_data_agent_shows_no_inputs_message(self):
        prompt = get_spec("MarketDataAgent").to_system_prompt()
        assert "Phase 0" in prompt or "no upstream" in prompt.lower()

    def test_epistemic_layer_appears_in_prompt(self):
        for name in ALL_AGENT_NAMES:
            spec = get_spec(name)
            prompt = spec.to_system_prompt()
            assert spec.epistemic_layer.value.upper() in prompt, (
                f"{name}: epistemic layer label missing from prompt"
            )

    def test_output_schema_appears_in_prompt(self):
        for name in ALL_AGENT_NAMES:
            spec = get_spec(name)
            prompt = spec.to_system_prompt()
            assert spec.output_schema in prompt, (
                f"{name}: output_schema {spec.output_schema!r} not in prompt"
            )


# ===========================================================================
# TestRegistryFunctions
# ===========================================================================


class TestRegistryFunctions:
    def test_get_spec_returns_correct_type(self):
        spec = get_spec("MarketDataAgent")
        assert isinstance(spec, AgentInstructionSpec)

    def test_get_spec_returns_correct_spec(self):
        spec = get_spec("RiskAgent")
        assert spec is not None
        assert spec.agent_name == "RiskAgent"

    def test_get_spec_unknown_returns_none(self):
        assert get_spec("NonExistentAgent") is None

    def test_get_system_prompt_returns_string(self):
        result = get_system_prompt("OptionsFlowAgent", symbol="NVDA")
        assert isinstance(result, str)
        assert "NVDA" in result

    def test_get_system_prompt_unknown_returns_none(self):
        assert get_system_prompt("DoesNotExist") is None

    def test_get_system_prompt_without_symbol(self):
        result = get_system_prompt("ReportAgent")
        assert isinstance(result, str)
        assert len(result) > 200


# ===========================================================================
# TestBaseAgentIntegration
# ===========================================================================


class TestBaseAgentIntegration:
    def _make_agent(self, agent_name: str):
        """Construct an agent with a minimal fake registry."""
        from nvda_agent.multi_agent.tools.base import ToolRegistry

        registry = ToolRegistry()

        if agent_name == "TechnicalAnalysisAgent":
            from nvda_agent.multi_agent.agents.technical import TechnicalAnalysisAgent
            return TechnicalAnalysisAgent(registry)
        elif agent_name == "OptionsFlowAgent":
            from nvda_agent.multi_agent.agents.options import OptionsFlowAgent
            return OptionsFlowAgent(registry)
        elif agent_name == "MarketDataAgent":
            from nvda_agent.multi_agent.agents.market_data import MarketDataAgent
            return MarketDataAgent(registry)
        elif agent_name == "ForecastAgent":
            from nvda_agent.multi_agent.agents.forecast import ForecastAgent
            return ForecastAgent(registry)
        elif agent_name == "RiskAgent":
            from nvda_agent.multi_agent.agents.risk import RiskAgent
            return RiskAgent(registry)
        elif agent_name == "StrategyAgent":
            from nvda_agent.multi_agent.agents.strategy import StrategyAgent
            return StrategyAgent(registry)
        elif agent_name == "ReportAgent":
            from nvda_agent.multi_agent.agents.report import ReportAgent
            return ReportAgent(registry)
        elif agent_name == "MarketMakerPositioningAgent":
            from nvda_agent.multi_agent.agents.positioning import MarketMakerPositioningAgent
            return MarketMakerPositioningAgent(registry)
        raise ValueError(f"Unknown agent: {agent_name}")

    @pytest.mark.parametrize("agent_name", ALL_AGENT_NAMES)
    def test_agent_spec_property_returns_correct_spec(self, agent_name):
        agent = self._make_agent(agent_name)
        spec = agent.spec
        assert spec is not None, f"{agent_name}.spec returned None"
        assert isinstance(spec, AgentInstructionSpec)
        assert spec.agent_name == agent_name

    @pytest.mark.parametrize("agent_name", ALL_AGENT_NAMES)
    def test_agent_system_prompt_returns_string(self, agent_name):
        agent = self._make_agent(agent_name)
        prompt = agent.system_prompt(symbol="NVDA")
        assert isinstance(prompt, str)
        assert len(prompt) > 50

    def test_agent_system_prompt_embeds_symbol(self):
        from nvda_agent.multi_agent.tools.base import ToolRegistry
        from nvda_agent.multi_agent.agents.technical import TechnicalAnalysisAgent

        agent = TechnicalAnalysisAgent(ToolRegistry())
        prompt = agent.system_prompt(symbol="TSLA")
        assert "TSLA" in prompt

    def test_agent_system_prompt_without_symbol(self):
        from nvda_agent.multi_agent.tools.base import ToolRegistry
        from nvda_agent.multi_agent.agents.forecast import ForecastAgent

        agent = ForecastAgent(ToolRegistry())
        prompt = agent.system_prompt()
        assert isinstance(prompt, str)
        assert "ForecastAgent" in prompt
