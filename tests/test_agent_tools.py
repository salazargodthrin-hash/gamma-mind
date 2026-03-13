"""Tests for agent tool definitions (tools.py)."""

from __future__ import annotations

import pytest

from nvda_agent.agent.tools import (
    ANALYST_TOOL_MAP,
    COMPUTE_GEX,
    COMPUTE_MAX_PAIN,
    COMPUTE_OI_SKEW,
    COMPUTE_TECHNICAL_INDICATORS,
    COMPUTE_WALLS,
    DEBATE_TOOLS,
    FETCH_MARKET_CONTEXT,
    FETCH_OHLCV,
    FETCH_OPTIONS_CHAIN,
    FIND_PRICE_LEVELS,
    GET_ATM_IV,
    MACRO_TOOLS,
    OPTIONS_TOOLS,
    SUBMIT_DEBATE_RESOLUTION,
    SUBMIT_MACRO_ANALYSIS,
    SUBMIT_OPTIONS_ANALYSIS,
    SUBMIT_RESEARCH_NOTE,
    SUBMIT_TECHNICAL_ANALYSIS,
    SYNTHESIS_TOOLS,
    TECHNICAL_TOOLS,
)

_ALL_TOOLS = [
    FETCH_OHLCV,
    COMPUTE_TECHNICAL_INDICATORS,
    FIND_PRICE_LEVELS,
    FETCH_OPTIONS_CHAIN,
    COMPUTE_MAX_PAIN,
    COMPUTE_GEX,
    COMPUTE_WALLS,
    COMPUTE_OI_SKEW,
    GET_ATM_IV,
    FETCH_MARKET_CONTEXT,
    SUBMIT_TECHNICAL_ANALYSIS,
    SUBMIT_OPTIONS_ANALYSIS,
    SUBMIT_MACRO_ANALYSIS,
    SUBMIT_DEBATE_RESOLUTION,
    SUBMIT_RESEARCH_NOTE,
]


class TestToolSchema:
    @pytest.mark.parametrize("tool", _ALL_TOOLS)
    def test_has_required_keys(self, tool):
        assert "name" in tool, f"Tool missing 'name': {tool}"
        assert "description" in tool, f"Tool missing 'description': {tool}"
        assert "input_schema" in tool, f"Tool missing 'input_schema': {tool}"

    @pytest.mark.parametrize("tool", _ALL_TOOLS)
    def test_name_is_string(self, tool):
        assert isinstance(tool["name"], str)
        assert len(tool["name"]) > 0

    @pytest.mark.parametrize("tool", _ALL_TOOLS)
    def test_description_is_string(self, tool):
        assert isinstance(tool["description"], str)
        assert len(tool["description"]) > 10  # not empty

    @pytest.mark.parametrize("tool", _ALL_TOOLS)
    def test_input_schema_is_object_type(self, tool):
        schema = tool["input_schema"]
        assert isinstance(schema, dict)
        assert schema.get("type") == "object"
        assert "properties" in schema

    def test_all_tool_names_unique(self):
        names = [t["name"] for t in _ALL_TOOLS]
        assert len(names) == len(set(names)), "Duplicate tool names found"


class TestSubmitTools:
    def test_submit_technical_has_bias_confidence_headline(self):
        props = SUBMIT_TECHNICAL_ANALYSIS["input_schema"]["properties"]
        assert "bias" in props
        assert "confidence" in props
        assert "headline" in props

    def test_submit_technical_bias_has_enum(self):
        props = SUBMIT_TECHNICAL_ANALYSIS["input_schema"]["properties"]
        assert "enum" in props["bias"]
        assert set(props["bias"]["enum"]) == {"bullish", "bearish", "neutral"}

    def test_submit_options_has_same_core_fields(self):
        props = SUBMIT_OPTIONS_ANALYSIS["input_schema"]["properties"]
        assert "bias" in props
        assert "confidence" in props
        assert "price_target" in props

    def test_submit_macro_has_required(self):
        required = SUBMIT_MACRO_ANALYSIS["input_schema"].get("required", [])
        assert "bias" in required
        assert "confidence" in required

    def test_submit_debate_has_resolution(self):
        props = SUBMIT_DEBATE_RESOLUTION["input_schema"]["properties"]
        assert "resolution" in props
        assert "confidence_adjustment" in props

    def test_submit_research_note_uncertainty_enum(self):
        props = SUBMIT_RESEARCH_NOTE["input_schema"]["properties"]
        assert "uncertainty_level" in props
        levels = set(props["uncertainty_level"]["enum"])
        assert levels == {"LOW", "MODERATE", "HIGH", "VERY_HIGH"}

    def test_submit_research_note_required(self):
        required = SUBMIT_RESEARCH_NOTE["input_schema"].get("required", [])
        assert "consensus_bias" in required
        assert "confidence" in required
        assert "synthesis_narrative" in required
        assert "executive_summary" in required


class TestToolSets:
    def test_technical_tools_contains_submit(self):
        names = [t["name"] for t in TECHNICAL_TOOLS]
        assert "submit_technical_analysis" in names

    def test_options_tools_contains_submit(self):
        names = [t["name"] for t in OPTIONS_TOOLS]
        assert "submit_options_analysis" in names

    def test_macro_tools_contains_submit(self):
        names = [t["name"] for t in MACRO_TOOLS]
        assert "submit_macro_analysis" in names

    def test_debate_tools_contains_submit(self):
        names = [t["name"] for t in DEBATE_TOOLS]
        assert "submit_debate_resolution" in names

    def test_synthesis_tools_contains_submit(self):
        names = [t["name"] for t in SYNTHESIS_TOOLS]
        assert "submit_research_note" in names

    def test_analyst_tool_map_has_all_types(self):
        assert "technical" in ANALYST_TOOL_MAP
        assert "options" in ANALYST_TOOL_MAP
        assert "macro" in ANALYST_TOOL_MAP

    def test_analyst_tool_map_values_are_tuples(self):
        for key, value in ANALYST_TOOL_MAP.items():
            assert isinstance(value, tuple), f"{key} value is not a tuple"
            tools, submit_name = value
            assert isinstance(tools, list)
            assert isinstance(submit_name, str)
            assert submit_name.startswith("submit_")

    def test_options_tools_covers_key_tools(self):
        names = {t["name"] for t in OPTIONS_TOOLS}
        assert "fetch_options_chain" in names
        assert "compute_gex" in names
        assert "compute_walls" in names
        assert "get_atm_iv" in names

    def test_technical_tools_covers_key_tools(self):
        names = {t["name"] for t in TECHNICAL_TOOLS}
        assert "compute_technical_indicators" in names
        assert "find_price_levels" in names
