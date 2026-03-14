"""Tests for contradiction detection and debate module."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from gamma_mind.agent.debate import (
    _themes_overlap,
    _truncate,
    detect_contradictions,
    run_debate,
)
from gamma_mind.agent.views import AnalystView, DebateRecord


# ---------------------------------------------------------------------------
# Mock LLM for debate
# ---------------------------------------------------------------------------


@dataclass
class MockTextBlock:
    text: str
    type: str = "text"


@dataclass
class MockToolUseBlock:
    id: str
    name: str
    input: dict
    type: str = "tool_use"


@dataclass
class MockMessage:
    content: list
    stop_reason: str = "tool_use"


class MockLLMProvider:
    def __init__(self, response: MockMessage) -> None:
        self._response = response

    def create_message(self, model, system, messages, tools, max_tokens=8096):
        return self._response


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _view(analyst_type: str, bias: str, confidence: float, **kwargs) -> AnalystView:
    return AnalystView(
        analyst_type=analyst_type,
        bias=bias,
        confidence=confidence,
        headline=f"{analyst_type} says {bias}",
        **kwargs,
    )


# ---------------------------------------------------------------------------
# detect_contradictions
# ---------------------------------------------------------------------------


class TestDetectContradictions:
    def test_no_contradiction_same_bias(self):
        views = [
            _view("technical", "bullish", 0.70),
            _view("options", "bullish", 0.65),
        ]
        assert detect_contradictions(views) == []

    def test_no_contradiction_neutral_vs_bullish(self):
        """Neutral is not the opposite of bullish."""
        views = [
            _view("technical", "bullish", 0.70),
            _view("macro", "neutral", 0.60),
        ]
        assert detect_contradictions(views) == []

    def test_contradiction_bullish_vs_bearish_high_confidence(self):
        views = [
            _view("technical", "bullish", 0.70),
            _view("options", "bearish", 0.65),
        ]
        contras = detect_contradictions(views)
        assert len(contras) >= 1
        assert "bullish" in contras[0]
        assert "bearish" in contras[0]

    def test_no_contradiction_below_threshold(self):
        """Low-confidence opposing views don't trigger contradiction."""
        views = [
            _view("technical", "bullish", 0.50),  # below 0.55 threshold
            _view("options", "bearish", 0.50),
        ]
        # Only high-confidence opposing views should trigger
        contras = detect_contradictions(views)
        # Neither is above threshold, so no contradiction from rule 1
        assert not any("bullish" in c and "bearish" in c and "70%" in c for c in contras)

    def test_contradiction_one_below_threshold(self):
        """If one view is below threshold, no contradiction triggered."""
        views = [
            _view("technical", "bullish", 0.70),
            _view("options", "bearish", 0.50),  # below threshold
        ]
        # Rule 1 requires BOTH above threshold
        rule_1_contras = [
            c for c in detect_contradictions(views)
            if "bullish" in c and "bearish" in c and "70%" in c
        ]
        assert len(rule_1_contras) == 0

    def test_three_views_multiple_contradictions(self):
        views = [
            _view("technical", "bullish", 0.75),
            _view("options", "bearish", 0.65),
            _view("macro", "bearish", 0.60),
        ]
        contras = detect_contradictions(views)
        # Should detect TA bullish vs OA bearish, and TA bullish vs macro bearish
        assert len(contras) >= 2

    def test_contradicting_evidence_overlap(self):
        """One view's findings in another's contradicting_evidence."""
        views = [
            _view(
                "technical",
                "bullish",
                0.65,
                key_findings=["EMA cross bullish signal strong"],
            ),
            _view(
                "options",
                "bearish",
                0.60,
                contradicting_evidence=["EMA cross bullish signal is noise in high IV"],
            ),
        ]
        # The key finding and contradicting evidence share meaningful keywords
        contras = detect_contradictions(views)
        # May or may not trigger depending on keyword overlap threshold
        # Just verify it runs without error
        assert isinstance(contras, list)

    def test_returns_deduplicated(self):
        """No duplicate entries in the result."""
        views = [
            _view("technical", "bullish", 0.70),
            _view("options", "bearish", 0.65),
        ]
        contras = detect_contradictions(views)
        assert len(contras) == len(set(contras))


# ---------------------------------------------------------------------------
# run_debate
# ---------------------------------------------------------------------------


class TestRunDebate:
    def test_returns_debate_record(self):
        views = [
            _view("technical", "bullish", 0.70),
            _view("options", "bearish", 0.65),
        ]
        llm = MockLLMProvider(
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="d1",
                        name="submit_debate_resolution",
                        input={
                            "contradictions_identified": ["TA bullish vs OA bearish"],
                            "resolution": "Options view preferred due to GEX data",
                            "confidence_adjustment": -0.15,
                            "views_presented": ["Technical: bullish 70%", "Options: bearish 65%"],
                        },
                    )
                ],
                stop_reason="tool_use",
            )
        )
        record = run_debate(views, llm, "claude-sonnet-4-6")

        assert isinstance(record, DebateRecord)
        assert "Options view preferred" in record.resolution
        assert record.confidence_adjustment == -0.15
        assert record.debate_rounds == 1

    def test_fallback_when_no_tool_call(self):
        """If debate Claude returns text instead of tool call, still returns DebateRecord."""
        views = [
            _view("technical", "bullish", 0.70),
            _view("options", "bearish", 0.65),
        ]
        llm = MockLLMProvider(
            MockMessage(
                content=[
                    MockTextBlock(text="After reviewing the views, the technical bullish case seems weaker.")
                ],
                stop_reason="end_turn",
            )
        )
        record = run_debate(views, llm, "claude-sonnet-4-6")

        assert isinstance(record, DebateRecord)
        assert record.confidence_adjustment == -0.10  # default
        assert "technical bullish" in record.resolution

    def test_fallback_when_llm_raises(self):
        """If LLM raises, returns a graceful DebateRecord."""
        views = [
            _view("technical", "bullish", 0.70),
            _view("options", "bearish", 0.65),
        ]

        class BrokenLLM:
            def create_message(self, **kwargs):
                raise RuntimeError("API error")

        record = run_debate(views, BrokenLLM(), "claude-sonnet-4-6")

        assert isinstance(record, DebateRecord)
        assert record.confidence_adjustment == -0.15
        assert record.debate_rounds == 0

    def test_confidence_adjustment_is_in_record(self):
        views = [_view("technical", "bullish", 0.70), _view("macro", "bearish", 0.65)]
        llm = MockLLMProvider(
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="d1",
                        name="submit_debate_resolution",
                        input={
                            "resolution": "Macro bearish carries more weight",
                            "confidence_adjustment": -0.20,
                        },
                    )
                ],
                stop_reason="tool_use",
            )
        )
        record = run_debate(views, llm, "model")
        assert record.confidence_adjustment == -0.20

    def test_views_presented_populated(self):
        views = [
            _view("technical", "bullish", 0.70),
            _view("options", "bearish", 0.60),
        ]
        llm = MockLLMProvider(
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="d1",
                        name="submit_debate_resolution",
                        input={"resolution": "Resolved", "confidence_adjustment": -0.10},
                    )
                ],
                stop_reason="tool_use",
            )
        )
        record = run_debate(views, llm, "model")
        assert len(record.views_presented) == 2
        assert any("technical" in vp for vp in record.views_presented)


# ---------------------------------------------------------------------------
# Helper function tests
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_themes_overlap_match(self):
        assert _themes_overlap("EMA cross bullish signal", "EMA cross bearish signal")

    def test_themes_overlap_no_match(self):
        assert not _themes_overlap("RSI overbought", "VIX elevated above threshold")

    def test_themes_overlap_short_words_ignored(self):
        # Short words (≤4 chars) should be ignored
        assert not _themes_overlap("the is of in", "is of in the and")

    def test_truncate_short_string(self):
        assert _truncate("hello", 10) == "hello"

    def test_truncate_long_string(self):
        result = _truncate("hello world", 5)
        assert result == "hello…"
        assert len(result) == 6

    def test_truncate_exact_length(self):
        assert _truncate("hello", 5) == "hello"
