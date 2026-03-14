"""Tests for SpecialistAgent with a mock LLM provider."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any
from unittest.mock import MagicMock

import pytest

from gamma_mind.agent.specialist import SpecialistAgent, _fallback_view
from gamma_mind.agent.tool_runner import ToolRunner
from gamma_mind.agent.views import AnalystView
from gamma_mind.schemas import (
    OHLCVBar,
    OptionsChain,
    Timeframe,
)


# ---------------------------------------------------------------------------
# Mock LLM infrastructure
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
    model: str = "mock"


class MockLLMProvider:
    """Scripted LLM provider that returns responses in order."""

    def __init__(self, responses: list[MockMessage]) -> None:
        self._responses = iter(responses)

    def create_message(
        self,
        model: str,
        system: str,
        messages: list[dict],
        tools: list[dict],
        max_tokens: int = 8096,
    ) -> MockMessage:
        return next(self._responses)


# ---------------------------------------------------------------------------
# Mock data providers
# ---------------------------------------------------------------------------


def _make_bar(price: float = 100.0) -> OHLCVBar:
    return OHLCVBar(
        ts=datetime.now(tz=timezone.utc),
        open=price,
        high=price + 1,
        low=price - 1,
        close=price,
        volume=1_000_000,
    )


class FakeOHLCVProvider:
    def fetch_bars(self, symbol, timeframe, lookback_days=90):
        return [_make_bar(100.0 + i * 0.1) for i in range(20)]

    def fetch_context(self, symbols, lookback_days=60):
        return {s: [_make_bar()] for s in symbols}


class FakeOptionsProvider:
    def fetch_chain(self, symbol, expiration=None, max_expirations=4):
        from gamma_mind.schemas import OptionContract, OptionType, OptionsChain

        contract = OptionContract(
            strike=100.0,
            expiration=date(2025, 1, 17),
            option_type=OptionType.CALL,
            bid=1.0,
            ask=1.5,
            last=1.2,
            volume=100,
            open_interest=500,
            iv=0.40,
            underlying_price=100.0,
        )
        return OptionsChain(
            symbol=symbol,
            as_of=datetime.now(tz=timezone.utc),
            underlying_price=100.0,
            contracts=[contract],
            expirations=[date(2025, 1, 17)],
        )


class FakeRateProvider:
    def get_rate(self):
        return 0.05


def _make_tool_runner():
    return ToolRunner(FakeOHLCVProvider(), FakeOptionsProvider(), FakeRateProvider())


# ---------------------------------------------------------------------------
# Tests for _fallback_view
# ---------------------------------------------------------------------------


class TestFallbackView:
    def test_returns_analyst_view(self):
        view = _fallback_view("technical", [], reason="timeout")
        assert isinstance(view, AnalystView)
        assert view.analyst_type == "technical"
        assert view.bias == "neutral"
        assert view.confidence == 0.30
        assert "analysis_incomplete" in view.uncertainty_flags

    def test_preserves_tools_called(self):
        view = _fallback_view("options", ["fetch_options_chain", "compute_gex"], reason="err")
        assert view.tools_called == ["fetch_options_chain", "compute_gex"]


# ---------------------------------------------------------------------------
# Tests for SpecialistAgent
# ---------------------------------------------------------------------------


class TestSpecialistAgent:
    def test_invalid_type_raises(self):
        with pytest.raises(ValueError, match="Unknown analyst_type"):
            SpecialistAgent("quant", MagicMock(), _make_tool_runner())

    def test_happy_path_technical(self):
        """LLM fetches OHLCV then calls submit_technical_analysis."""
        responses = [
            # Turn 1: LLM calls fetch_ohlcv
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="t1",
                        name="fetch_ohlcv",
                        input={"symbol": "NVDA", "lookback_days": 90},
                    )
                ],
                stop_reason="tool_use",
            ),
            # Turn 2: LLM submits analysis
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="t2",
                        name="submit_technical_analysis",
                        input={
                            "bias": "bullish",
                            "confidence": 0.68,
                            "headline": "EMA stack bullish; RSI 58",
                            "key_findings": ["EMA-9 > EMA-21", "RSI 58"],
                            "contradicting_evidence": ["MACD histogram negative"],
                            "price_target": 105.0,
                        },
                    )
                ],
                stop_reason="tool_use",
            ),
        ]

        llm = MockLLMProvider(responses)
        agent = SpecialistAgent("technical", llm, _make_tool_runner())
        view = agent.analyze("NVDA", horizon_days=10)

        assert view.bias == "bullish"
        assert view.confidence == 0.68
        assert view.price_target == 105.0
        assert "EMA stack bullish; RSI 58" == view.headline
        assert "fetch_ohlcv" in view.tools_called
        assert "MACD histogram negative" in view.contradicting_evidence

    def test_happy_path_options(self):
        """Options specialist calls options tools then submits."""
        responses = [
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="t1",
                        name="fetch_options_chain",
                        input={"symbol": "NVDA"},
                    )
                ],
                stop_reason="tool_use",
            ),
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="t2",
                        name="submit_options_analysis",
                        input={
                            "bias": "neutral",
                            "confidence": 0.55,
                            "headline": "GEX positive; max pain $98",
                        },
                    )
                ],
                stop_reason="tool_use",
            ),
        ]

        llm = MockLLMProvider(responses)
        agent = SpecialistAgent("options", llm, _make_tool_runner())
        view = agent.analyze("NVDA", horizon_days=5)

        assert view.analyst_type == "options"
        assert view.bias == "neutral"
        assert view.confidence == 0.55

    def test_happy_path_macro(self):
        """Macro specialist calls context tools then submits."""
        responses = [
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="t1",
                        name="fetch_market_context",
                        input={"symbols": ["QQQ", "SOXX", "^VIX"]},
                    )
                ],
                stop_reason="tool_use",
            ),
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="t2",
                        name="submit_macro_analysis",
                        input={
                            "bias": "bullish",
                            "confidence": 0.60,
                            "headline": "QQQ uptrend; VIX low",
                        },
                    )
                ],
                stop_reason="tool_use",
            ),
        ]

        llm = MockLLMProvider(responses)
        agent = SpecialistAgent("macro", llm, _make_tool_runner())
        view = agent.analyze("NVDA", horizon_days=10)

        assert view.analyst_type == "macro"
        assert view.bias == "bullish"

    def test_end_turn_without_submit_returns_fallback(self):
        """If LLM stops without calling submit, returns low-confidence fallback."""
        responses = [
            MockMessage(
                content=[MockTextBlock(text="I cannot determine a view.")],
                stop_reason="end_turn",
            )
        ]

        llm = MockLLMProvider(responses)
        agent = SpecialistAgent("technical", llm, _make_tool_runner())
        view = agent.analyze("NVDA", horizon_days=10)

        assert view.bias == "neutral"
        assert view.confidence == 0.30
        assert any("incomplete" in f for f in view.uncertainty_flags)

    def test_max_tool_calls_enforced(self):
        """If LLM keeps calling tools without submitting, fallback after max calls."""
        # Return 15 fetch_ohlcv calls — should be capped at 10
        responses = [
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id=f"t{i}",
                        name="fetch_ohlcv",
                        input={"symbol": "NVDA"},
                    )
                ],
                stop_reason="tool_use",
            )
            for i in range(15)
        ]

        llm = MockLLMProvider(responses)
        agent = SpecialistAgent("technical", llm, _make_tool_runner())
        view = agent.analyze("NVDA", horizon_days=10)

        assert view.bias == "neutral"
        assert view.confidence == 0.30
        # Should have called at most 10 tools
        assert len(view.tools_called) <= 10

    def test_llm_exception_returns_fallback(self):
        """If LLM raises an exception, returns VERY_HIGH uncertainty fallback."""

        class BrokenLLM:
            def create_message(self, **kwargs):
                raise ConnectionError("API timeout")

        agent = SpecialistAgent("technical", BrokenLLM(), _make_tool_runner())
        view = agent.analyze("NVDA", horizon_days=10)

        assert view.bias == "neutral"
        assert view.confidence == 0.30
        assert any("API timeout" in f for f in view.uncertainty_flags)

    def test_peer_context_included_in_message(self):
        """Peer context is included in the initial user message."""
        seen_messages = []

        class CapturingLLM:
            def create_message(self, model, system, messages, tools, max_tokens=8096):
                seen_messages.extend(messages)
                return MockMessage(
                    content=[
                        MockToolUseBlock(
                            id="t1",
                            name="submit_technical_analysis",
                            input={"bias": "neutral", "confidence": 0.5, "headline": "test"},
                        )
                    ],
                    stop_reason="tool_use",
                )

        agent = SpecialistAgent("technical", CapturingLLM(), _make_tool_runner())
        agent.analyze("NVDA", horizon_days=10, peer_context={"macro": "bullish"})

        first_msg = seen_messages[0]["content"]
        assert "macro" in first_msg
        assert "bullish" in first_msg

    def test_multiple_tools_in_single_response(self):
        """If LLM returns multiple tool calls in one response, all are executed."""
        responses = [
            MockMessage(
                content=[
                    MockToolUseBlock(id="t1", name="fetch_ohlcv", input={"symbol": "NVDA"}),
                    MockToolUseBlock(
                        id="t2",
                        name="compute_technical_indicators",
                        input={"symbol": "NVDA"},
                    ),
                ],
                stop_reason="tool_use",
            ),
            MockMessage(
                content=[
                    MockToolUseBlock(
                        id="t3",
                        name="submit_technical_analysis",
                        input={"bias": "bullish", "confidence": 0.65, "headline": "Strong trend"},
                    )
                ],
                stop_reason="tool_use",
            ),
        ]

        llm = MockLLMProvider(responses)
        agent = SpecialistAgent("technical", llm, _make_tool_runner())
        view = agent.analyze("NVDA", horizon_days=10)

        assert view.bias == "bullish"
        assert "fetch_ohlcv" in view.tools_called
        assert "compute_technical_indicators" in view.tools_called
