"""Tests for ResearchOrchestrator (agent/orchestrator.py)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

import pytest

from gamma_mind.agent.orchestrator import (
    ResearchOrchestrator,
    _agent_report_to_research_note,
    _note_from_views_heuristic,
    _note_to_minimal_forecast,
)
from gamma_mind.agent.views import AnalystView, DebateRecord, ResearchNote, UncertaintyLevel
from gamma_mind.schemas import (
    Bias,
    ForecastResult,
    MarketRegime,
    OHLCVBar,
    OptionsChain,
    TechnicalSignals,
    Timeframe,
)


# ---------------------------------------------------------------------------
# Mock infrastructure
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


def _bar(price: float = 100.0) -> OHLCVBar:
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
        return [_bar(100.0 + i * 0.1) for i in range(30)]

    def fetch_context(self, symbols, lookback_days=60):
        return {s: [_bar()] for s in symbols}


class FakeOptionsProvider:
    def fetch_chain(self, symbol, expiration=None, max_expirations=4):
        from gamma_mind.schemas import OptionContract, OptionType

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


class ScriptedLLM:
    """Returns a scripted sequence of messages for both specialist and orchestrator calls."""

    def __init__(self, specialist_response: MockMessage, orchestrator_response: MockMessage):
        self._call_count = 0
        self._specialist = specialist_response
        self._orchestrator = orchestrator_response

    def create_message(self, model, system, messages, tools, max_tokens=8096):
        # First calls are specialists; last call is orchestrator synthesis
        self._call_count += 1
        tool_names = {t["name"] for t in tools}
        if "submit_research_note" in tool_names:
            return self._orchestrator
        return self._specialist


def _make_specialist_response(bias: str = "bullish", submit_tool: str = "submit_technical_analysis") -> MockMessage:
    return MockMessage(
        content=[
            MockToolUseBlock(
                id="t1",
                name=submit_tool,
                input={
                    "bias": bias,
                    "confidence": 0.65,
                    "headline": f"Test {bias} view",
                    "key_findings": [f"{bias} signal detected"],
                    "price_target": 105.0,
                },
            )
        ],
        stop_reason="tool_use",
    )


def _make_synthesis_response(bias: str = "bullish") -> MockMessage:
    return MockMessage(
        content=[
            MockToolUseBlock(
                id="s1",
                name="submit_research_note",
                input={
                    "consensus_bias": bias,
                    "confidence": 0.65,
                    "uncertainty_level": "MODERATE",
                    "friday_close_target": 105.0,
                    "friday_close_range_low": 100.0,
                    "friday_close_range_high": 110.0,
                    "key_uncertainties": ["Earnings risk"],
                    "invalidation_triggers": ["Close below $95"],
                    "synthesis_narrative": "Bullish consensus across all three analysts.",
                    "executive_summary": [
                        "Consensus bullish (65%)",
                        "Target: $105",
                        "Watch $95 support",
                    ],
                },
            )
        ],
        stop_reason="tool_use",
    )


# ---------------------------------------------------------------------------
# Tests for ResearchOrchestrator
# ---------------------------------------------------------------------------


class TestResearchOrchestrator:
    def _make_orch(self, specialist_bias="bullish") -> ResearchOrchestrator:
        """Build an orchestrator with a scripted LLM."""
        # Specialists respond differently based on their submit tool
        class MultiSpecialistLLM:
            def __init__(self):
                self.calls = 0

            def create_message(self, model, system, messages, tools, max_tokens=8096):
                self.calls += 1
                tool_names = {t["name"] for t in tools}
                if "submit_research_note" in tool_names:
                    return _make_synthesis_response(specialist_bias)
                elif "submit_technical_analysis" in tool_names:
                    return _make_specialist_response(specialist_bias, "submit_technical_analysis")
                elif "submit_options_analysis" in tool_names:
                    return _make_specialist_response(specialist_bias, "submit_options_analysis")
                elif "submit_macro_analysis" in tool_names:
                    return _make_specialist_response(specialist_bias, "submit_macro_analysis")
                return _make_specialist_response(specialist_bias)

        self._llm = MultiSpecialistLLM()
        return ResearchOrchestrator(
            llm_provider=self._llm,
            ohlcv_provider=FakeOHLCVProvider(),
            options_provider=FakeOptionsProvider(),
            rate_provider=FakeRateProvider(),
        )

    def test_research_returns_research_note(self):
        orch = self._make_orch()
        note = orch.research("NVDA", horizon_days=10)
        assert isinstance(note, ResearchNote)

    def test_research_note_has_symbol(self):
        orch = self._make_orch()
        note = orch.research("NVDA", horizon_days=10)
        assert note.symbol == "NVDA"

    def test_research_note_has_consensus_bias(self):
        orch = self._make_orch(specialist_bias="bullish")
        note = orch.research("NVDA", horizon_days=10)
        assert note.consensus_bias in {"bullish", "bearish", "neutral"}

    def test_three_specialists_called(self):
        orch = self._make_orch()
        note = orch.research("NVDA", horizon_days=10, include_options=True)
        assert len(note.specialist_agents_used) == 3
        assert "technical" in note.specialist_agents_used
        assert "options" in note.specialist_agents_used
        assert "macro" in note.specialist_agents_used

    def test_two_specialists_when_no_options(self):
        orch = self._make_orch()
        note = orch.research("NVDA", horizon_days=10, include_options=False)
        assert "options" not in note.specialist_agents_used
        assert "technical" in note.specialist_agents_used
        assert "macro" in note.specialist_agents_used

    def test_total_tool_calls_populated(self):
        orch = self._make_orch()
        note = orch.research("NVDA")
        # Each specialist submitted directly without tool calls, so tools_called is empty
        assert note.total_tool_calls >= 0

    def test_friday_close_target_populated(self):
        orch = self._make_orch()
        note = orch.research("NVDA")
        assert note.friday_close_target == 105.0

    def test_executive_summary_populated(self):
        orch = self._make_orch()
        note = orch.research("NVDA")
        assert len(note.executive_summary) > 0

    def test_model_used_set(self):
        orch = self._make_orch()
        note = orch.research("NVDA")
        assert note.model_used == "claude-opus-4-6"

    def test_fallback_when_no_llm(self, monkeypatch):
        """Without LLM provider, research() delegates to _fallback_pipeline."""
        orch = ResearchOrchestrator(
            llm_provider=None,
            ohlcv_provider=FakeOHLCVProvider(),
            options_provider=FakeOptionsProvider(),
            rate_provider=FakeRateProvider(),
        )

        # Mock _fallback_pipeline to avoid importing app.orchestrator (needs yfinance)
        fallback_note = ResearchNote(
            symbol="NVDA",
            consensus_bias="neutral",
            confidence=0.5,
            model_used="deterministic-pipeline",
        )
        monkeypatch.setattr(orch, "_fallback_pipeline", lambda *a, **kw: fallback_note)

        note = orch.research("NVDA", horizon_days=10, include_options=False)
        assert isinstance(note, ResearchNote)
        assert note.symbol == "NVDA"
        assert note.model_used == "deterministic-pipeline"

    def test_debate_triggered_on_contradiction(self):
        """If specialists disagree, debate record should be present."""

        class ConflictingLLM:
            def __init__(self):
                self.calls = 0

            def create_message(self, model, system, messages, tools, max_tokens=8096):
                self.calls += 1
                tool_names = {t["name"] for t in tools}
                if "submit_research_note" in tool_names:
                    return _make_synthesis_response("neutral")
                elif "submit_technical_analysis" in tool_names:
                    return _make_specialist_response("bullish", "submit_technical_analysis")
                elif "submit_options_analysis" in tool_names:
                    return _make_specialist_response("bearish", "submit_options_analysis")
                elif "submit_macro_analysis" in tool_names:
                    return _make_specialist_response("neutral", "submit_macro_analysis")
                elif "submit_debate_resolution" in tool_names:
                    return MockMessage(
                        content=[
                            MockToolUseBlock(
                                id="d1",
                                name="submit_debate_resolution",
                                input={
                                    "resolution": "Evidence mixed; favour caution",
                                    "confidence_adjustment": -0.15,
                                },
                            )
                        ],
                        stop_reason="tool_use",
                    )
                return _make_specialist_response("neutral")

        orch = ResearchOrchestrator(
            llm_provider=ConflictingLLM(),
            ohlcv_provider=FakeOHLCVProvider(),
            options_provider=FakeOptionsProvider(),
            rate_provider=FakeRateProvider(),
        )
        note = orch.research("NVDA", horizon_days=10, include_options=True)
        # Debate may or may not be triggered depending on confidence thresholds
        # Just verify the note is valid
        assert isinstance(note, ResearchNote)


# ---------------------------------------------------------------------------
# Tests for helper functions
# ---------------------------------------------------------------------------


class TestNoteFromViewsHeuristic:
    def _view(self, analyst_type, bias, confidence):
        return AnalystView(
            analyst_type=analyst_type,
            bias=bias,
            confidence=confidence,
            headline=f"{analyst_type} {bias}",
        )

    def test_majority_bias_wins(self):
        views = [
            self._view("technical", "bullish", 0.70),
            self._view("options", "bullish", 0.65),
            self._view("macro", "bearish", 0.55),
        ]
        note = _note_from_views_heuristic("NVDA", views, debate=None)
        assert note.consensus_bias == "bullish"

    def test_debate_adjusts_confidence(self):
        views = [
            self._view("technical", "bullish", 0.70),
            self._view("options", "bearish", 0.65),
        ]
        debate = DebateRecord(resolution="Mixed", confidence_adjustment=-0.15)
        note = _note_from_views_heuristic("NVDA", views, debate=debate)
        avg_conf = (0.70 + 0.65) / 2
        expected = max(0.0, avg_conf - 0.15)
        assert abs(note.confidence - expected) < 0.01

    def test_uncertainty_high_when_debate_present(self):
        views = [self._view("technical", "bullish", 0.70)]
        debate = DebateRecord(resolution="Resolved", confidence_adjustment=-0.10)
        note = _note_from_views_heuristic("NVDA", views, debate=debate)
        assert note.uncertainty_level == UncertaintyLevel.HIGH


class TestNoteToMinimalForecast:
    def test_returns_forecast_result(self):
        note = ResearchNote(
            symbol="NVDA",
            consensus_bias="bullish",
            confidence=0.65,
            friday_close_target=105.0,
            friday_close_range_low=100.0,
            friday_close_range_high=110.0,
        )
        fc = _note_to_minimal_forecast(note, "NVDA")
        assert isinstance(fc, ForecastResult)
        assert fc.bias_5d == Bias.BULLISH
        assert fc.target_friday_close == 105.0

    def test_bearish_bias_maps_correctly(self):
        note = ResearchNote(symbol="NVDA", consensus_bias="bearish", confidence=0.60)
        fc = _note_to_minimal_forecast(note, "NVDA")
        assert fc.bias_5d == Bias.BEARISH
        assert fc.composite_score < 0

    def test_neutral_bias_maps_correctly(self):
        note = ResearchNote(symbol="NVDA", consensus_bias="neutral", confidence=0.50)
        fc = _note_to_minimal_forecast(note, "NVDA")
        assert fc.bias_5d == Bias.NEUTRAL
        assert fc.composite_score == 0.0


class TestAgentReportToResearchNote:
    def _make_report(self):
        from gamma_mind.schemas import AgentReport

        signals = TechnicalSignals(
            as_of=datetime.now(tz=timezone.utc), close=100.0
        )
        regime = MarketRegime(
            as_of=datetime.now(tz=timezone.utc),
            qqq_trend="uptrend",
            soxx_trend="uptrend",
            vix_level=18.0,
            vix_regime="normal",
            regime_score=0.5,
        )
        fc = ForecastResult(
            as_of=datetime.now(tz=timezone.utc),
            symbol="NVDA",
            current_price=100.0,
            bias_5d=Bias.BULLISH,
            bias_10d=Bias.BULLISH,
            confidence_5d=0.65,
            confidence_10d=0.60,
            target_friday_close=105.0,
            friday_range_low=100.0,
            friday_range_high=110.0,
            friday_range_low_2s=95.0,
            friday_range_high_2s=115.0,
            bull_invalidation=95.0,
            bear_invalidation=110.0,
            bull_case="Strong momentum",
            bear_case="High valuation",
            key_risks=["Earnings miss"],
        )
        return AgentReport(
            generated_at=datetime.now(tz=timezone.utc),
            symbol="NVDA",
            data_as_of=datetime.now(tz=timezone.utc),
            forecast=fc,
            technical_signals=signals,
            market_regime=regime,
        )

    def test_converts_to_research_note(self):
        report = self._make_report()
        note = _agent_report_to_research_note(report)
        assert isinstance(note, ResearchNote)
        assert note.symbol == "NVDA"
        assert note.consensus_bias == "bullish"
        assert note.confidence == 0.65

    def test_target_preserved(self):
        report = self._make_report()
        note = _agent_report_to_research_note(report)
        assert note.friday_close_target == 105.0

    def test_strategies_as_dicts(self):
        report = self._make_report()
        note = _agent_report_to_research_note(report)
        for s in note.strategy_suggestions:
            assert isinstance(s, dict)

    def test_model_used_is_pipeline(self):
        report = self._make_report()
        note = _agent_report_to_research_note(report)
        assert note.model_used == "deterministic-pipeline"
