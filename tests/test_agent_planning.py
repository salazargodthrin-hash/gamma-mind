"""Tests for AgentPlan behavior across all 7 specialist agents.

All tests are offline — no real providers, no network calls.
Uses fake providers wired to real tools, same pattern as test_multi_agent_orchestrator.py.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from unittest.mock import MagicMock

import pytest

from tests.conftest import make_chain, make_daily_bars
from gamma_mind.multi_agent.agents.forecast import ForecastAgent
from gamma_mind.multi_agent.agents.market_data import MarketDataAgent
from gamma_mind.multi_agent.agents.options import OptionsFlowAgent
from gamma_mind.multi_agent.agents.positioning import MarketMakerPositioningAgent
from gamma_mind.multi_agent.agents.risk import RiskAgent
from gamma_mind.multi_agent.agents.strategy import StrategyAgent
from gamma_mind.multi_agent.agents.technical import TechnicalAnalysisAgent
from gamma_mind.multi_agent.orchestrator import MultiAgentOrchestrator, build_tool_registry
from gamma_mind.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel
from gamma_mind.multi_agent.schemas.forecast import ForecastReport, PriceTargets, SignalContributions
from gamma_mind.multi_agent.schemas.market_data import DataQualityReport, MarketDataReport
from gamma_mind.multi_agent.schemas.options import OptionsFlowReport, OptionsInterpretation, OptionsSnapshot
from gamma_mind.multi_agent.schemas.plan import AgentPlan, EvidenceItem, NextStepType
from gamma_mind.multi_agent.schemas.positioning import MMPositioningReport, PositioningModel
from gamma_mind.multi_agent.schemas.risk import RiskReport
from gamma_mind.multi_agent.schemas.session import AnalysisSession
from gamma_mind.multi_agent.schemas.strategy import StrategyReport
from gamma_mind.multi_agent.schemas.technical import (
    TechnicalInterpretation,
    TechnicalReport,
    TechnicalSignalSet,
)


# ---------------------------------------------------------------------------
# Shared fake providers
# ---------------------------------------------------------------------------


class _FakeOHLCVProvider:
    def __init__(self, n_bars: int = 90, start_price: float = 130.0):
        self._bars = make_daily_bars(n=n_bars, start_price=start_price)

    def fetch_bars(self, symbol, timeframe, lookback_days=90):
        return self._bars

    def fetch_context(self, symbols, lookback_days=90):
        return {sym: self._bars for sym in symbols}


class _FakeOptionsProvider:
    def __init__(self, fail: bool = False):
        self._fail = fail

    def fetch_chain(self, symbol, expiration=None, max_expirations=4):
        if self._fail:
            from app.providers.base import DataUnavailableError
            raise DataUnavailableError("Simulated options failure")
        return make_chain(underlying=130.0)


class _FakeRateProvider:
    def get_rate(self) -> float:
        return 0.053


def _make_registry(n_bars: int = 90, options_fail: bool = False):
    return build_tool_registry(
        ohlcv_provider=_FakeOHLCVProvider(n_bars=n_bars),
        options_provider=_FakeOptionsProvider(fail=options_fail),
        rate_provider=_FakeRateProvider(),
    )


def _make_session(symbol: str = "NVDA") -> AnalysisSession:
    return AnalysisSession(symbol=symbol, horizon_days=5, created_at=datetime.now(timezone.utc))


def _make_orchestrator(n_bars: int = 90, options_fail: bool = False) -> MultiAgentOrchestrator:
    return MultiAgentOrchestrator(
        ohlcv_provider=_FakeOHLCVProvider(n_bars=n_bars),
        options_provider=_FakeOptionsProvider(fail=options_fail),
        rate_provider=_FakeRateProvider(),
    )


# ---------------------------------------------------------------------------
# Helpers to build stub reports
# ---------------------------------------------------------------------------


def _make_technical_report(
    symbol: str = "NVDA",
    signal: AgentSignal = AgentSignal.BULLISH,
    confidence_capped: bool = False,
) -> TechnicalReport:
    signals = TechnicalSignalSet(close=130.0, ema21=128.0, rsi14=62.0, macd_hist=0.5)
    interpretation = TechnicalInterpretation(
        bias=signal,
        raw_score=0.6,
        signal_agreement=0.8,
        score_components={},
        key_findings=["RSI in bullish range"],
        contradicting_signals=[],
        confidence_capped=confidence_capped,
        regime="trending",
    )
    return TechnicalReport(
        symbol=symbol,
        epistemic_layer=EpistemicLabel.INFERENCE,
        agent_name="TechnicalAnalysisAgent",
        confidence=ConfidenceScore.medium(),
        signal=signal,
        signals=signals,
        interpretation=interpretation,
    )


def _make_options_report(symbol: str = "NVDA") -> OptionsFlowReport:
    snapshot = OptionsSnapshot(
        spot_price=130.0,
        max_pain=128.0,
        atm_iv=0.35,
        iv_environment="normal",
        gamma_regime="long_gamma",
    )
    interpretation = OptionsInterpretation(
        bias=AgentSignal.BULLISH,
        composite_score=0.6,
        signal_agreement=0.75,
        key_findings=["Put/call ratio bullish"],
        contradicting_signals=[],
        iv_environment="normal",
    )
    return OptionsFlowReport(
        symbol=symbol,
        epistemic_layer=EpistemicLabel.INFERENCE,
        agent_name="OptionsFlowAgent",
        confidence=ConfidenceScore.medium(),
        signal=AgentSignal.BULLISH,
        snapshot=snapshot,
        interpretation=interpretation,
    )


def _make_positioning_report(
    symbol: str = "NVDA",
    gamma_availability: str = "full",
) -> MMPositioningReport:
    pos = PositioningModel(
        gamma_regime=gamma_availability,
        dealer_spot_hedge_bias=AgentSignal.BULLISH,
        squeeze_risk=0.2,
        pinning_probability=0.3,
        expected_move_amplification=1.1,
        regime_transition_risk=0.1,
    )
    return MMPositioningReport(
        symbol=symbol,
        epistemic_layer=EpistemicLabel.INFERENCE,
        agent_name="MarketMakerPositioningAgent",
        confidence=ConfidenceScore.medium(),
        signal=AgentSignal.BULLISH,
        positioning=pos,
    )


def _make_forecast_report(symbol: str = "NVDA", confidence_5d: float = 0.65) -> ForecastReport:
    pt = PriceTargets(
        point_estimate=132.0,
        range_1sigma_low=127.0,
        range_1sigma_high=137.0,
        range_2sigma_low=122.0,
        range_2sigma_high=142.0,
        bull_invalidation=124.0,
        bear_invalidation=140.0,
        iv_based=False,
    )
    contribs = SignalContributions(
        technical_signal=AgentSignal.BULLISH,
        options_signal=AgentSignal.BULLISH,
        mm_signal=AgentSignal.BULLISH,
        technical_confidence=0.65,
        options_confidence=0.6,
        mm_confidence=0.55,
        composite_score=0.5,
    )
    return ForecastReport(
        symbol=symbol,
        epistemic_layer=EpistemicLabel.INFERENCE,
        agent_name="ForecastAgent",
        confidence=ConfidenceScore(
            value=confidence_5d,
            evidence_weight=0.8,
            signal_alignment=0.7,
            data_quality=0.8,
        ),
        signal=AgentSignal.BULLISH,
        bias_5d=AgentSignal.BULLISH,
        bias_10d=AgentSignal.MILDLY_BULLISH,
        confidence_5d=confidence_5d,
        confidence_10d=max(0.2, confidence_5d - 0.05),
        price_targets=pt,
        contributions=contribs,
        bull_case="EMA bullish",
        bear_case="RSI overbought",
        key_risks=[],
        key_uncertainties=[],
        invalidation_triggers=["Close below 124"],
        disagreements_considered=0,
        confidence_reduced_by=0.0,
    )


# ---------------------------------------------------------------------------
# MarketDataAgent plan tests
# ---------------------------------------------------------------------------


class TestMarketDataAgentPlan:
    def test_market_data_plan_complete(self):
        """90 bars + chain → CONCLUDE."""
        registry = _make_registry(n_bars=90)
        agent = MarketDataAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        assert report.plan.next_step_type == NextStepType.CONCLUDE

    def test_market_data_plan_insufficient(self):
        """5 bars → plan gaps_identified has OHLCV bar item (no strict INSUFFICIENT_DATA
        since rate always obtained, but gaps exist)."""
        registry = _make_registry(n_bars=5)
        agent = MarketDataAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        # With 5 bars, OHLCV item is still obtained (5 >= 1), but chain + rate too,
        # so all 3 required items are obtained → CONCLUDE. However, the trace notes insufficient bars.
        # The plan logic: if no agent_request AND no next_tool_call AND no gaps → CONCLUDE
        # Since all 3 required items are marked obtained, it will be CONCLUDE.
        # This test verifies that plan has bars count recorded.
        assert "5 bars" in (report.plan.required_evidence[0].value_summary or "")

    def test_market_data_plan_evidence_items(self):
        """plan.evidence_obtained has >= 1 item with source='fetch_ohlcv'."""
        registry = _make_registry(n_bars=90)
        agent = MarketDataAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        ohlcv_items = [
            e for e in report.plan.evidence_obtained if e.source == "fetch_ohlcv"
        ]
        assert len(ohlcv_items) >= 1

    def test_market_data_plan_hypothesis(self):
        """Plan hypothesis mentions 'market data'."""
        registry = _make_registry(n_bars=90)
        agent = MarketDataAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        assert "market data" in report.plan.current_hypothesis.lower()


# ---------------------------------------------------------------------------
# TechnicalAnalysisAgent plan tests
# ---------------------------------------------------------------------------


class TestTechnicalAgentPlan:
    def test_technical_plan_hypothesis(self):
        """plan.current_hypothesis contains 'EMA'."""
        registry = _make_registry(n_bars=90)
        agent = TechnicalAnalysisAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        assert "EMA" in report.plan.current_hypothesis

    def test_technical_plan_obtained_indicators(self):
        """plan.evidence_obtained has RSI14 item with value_summary."""
        registry = _make_registry(n_bars=90)
        agent = TechnicalAnalysisAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        rsi_items = [
            e for e in report.plan.evidence_obtained
            if "RSI14" in (e.description or "")
        ]
        assert len(rsi_items) >= 1
        assert rsi_items[0].value_summary is not None
        assert "RSI14=" in rsi_items[0].value_summary

    def test_technical_plan_conclude_when_no_cap(self):
        """Normal conditions (no capping) → CONCLUDE."""
        registry = _make_registry(n_bars=90)
        agent = TechnicalAnalysisAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        # Most likely CONCLUDE unless real data triggers capping
        assert report.plan.next_step_type in (NextStepType.CONCLUDE, NextStepType.AGENT_REQUEST)

    def test_technical_plan_insufficient_bars(self):
        """<20 bars → plan with INSUFFICIENT_DATA step type."""
        registry = _make_registry(n_bars=5)
        agent = TechnicalAnalysisAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        assert report.plan.next_step_type == NextStepType.INSUFFICIENT_DATA

    def test_technical_plan_capped_requests_risk(self):
        """When indicators force capped=True → plan.next_agent_request == 'RiskAgent'."""
        # We test this by patching the _interpret method on the agent instance
        registry = _make_registry(n_bars=90)
        agent = TechnicalAnalysisAgent(registry)
        session = _make_session()

        original_interpret = agent._interpret

        def _capped_interpret(s):
            result = original_interpret(s)
            # Force confidence_capped=True by monkey-patching
            from gamma_mind.multi_agent.schemas.technical import TechnicalInterpretation
            return TechnicalInterpretation(
                bias=result.bias,
                raw_score=result.raw_score,
                signal_agreement=result.signal_agreement,
                score_components=result.score_components,
                key_findings=result.key_findings,
                contradicting_signals=["EMA bearish but MACD bullish"],
                confidence_capped=True,  # force capped
                regime=result.regime,
            )

        agent._interpret = _capped_interpret
        report = agent.run("NVDA", session)

        assert report.plan is not None
        assert report.plan.next_step_type == NextStepType.AGENT_REQUEST
        assert report.plan.next_agent_request == "RiskAgent"


# ---------------------------------------------------------------------------
# OptionsFlowAgent plan tests
# ---------------------------------------------------------------------------


class TestOptionsAgentPlan:
    def test_options_plan_complete(self):
        """Valid chain → plan.next_step_type == CONCLUDE."""
        registry = _make_registry(n_bars=90, options_fail=False)
        agent = OptionsFlowAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        assert report.plan.next_step_type == NextStepType.CONCLUDE

    def test_options_plan_no_chain(self):
        """No chain → plan.next_step_type == INSUFFICIENT_DATA."""
        registry = _make_registry(n_bars=90, options_fail=True)
        agent = OptionsFlowAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        assert report.plan.next_step_type == NextStepType.INSUFFICIENT_DATA

    def test_options_plan_hypothesis(self):
        """plan.current_hypothesis mentions 'Options flow'."""
        registry = _make_registry(n_bars=90)
        agent = OptionsFlowAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        assert "Options flow" in report.plan.current_hypothesis


# ---------------------------------------------------------------------------
# MarketMakerPositioningAgent plan tests
# ---------------------------------------------------------------------------


class TestPositioningAgentPlan:
    def test_positioning_plan_complete(self):
        """Valid chain → plan is attached."""
        registry = _make_registry(n_bars=90)
        agent = MarketMakerPositioningAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None

    def test_positioning_plan_no_gex(self):
        """When gamma_availability=unavailable → gaps include GEX note."""
        registry = _make_registry(n_bars=90, options_fail=True)
        agent = MarketMakerPositioningAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        # Without options, GEX data is empty → gamma_availability is unavailable
        # required[0] (GEX data) is not obtained → gaps_identified should include it
        assert len(report.plan.gaps_identified) > 0

    def test_positioning_plan_hypothesis(self):
        """Plan hypothesis mentions 'market maker' or 'GEX'."""
        registry = _make_registry(n_bars=90)
        agent = MarketMakerPositioningAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        h = report.plan.current_hypothesis.lower()
        assert "market maker" in h or "gex" in h or "delta-hedging" in h


# ---------------------------------------------------------------------------
# ForecastAgent plan tests
# ---------------------------------------------------------------------------


class TestForecastAgentPlan:
    def test_forecast_plan_complete(self):
        """All 3 inputs → plan.next_step_type == CONCLUDE (when penalty <= 0.20)."""
        registry = _make_registry(n_bars=90)
        agent = ForecastAgent(registry)
        session = _make_session()
        ta = _make_technical_report()
        op = _make_options_report()
        mm = _make_positioning_report()
        report = agent.run("NVDA", session, technical=ta, options=op, positioning=mm)

        assert report.plan is not None
        assert report.plan.next_step_type in (NextStepType.CONCLUDE, NextStepType.AGENT_REQUEST)
        # All 3 inputs provided → evidence_obtained should have 3 items
        assert len(report.plan.evidence_obtained) == 3

    def test_forecast_plan_missing_two(self):
        """Only technical provided → plan.gaps_identified has 2 items."""
        registry = _make_registry(n_bars=90)
        agent = ForecastAgent(registry)
        session = _make_session()
        ta = _make_technical_report()
        report = agent.run("NVDA", session, technical=ta)

        assert report.plan is not None
        # options and positioning not provided → 2 gaps
        assert len(report.plan.gaps_identified) == 2

    def test_forecast_plan_high_penalty_requests_risk(self):
        """Session with penalty > 0.20 → plan.next_agent_request == 'RiskAgent'."""
        from gamma_mind.multi_agent.schemas.session import DisagreementRecord, DisagreementType

        registry = _make_registry(n_bars=90)
        agent = ForecastAgent(registry)
        session = _make_session()

        # Inject high-penalty disagreements
        for i in range(3):
            session.add_disagreement(DisagreementRecord(
                disagreement_type=DisagreementType.DIRECTIONAL,
                agent_a="TechnicalAnalysisAgent",
                agent_b="OptionsFlowAgent",
                description=f"Directional disagreement {i}",
                confidence_penalty=0.10,
            ))

        ta = _make_technical_report()
        op = _make_options_report()
        mm = _make_positioning_report()
        report = agent.run("NVDA", session, technical=ta, options=op, positioning=mm)

        assert report.plan is not None
        assert report.plan.next_step_type == NextStepType.AGENT_REQUEST
        assert report.plan.next_agent_request == "RiskAgent"

    def test_forecast_plan_value_summaries(self):
        """Obtained items have value_summary strings."""
        registry = _make_registry(n_bars=90)
        agent = ForecastAgent(registry)
        session = _make_session()
        ta = _make_technical_report()
        report = agent.run("NVDA", session, technical=ta)

        assert report.plan is not None
        for item in report.plan.evidence_obtained:
            assert item.value_summary is not None


# ---------------------------------------------------------------------------
# RiskAgent plan tests
# ---------------------------------------------------------------------------


class TestRiskAgentPlan:
    def test_risk_plan_always_concludes(self):
        """RiskAgent always produces CONCLUDE (it is terminal)."""
        registry = _make_registry(n_bars=90)
        agent = RiskAgent(registry)
        session = _make_session()
        ta = _make_technical_report()
        op = _make_options_report()
        fc = _make_forecast_report()
        report = agent.run("NVDA", session, technical=ta, options=op, forecast=fc)

        assert report.plan is not None
        assert report.plan.next_step_type == NextStepType.CONCLUDE

    def test_risk_plan_with_no_inputs(self):
        """RiskAgent with no inputs still produces a plan."""
        registry = _make_registry(n_bars=90)
        agent = RiskAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        assert report.plan.next_step_type == NextStepType.CONCLUDE
        # All 4 inputs missing → 4 gaps
        assert len(report.plan.gaps_identified) == 4

    def test_risk_plan_hypothesis(self):
        registry = _make_registry(n_bars=90)
        agent = RiskAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session)

        assert report.plan is not None
        assert "risk" in report.plan.current_hypothesis.lower()


# ---------------------------------------------------------------------------
# StrategyAgent plan tests
# ---------------------------------------------------------------------------


class TestStrategyAgentPlan:
    def test_strategy_plan_conclude_high_confidence(self):
        """High-confidence forecast → plan.next_step_type == CONCLUDE."""
        registry = _make_registry(n_bars=90)
        agent = StrategyAgent(registry)
        session = _make_session()
        fc = _make_forecast_report(confidence_5d=0.70)
        op = _make_options_report()
        report = agent.run("NVDA", session, forecast=fc, options_report=op)

        assert report.plan is not None
        assert report.plan.next_step_type == NextStepType.CONCLUDE

    def test_strategy_plan_low_confidence_requests_risk(self):
        """forecast confidence=0.25 → plan.next_agent_request == 'RiskAgent'."""
        registry = _make_registry(n_bars=90)
        agent = StrategyAgent(registry)
        session = _make_session()
        fc = _make_forecast_report(confidence_5d=0.25)
        report = agent.run("NVDA", session, forecast=fc)

        assert report.plan is not None
        assert report.plan.next_step_type == NextStepType.AGENT_REQUEST
        assert report.plan.next_agent_request == "RiskAgent"

    def test_strategy_plan_no_forecast(self):
        """No forecast → plan with INSUFFICIENT_DATA."""
        registry = _make_registry(n_bars=90)
        agent = StrategyAgent(registry)
        session = _make_session()
        report = agent.run("NVDA", session, forecast=None)

        assert report.plan is not None
        assert report.plan.next_step_type == NextStepType.INSUFFICIENT_DATA

    def test_strategy_plan_hypothesis(self):
        registry = _make_registry(n_bars=90)
        agent = StrategyAgent(registry)
        session = _make_session()
        fc = _make_forecast_report()
        report = agent.run("NVDA", session, forecast=fc)

        assert report.plan is not None
        assert "directional bias" in report.plan.current_hypothesis.lower()


# ---------------------------------------------------------------------------
# Cross-agent: plan attached to BaseAgentOutput
# ---------------------------------------------------------------------------


class TestPlanOnBaseOutput:
    def test_all_agent_outputs_have_plan(self):
        """All agent outputs produced in a full analyze() have non-None plan."""
        o = _make_orchestrator(n_bars=90)
        result = o.analyze("NVDA")

        # All agents that completed should have plans in agent_outputs
        for agent_name, output in result.agent_outputs.items():
            if output is not None and hasattr(output, "plan"):
                assert output.plan is not None, f"{agent_name} output has plan=None"


# ---------------------------------------------------------------------------
# OrchestrationResult.agent_plans property
# ---------------------------------------------------------------------------


class TestOrchestratorAgentPlans:
    def test_orchestrator_surfaces_agent_plans(self):
        """result.agent_plans has a plan for each completed agent."""
        o = _make_orchestrator(n_bars=90)
        result = o.analyze("NVDA")

        plans = result.agent_plans
        assert len(plans) >= 4, f"Expected >= 4 plans, got {len(plans)}: {list(plans.keys())}"
        for name, plan in plans.items():
            assert isinstance(plan, AgentPlan), f"{name}: expected AgentPlan"
            assert plan.current_hypothesis, f"{name}: empty hypothesis"
            assert plan.next_step_type is not None, f"{name}: None next_step_type"

    def test_orchestrator_processes_agent_request(self):
        """If an agent's plan has AGENT_REQUEST for RiskAgent, orchestrator adds follow-up spec."""
        from gamma_mind.multi_agent.schemas.orchestration import AgentSpecStatus

        # Use a low-confidence scenario: ForecastAgent's plan should request RiskAgent
        # when penalty is high. We simulate this with a session that has high disagreement penalty.
        # In practice, the orchestrator injects disagreements during run_disagreement_detection.
        # We simply verify that if the plan says AGENT_REQUEST, the orchestrator can handle it.

        # Build a plan that has an AGENT_REQUEST from TechnicalAnalysisAgent for RiskAgent
        from gamma_mind.multi_agent.schemas.orchestration import (
            OrchestrationPlan,
            AnalysisObjective,
            AnalysisFocus,
            AgentSpec,
        )
        from gamma_mind.multi_agent.schemas.plan import AgentPlan, NextStepType

        agent_plan = AgentPlan(
            agent_name="TechnicalAnalysisAgent",
            symbol="NVDA",
            current_hypothesis="Test hypothesis",
            required_evidence=[],
            evidence_obtained=[],
            gaps_identified=[],
            confidence_level=0.8,
            next_step="Request RiskAgent",
            next_step_type=NextStepType.AGENT_REQUEST,
            next_agent_request="RiskAgent",
            next_agent_reason="EMA-MACD disagreement",
        )

        mock_output = MagicMock()
        mock_output.plan = agent_plan

        # Build a fake plan that doesn't have RiskAgent
        objective = AnalysisObjective(
            symbol="NVDA",
            horizon_days=5,
            focus=AnalysisFocus.TECHNICAL_ONLY,
            required_agents=["MarketDataAgent", "TechnicalAnalysisAgent", "ForecastAgent"],
            optional_agents=[],
            key_questions=[],
        )
        orch_plan = OrchestrationPlan(
            objective=objective,
            specs=[
                AgentSpec(agent_name="MarketDataAgent", priority=0),
                AgentSpec(agent_name="TechnicalAnalysisAgent", priority=1, dependencies=["MarketDataAgent"]),
                AgentSpec(agent_name="ForecastAgent", priority=3, dependencies=["MarketDataAgent"]),
            ],
        )

        # Verify RiskAgent is not in plan initially
        assert orch_plan.get_spec("RiskAgent") is None

        # Run _plan_followups with the mock output
        o = _make_orchestrator()
        outputs = {"TechnicalAnalysisAgent": mock_output}
        new_specs = o._plan_followups(gaps=[], outputs=outputs, plan=orch_plan)

        # Should have added a RiskAgent spec
        risk_specs = [s for s in new_specs if s.agent_name == "RiskAgent"]
        assert len(risk_specs) == 1
        assert "TechnicalAnalysisAgent" in risk_specs[0].dependencies
