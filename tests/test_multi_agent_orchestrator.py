"""Tests for the new objective-driven MultiAgentOrchestrator.

All tests are offline — no real providers, no network calls.
Uses the same fake provider pattern as tests/test_orchestrator.py.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Optional

import pytest

from tests.conftest import make_chain, make_daily_bars
from nvda_agent.multi_agent.orchestrator import MultiAgentOrchestrator, build_tool_registry
from nvda_agent.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel
from nvda_agent.multi_agent.schemas.forecast import ForecastReport, PriceTargets, SignalContributions
from nvda_agent.multi_agent.schemas.market_data import DataQualityReport, MarketDataReport
from nvda_agent.multi_agent.schemas.orchestration import (
    AgentSpec,
    AgentSpecStatus,
    AnalysisFocus,
    AnalysisObjective,
    AnalysisRequest,
    Conclusion,
    ConclusionSet,
    GapSeverity,
    GapType,
    InformationGap,
    OrchestrationPlan,
)
from nvda_agent.multi_agent.schemas.report import FinalReport
from nvda_agent.multi_agent.schemas.risk import RiskFlag, RiskFlagType, RiskReport, RiskSeverity
from nvda_agent.multi_agent.schemas.session import AnalysisSession
from nvda_agent.multi_agent.schemas.technical import TechnicalInterpretation, TechnicalReport


# ---------------------------------------------------------------------------
# Fake providers (offline — no network)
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


def _make_orchestrator(n_bars: int = 90, options_fail: bool = False) -> MultiAgentOrchestrator:
    return MultiAgentOrchestrator(
        ohlcv_provider=_FakeOHLCVProvider(n_bars=n_bars),
        options_provider=_FakeOptionsProvider(fail=options_fail),
        rate_provider=_FakeRateProvider(),
    )


def _make_session(symbol: str = "NVDA") -> AnalysisSession:
    return AnalysisSession(symbol=symbol, horizon_days=5, created_at=datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Parsing tests
# ---------------------------------------------------------------------------


class TestParseRequest:
    def _orch(self) -> MultiAgentOrchestrator:
        return _make_orchestrator()

    def test_parse_request_string(self):
        o = self._orch()
        req = o._parse_request("NVDA")
        assert req.symbol == "NVDA"
        assert isinstance(req, AnalysisRequest)

    def test_parse_request_dict(self):
        o = self._orch()
        req = o._parse_request({"symbol": "NVDA", "horizon_days": 10})
        assert req.symbol == "NVDA"
        assert req.horizon_days == 10

    def test_parse_request_kwargs_override(self):
        o = self._orch()
        req = o._parse_request("NVDA", horizon_days=10)
        assert req.symbol == "NVDA"
        assert req.horizon_days == 10

    def test_parse_request_already_request(self):
        o = self._orch()
        orig = AnalysisRequest(symbol="AAPL", horizon_days=7)
        req = o._parse_request(orig)
        assert req.symbol == "AAPL"
        assert req.horizon_days == 7


# ---------------------------------------------------------------------------
# Objective tests
# ---------------------------------------------------------------------------


class TestDetermineObjective:
    def _orch(self) -> MultiAgentOrchestrator:
        return _make_orchestrator()

    def test_determine_objective_full(self):
        o = self._orch()
        req = AnalysisRequest(symbol="NVDA", focus=AnalysisFocus.FULL_ANALYSIS)
        obj = o._determine_objective(req)
        assert obj.focus == AnalysisFocus.FULL_ANALYSIS
        assert len(obj.required_agents) == 8

    def test_determine_objective_technical_only(self):
        o = self._orch()
        req = AnalysisRequest(symbol="NVDA", focus=AnalysisFocus.TECHNICAL_ONLY)
        obj = o._determine_objective(req)
        assert obj.focus == AnalysisFocus.TECHNICAL_ONLY
        assert len(obj.required_agents) == 4
        assert "OptionsFlowAgent" not in obj.required_agents

    def test_infer_focus_from_query_options(self):
        o = self._orch()
        focus = o._infer_focus("show me options flow and iv")
        assert focus == AnalysisFocus.OPTIONS_FLOW

    def test_infer_focus_from_query_risk(self):
        o = self._orch()
        focus = o._infer_focus("what is the risk assessment here?")
        assert focus == AnalysisFocus.RISK_ASSESSMENT

    def test_infer_focus_default(self):
        o = self._orch()
        focus = o._infer_focus("")
        assert focus == AnalysisFocus.FULL_ANALYSIS


# ---------------------------------------------------------------------------
# Plan building tests
# ---------------------------------------------------------------------------


class TestBuildPlan:
    def _orch(self) -> MultiAgentOrchestrator:
        return _make_orchestrator()

    def _full_objective(self) -> AnalysisObjective:
        o = self._orch()
        req = AnalysisRequest(symbol="NVDA", focus=AnalysisFocus.FULL_ANALYSIS)
        return o._determine_objective(req)

    def _technical_objective(self) -> AnalysisObjective:
        o = self._orch()
        req = AnalysisRequest(symbol="NVDA", focus=AnalysisFocus.TECHNICAL_ONLY)
        return o._determine_objective(req)

    def test_build_plan_agent_count_full(self):
        o = self._orch()
        plan = o._build_plan(self._full_objective())
        assert len(plan.specs) == 8

    def test_build_plan_agent_count_technical(self):
        o = self._orch()
        plan = o._build_plan(self._technical_objective())
        assert len(plan.specs) == 4

    def test_build_plan_dependencies_forecast(self):
        o = self._orch()
        plan = o._build_plan(self._full_objective())
        spec = plan.get_spec("ForecastAgent")
        assert spec is not None
        assert "MarketDataAgent" in spec.dependencies

    def test_build_plan_skip_condition_options(self):
        o = self._orch()
        plan = o._build_plan(self._full_objective())
        spec = plan.get_spec("OptionsFlowAgent")
        assert spec is not None
        assert spec.skip_condition == GapType.NO_OPTIONS_DATA


# ---------------------------------------------------------------------------
# OrchestrationPlan method tests
# ---------------------------------------------------------------------------


class TestOrchestrationPlan:
    def _full_plan(self) -> OrchestrationPlan:
        o = _make_orchestrator()
        req = AnalysisRequest(symbol="NVDA", focus=AnalysisFocus.FULL_ANALYSIS)
        obj = o._determine_objective(req)
        return o._build_plan(obj)

    def test_plan_ready_specs_initial(self):
        plan = self._full_plan()
        ready = plan.ready_specs(completed=set(), skipped=set())
        names = {s.agent_name for s in ready}
        assert names == {"MarketDataAgent"}

    def test_plan_ready_specs_after_md(self):
        plan = self._full_plan()
        ready = plan.ready_specs(completed={"MarketDataAgent"}, skipped=set())
        names = {s.agent_name for s in ready}
        # Priority 1 agents that only depend on MarketDataAgent
        assert "TechnicalAnalysisAgent" in names
        assert "OptionsFlowAgent" in names

    def test_plan_is_complete_all_done(self):
        plan = self._full_plan()
        for spec in plan.specs:
            plan.mark_done(spec.agent_name)
        assert plan.is_complete()

    def test_plan_is_complete_pending_exists(self):
        plan = self._full_plan()
        # Mark all done except one
        for spec in plan.specs[:-1]:
            plan.mark_done(spec.agent_name)
        assert not plan.is_complete()


# ---------------------------------------------------------------------------
# Skip condition tests
# ---------------------------------------------------------------------------


class TestSkipConditions:
    def test_skip_applied_when_gap_present(self):
        """NO_OPTIONS_DATA gap present → OptionsFlowAgent should be skipped in execute loop."""
        o = _make_orchestrator()
        req = AnalysisRequest(symbol="NVDA", focus=AnalysisFocus.FULL_ANALYSIS)
        obj = o._determine_objective(req)
        plan = o._build_plan(obj)
        session = _make_session()

        # Pre-seed a NO_OPTIONS_DATA gap
        conclusions = ConclusionSet(open_questions=[])
        conclusions.add_gap(
            InformationGap(
                gap_id="NO_OPTIONS_DATA_001",
                gap_type=GapType.NO_OPTIONS_DATA,
                description="Test gap",
                severity=GapSeverity.DEGRADING,
            )
        )

        current_gap_types = {g.gap_type for g in conclusions.gaps}
        options_spec = plan.get_spec("OptionsFlowAgent")
        assert options_spec is not None

        # Simulate the skip logic
        if options_spec.skip_condition and options_spec.skip_condition in current_gap_types:
            plan.mark_skipped("OptionsFlowAgent", "gap: no_options_data")

        assert options_spec.status == AgentSpecStatus.SKIPPED


# ---------------------------------------------------------------------------
# Gap detection tests
# ---------------------------------------------------------------------------


class TestGapDetection:
    def _orch(self) -> MultiAgentOrchestrator:
        return _make_orchestrator()

    def _plan_and_session(self, focus=AnalysisFocus.FULL_ANALYSIS):
        o = self._orch()
        req = AnalysisRequest(symbol="NVDA", focus=focus)
        obj = o._determine_objective(req)
        plan = o._build_plan(obj)
        session = _make_session()
        return o, plan, session

    def test_gap_no_options(self):
        """MarketDataReport with no options chain → NO_OPTIONS_DATA gap."""
        o, plan, session = self._plan_and_session()
        md = MarketDataReport(
            symbol="NVDA",
            agent_name="MarketDataAgent",
            ohlcv_bars=[{"close": 130.0}] * 90,
            options_chain={},  # empty → has_options = False
        )
        conclusions = ConclusionSet()
        gaps = o._detect_gaps({"market_data": md}, conclusions, session, plan)
        gap_types = {g.gap_type for g in gaps}
        assert GapType.NO_OPTIONS_DATA in gap_types

    def test_gap_insufficient_history_blocking(self):
        """bar_count=5 → BLOCKING INSUFFICIENT_HISTORY gap."""
        o, plan, session = self._plan_and_session()
        bars = [{"close": 130.0 + i} for i in range(5)]
        md = MarketDataReport(
            symbol="NVDA",
            agent_name="MarketDataAgent",
            ohlcv_bars=bars,
        )
        conclusions = ConclusionSet()
        gaps = o._detect_gaps({"market_data": md}, conclusions, session, plan)
        hist_gaps = [g for g in gaps if g.gap_type == GapType.INSUFFICIENT_HISTORY]
        assert hist_gaps
        assert hist_gaps[0].severity == GapSeverity.BLOCKING

    def test_gap_insufficient_history_degrading(self):
        """bar_count=20 → DEGRADING INSUFFICIENT_HISTORY gap."""
        o, plan, session = self._plan_and_session()
        bars = [{"close": 130.0 + i} for i in range(20)]
        md = MarketDataReport(
            symbol="NVDA",
            agent_name="MarketDataAgent",
            ohlcv_bars=bars,
        )
        conclusions = ConclusionSet()
        gaps = o._detect_gaps({"market_data": md}, conclusions, session, plan)
        hist_gaps = [g for g in gaps if g.gap_type == GapType.INSUFFICIENT_HISTORY]
        assert hist_gaps
        assert hist_gaps[0].severity == GapSeverity.DEGRADING

    def test_gap_agent_failure_required(self):
        """Required spec failed → BLOCKING AGENT_FAILURE gap."""
        o, plan, session = self._plan_and_session()
        plan.mark_failed("MarketDataAgent", "fetch error")
        conclusions = ConclusionSet()
        gaps = o._detect_gaps({}, conclusions, session, plan)
        failure_gaps = [g for g in gaps if g.gap_type == GapType.AGENT_FAILURE]
        blocking = [g for g in failure_gaps if g.severity == GapSeverity.BLOCKING]
        assert blocking

    def test_gap_agent_failure_optional(self):
        """Optional spec failed → DEGRADING AGENT_FAILURE gap.

        Uses WEEKLY_PRICE_TARGET where StrategyAgent is optional.
        """
        # In WEEKLY_PRICE_TARGET, StrategyAgent is optional
        o, plan, session = self._plan_and_session(focus=AnalysisFocus.WEEKLY_PRICE_TARGET)
        spec = plan.get_spec("StrategyAgent")
        assert spec is not None
        assert spec.is_optional, "StrategyAgent must be optional in WEEKLY_PRICE_TARGET"
        plan.mark_failed("StrategyAgent", "strategy error")
        conclusions = ConclusionSet()
        gaps = o._detect_gaps({}, conclusions, session, plan)
        failure_gaps = [g for g in gaps if g.gap_type == GapType.AGENT_FAILURE]
        degrading = [
            g for g in failure_gaps
            if g.severity == GapSeverity.DEGRADING
            and "StrategyAgent" in g.affected_agents
        ]
        assert degrading

    def test_gap_low_confidence(self):
        """Forecast confidence 0.30 → ACCEPTABLE LOW_CONFIDENCE gap."""
        o, plan, session = self._plan_and_session()
        forecast = _make_forecast(confidence_5d=0.30)
        conclusions = ConclusionSet()
        gaps = o._detect_gaps({"forecast": forecast}, conclusions, session, plan)
        lc_gaps = [g for g in gaps if g.gap_type == GapType.LOW_CONFIDENCE]
        assert lc_gaps
        assert lc_gaps[0].severity == GapSeverity.ACCEPTABLE


# ---------------------------------------------------------------------------
# Conclusion extraction tests
# ---------------------------------------------------------------------------


def _make_forecast(confidence_5d: float = 0.65) -> ForecastReport:
    return ForecastReport(
        symbol="NVDA",
        agent_name="ForecastAgent",
        bias_5d=AgentSignal.BULLISH,
        bias_10d=AgentSignal.MILDLY_BULLISH,
        confidence_5d=confidence_5d,
        confidence_10d=0.55,
        price_targets=PriceTargets(
            point_estimate=135.0,
            range_1sigma_low=130.0,
            range_1sigma_high=140.0,
            range_2sigma_low=125.0,
            range_2sigma_high=145.0,
            bull_invalidation=125.0,
            bear_invalidation=145.0,
        ),
        contributions=SignalContributions(),
    )


class TestConclusionExtraction:
    def _orch(self) -> MultiAgentOrchestrator:
        return _make_orchestrator()

    def test_extract_conclusions_technical(self):
        o = self._orch()
        report = TechnicalReport(
            symbol="NVDA",
            agent_name="TechnicalAnalysisAgent",
            interpretation=TechnicalInterpretation(
                bias=AgentSignal.BULLISH,
                raw_score=0.6,
            ),
        )
        conclusions = o._extract_conclusions("TechnicalAnalysisAgent", report)
        assert len(conclusions) >= 1
        all_tags = [t for c in conclusions for t in c.tags]
        assert "technical" in all_tags

    def test_extract_conclusions_forecast(self):
        o = self._orch()
        forecast = _make_forecast()
        conclusions = o._extract_conclusions("ForecastAgent", forecast)
        assert len(conclusions) >= 1
        all_tags = [t for c in conclusions for t in c.tags]
        assert "directional" in all_tags

    def test_extract_conclusions_risk_high_flag(self):
        o = self._orch()
        report = RiskReport(
            symbol="NVDA",
            agent_name="RiskAgent",
            risk_flags=[
                RiskFlag(
                    flag_type=RiskFlagType.HIGH_IV_ENVIRONMENT,
                    severity=RiskSeverity.HIGH,
                    description="IV is elevated",
                    mitigation="Reduce position size",
                )
            ],
            overall_risk_level=RiskSeverity.HIGH,
        )
        conclusions = o._extract_conclusions("RiskAgent", report)
        assert len(conclusions) >= 1
        all_tags = [t for c in conclusions for t in c.tags]
        assert "risk" in all_tags


# ---------------------------------------------------------------------------
# Follow-up scheduling tests
# ---------------------------------------------------------------------------


class TestFollowUpScheduling:
    def _orch(self) -> MultiAgentOrchestrator:
        return _make_orchestrator()

    def test_followup_retry_optional(self):
        """Failed optional agent with invocation_count < max_retries → retry spec added.

        Uses WEEKLY_PRICE_TARGET where StrategyAgent is optional.
        """
        o = self._orch()
        req = AnalysisRequest(symbol="NVDA", focus=AnalysisFocus.WEEKLY_PRICE_TARGET)
        obj = o._determine_objective(req)
        plan = o._build_plan(obj)
        assert plan.get_spec("StrategyAgent").is_optional, "StrategyAgent must be optional"
        # Mark optional StrategyAgent as failed
        plan.mark_failed("StrategyAgent", "timeout")

        gap = InformationGap(
            gap_id="AGENT_FAILURE_STRATEGYAGENT_001",
            gap_type=GapType.AGENT_FAILURE,
            description="StrategyAgent failed",
            severity=GapSeverity.DEGRADING,
            affected_agents=["StrategyAgent"],
        )
        follow_ups = o._plan_followups([gap], {}, plan)
        assert any(fs.agent_name == "StrategyAgent" for fs in follow_ups)

    def test_followup_no_retry_required(self):
        """Required agent failed → no retry spec (only optional agents get retried)."""
        o = self._orch()
        req = AnalysisRequest(symbol="NVDA", focus=AnalysisFocus.FULL_ANALYSIS)
        obj = o._determine_objective(req)
        plan = o._build_plan(obj)
        plan.mark_failed("MarketDataAgent", "fetch error")

        gap = InformationGap(
            gap_id="AGENT_FAILURE_MARKETDATAAGENT_001",
            gap_type=GapType.AGENT_FAILURE,
            description="MarketDataAgent failed",
            severity=GapSeverity.BLOCKING,
            affected_agents=["MarketDataAgent"],
        )
        follow_ups = o._plan_followups([gap], {}, plan)
        # MarketDataAgent is required, not optional → no retry
        assert not any(fs.agent_name == "MarketDataAgent" for fs in follow_ups)


# ---------------------------------------------------------------------------
# ConclusionSet tests
# ---------------------------------------------------------------------------


class TestConclusionSet:
    def test_conclusion_set_add_and_get(self):
        cs = ConclusionSet()
        c = Conclusion(
            source_agent="TechnicalAnalysisAgent",
            claim="Bullish trend",
            epistemic_label=EpistemicLabel.INFERENCE,
            confidence=0.7,
            tags=["technical"],
        )
        cs.add(c)
        results = cs.get_by_agent("TechnicalAnalysisAgent")
        assert len(results) == 1
        assert results[0].claim == "Bullish trend"

    def test_conclusion_set_blocking_gaps(self):
        cs = ConclusionSet()
        cs.add_gap(InformationGap(
            gap_id="GAP_001", gap_type=GapType.AGENT_FAILURE,
            description="agent failed", severity=GapSeverity.BLOCKING,
        ))
        cs.add_gap(InformationGap(
            gap_id="GAP_002", gap_type=GapType.LOW_CONFIDENCE,
            description="low conf", severity=GapSeverity.ACCEPTABLE,
        ))
        blocking = cs.get_blocking_gaps()
        assert len(blocking) == 1
        assert blocking[0].gap_id == "GAP_001"

    def test_conclusion_set_has_resolvable(self):
        cs = ConclusionSet()
        cs.add_gap(InformationGap(
            gap_id="GAP_001", gap_type=GapType.AGENT_FAILURE,
            description="agent failed", severity=GapSeverity.BLOCKING,
            resolution_agent="RetryAgent",
        ))
        assert cs.has_resolvable_gaps()

    def test_conclusion_set_summary(self):
        cs = ConclusionSet()
        cs.add(Conclusion(
            source_agent="ForecastAgent",
            claim="Bullish",
            epistemic_label=EpistemicLabel.INFERENCE,
            confidence=0.6,
        ))
        summary = cs.summary()
        assert len(summary) > 0
        assert "conclusion" in summary.lower()


# ---------------------------------------------------------------------------
# End-to-end pipeline tests
# ---------------------------------------------------------------------------


class TestFullPipeline:
    def test_full_pipeline_full_analysis(self):
        """End-to-end FULL_ANALYSIS → result.final_report is not None."""
        o = _make_orchestrator()
        result = o.analyze("NVDA")
        assert result.final_report is not None
        assert isinstance(result.final_report, FinalReport)

    def test_full_pipeline_technical_only(self):
        """TECHNICAL_ONLY → OptionsFlowAgent not in agents_run."""
        o = _make_orchestrator()
        result = o.analyze(
            AnalysisRequest(symbol="NVDA", focus=AnalysisFocus.TECHNICAL_ONLY)
        )
        assert "OptionsFlowAgent" not in result.agents_run

    def test_result_agents_run(self):
        """agents_run count matches specs with DONE status."""
        o = _make_orchestrator()
        result = o.analyze("NVDA")
        done_count = sum(
            1 for s in result.plan.specs if s.status == AgentSpecStatus.DONE
        )
        assert len(result.agents_run) == done_count

    def test_result_agents_skipped(self):
        """agents_skipped reflects specs with SKIPPED status."""
        o = _make_orchestrator()
        result = o.analyze("NVDA")
        skipped_count = sum(
            1 for s in result.plan.specs if s.status == AgentSpecStatus.SKIPPED
        )
        assert len(result.agents_skipped) == skipped_count

    def test_decision_log_nonempty(self):
        """decision_log has ≥3 entries after analyze()."""
        o = _make_orchestrator()
        result = o.analyze("NVDA")
        assert len(result.decision_log) >= 3

    def test_decision_log_has_synthesize(self):
        """decision_log contains 'synthesize' and ends with 'build_memory'."""
        o = _make_orchestrator()
        result = o.analyze("NVDA")
        types = [d.decision_type for d in result.decision_log]
        assert "synthesize" in types
        assert result.decision_log[-1].decision_type == "build_memory"
