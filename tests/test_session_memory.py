"""Tests for session memory: AnalysisMemory models, MemoryStore, and orchestrator integration.

All tests are offline — no yfinance, no network calls.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

from nvda_agent.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel
from nvda_agent.multi_agent.schemas.forecast import ForecastReport, PriceTargets, SignalContributions
from nvda_agent.multi_agent.schemas.market_data import DataQualityReport, MarketDataReport
from nvda_agent.multi_agent.schemas.options import OptionsFlowReport, OptionsInterpretation, OptionsSnapshot
from nvda_agent.multi_agent.schemas.plan import AgentPlan, EvidenceItem, NextStepType
from nvda_agent.multi_agent.schemas.positioning import MMPositioningReport, PositioningModel
from nvda_agent.multi_agent.schemas.risk import RiskFlag, RiskFlagType, RiskReport, RiskSeverity
from nvda_agent.multi_agent.schemas.session import AnalysisSession, DisagreementRecord, DisagreementType
from nvda_agent.multi_agent.schemas.technical import TechnicalInterpretation, TechnicalReport, TechnicalSignalSet
from nvda_agent.multi_agent.schemas.memory import (
    AgentHypothesis,
    AgentOutputSummary,
    AnalysisMemory,
    OptionsContext,
    PriceContext,
    SynthesizedView,
    TechnicalLevels,
    UnresolvedQuestion,
)
from nvda_agent.multi_agent.memory_store import MemoryStore
from nvda_agent.multi_agent.schemas.orchestration import ConclusionSet


# ---------------------------------------------------------------------------
# Shared fixtures and factories
# ---------------------------------------------------------------------------

_NOW = datetime(2024, 3, 15, 12, 0, 0, tzinfo=timezone.utc)


def _make_market_data(spot: float = 130.0) -> MarketDataReport:
    return MarketDataReport(
        agent_name="MarketDataAgent",
        symbol="NVDA",
        generated_at=_NOW,
        spot_price=spot,
        risk_free_rate=0.053,
        data_quality=DataQualityReport(
            ohlcv_bars_count=90,
            ohlcv_quality="good",
            options_expirations=3,
            options_contracts=42,
            options_quality="good",
            risk_free_rate_available=True,
        ),
        options_chain={
            "contracts_by_expiration": {
                "2024-03-22": [],
                "2024-03-29": [],
                "2024-04-19": [],
            }
        },
        confidence=ConfidenceScore.high(),
        signal=AgentSignal.INCONCLUSIVE,
    )


def _make_technical(spot: float = 130.0) -> TechnicalReport:
    return TechnicalReport(
        agent_name="TechnicalAnalysisAgent",
        symbol="NVDA",
        generated_at=_NOW,
        confidence=ConfidenceScore.medium(),
        signal=AgentSignal.BULLISH,
        signals=TechnicalSignalSet(
            close=spot,
            ema9=131.0,
            ema21=129.0,
            ema50=125.0,
            ema200=110.0,
            vwap=129.5,
            atr14=3.5,
            support_levels=[120.0, 115.0],
            resistance_levels=[135.0, 140.0],
            pivot=127.5,
            market_regime="trending",
        ),
        interpretation=TechnicalInterpretation(
            bias=AgentSignal.BULLISH,
            raw_score=0.65,
            key_findings=["EMA9 above EMA21", "RSI 65 bullish", "MACD cross"],
        ),
    )


def _make_options(spot: float = 130.0) -> OptionsFlowReport:
    return OptionsFlowReport(
        agent_name="OptionsFlowAgent",
        symbol="NVDA",
        generated_at=_NOW,
        confidence=ConfidenceScore.medium(),
        signal=AgentSignal.MILDLY_BULLISH,
        snapshot=OptionsSnapshot(
            spot_price=spot,
            max_pain=128.0,
            call_wall=135.0,
            put_wall=125.0,
            gamma_flip=127.0,
            atm_iv=0.42,
            weekly_expected_move=4.5,
            iv_environment="normal",
            oi_skew_interpretation="balanced",
        ),
        interpretation=OptionsInterpretation(
            bias=AgentSignal.MILDLY_BULLISH,
            key_findings=["Max pain 128", "Call wall 135", "Balanced OI"],
            iv_environment="normal",
        ),
    )


def _make_positioning(spot: float = 130.0) -> MMPositioningReport:
    return MMPositioningReport(
        agent_name="MarketMakerPositioningAgent",
        symbol="NVDA",
        generated_at=_NOW,
        confidence=ConfidenceScore.medium(),
        signal=AgentSignal.NEUTRAL,
        positioning=PositioningModel(
            gamma_regime="positive_gamma",
            dealer_spot_hedge_bias=AgentSignal.NEUTRAL,
            squeeze_risk=0.15,
            pinning_probability=0.55,
            expected_move_amplification=0.9,
            key_strikes=[127.0, 130.0, 135.0],
            reasoning=["Positive GEX stabilises", "Low squeeze risk", "Pin near 130"],
        ),
    )


def _make_forecast(spot: float = 130.0) -> ForecastReport:
    return ForecastReport(
        agent_name="ForecastAgent",
        symbol="NVDA",
        generated_at=_NOW,
        confidence=ConfidenceScore.medium(),
        signal=AgentSignal.BULLISH,
        bias_5d=AgentSignal.BULLISH,
        bias_10d=AgentSignal.MILDLY_BULLISH,
        confidence_5d=0.62,
        confidence_10d=0.50,
        price_targets=PriceTargets(
            point_estimate=133.0,
            range_1sigma_low=128.0,
            range_1sigma_high=138.0,
            range_2sigma_low=123.0,
            range_2sigma_high=143.0,
            bull_invalidation=123.0,
            bear_invalidation=140.0,
        ),
        contributions=SignalContributions(composite_score=0.35),
        bull_case="EMA stack intact with momentum continuation",
        bear_case="Break below 125 invalidates bull thesis",
        invalidation_triggers=["Close below 125", "VIX spike above 30"],
    )


def _make_risk() -> RiskReport:
    return RiskReport(
        agent_name="RiskAgent",
        symbol="NVDA",
        generated_at=_NOW,
        confidence=ConfidenceScore.medium(),
        signal=AgentSignal.NEUTRAL,
        risk_flags=[
            RiskFlag(
                flag_type=RiskFlagType.HIGH_IV_ENVIRONMENT,
                severity=RiskSeverity.MEDIUM,
                description="IV elevated at 42%",
                mitigation="Use defined-risk structures",
            ),
            RiskFlag(
                flag_type=RiskFlagType.REGIME_UNCERTAINTY,
                severity=RiskSeverity.LOW,
                description="Regime transition possible",
                mitigation="Reduce position size",
            ),
        ],
        overall_risk_level=RiskSeverity.MEDIUM,
    )


def _make_plan(agent_name: str, hyp: str = "Stock likely bullish") -> AgentPlan:
    return AgentPlan(
        agent_name=agent_name,
        symbol="NVDA",
        current_hypothesis=hyp,
        required_evidence=[
            EvidenceItem(description="RSI reading", source="compute_rsi"),
        ],
        evidence_obtained=[
            EvidenceItem(
                description="RSI reading",
                source="compute_rsi",
                obtained=True,
                value_summary="65.3",
            ),
            EvidenceItem(
                description="EMA stack",
                source="compute_ema",
                obtained=True,
                value_summary=None,  # should be excluded from key_evidence
            ),
        ],
        gaps_identified=[],
        confidence_level=0.8,
        next_step="Emit final output",
        next_step_type=NextStepType.CONCLUDE,
    )


def _make_full_outputs() -> dict:
    md = _make_market_data()
    ta = _make_technical()
    ta.plan = _make_plan("TechnicalAnalysisAgent", "NVDA in uptrend")
    opts = _make_options()
    pos = _make_positioning()
    fc = _make_forecast()
    rk = _make_risk()
    return {
        "market_data": md,
        "MarketDataAgent": md,
        "technical": ta,
        "TechnicalAnalysisAgent": ta,
        "options": opts,
        "OptionsFlowAgent": opts,
        "positioning": pos,
        "MarketMakerPositioningAgent": pos,
        "forecast": fc,
        "ForecastAgent": fc,
        "risk": rk,
        "RiskAgent": rk,
    }


def _make_conclusions(open_q: list[str] | None = None) -> ConclusionSet:
    cs = ConclusionSet()
    questions = open_q if open_q is not None else ["Will NVDA hold 125?", "Is gamma squeeze likely?"]
    for q in questions:
        cs.open_questions.append(q)
    return cs


def _make_session() -> AnalysisSession:
    return AnalysisSession(symbol="NVDA", horizon_days=5)


# ===========================================================================
# TestAnalysisMemoryModels — serialisation round-trips
# ===========================================================================


class TestAnalysisMemoryModels:
    def test_price_context_roundtrip(self):
        pc = PriceContext(
            spot=130.0,
            risk_free_rate=0.053,
            bar_count=90,
            weekly_expected_move=4.5,
            vwap=129.5,
        )
        assert PriceContext.model_validate_json(pc.model_dump_json()) == pc

    def test_technical_levels_roundtrip(self):
        tl = TechnicalLevels(
            support_levels=[120.0, 115.0],
            resistance_levels=[135.0, 140.0],
            pivot=127.5,
            ema9=131.0,
            ema21=129.0,
            ema50=125.0,
            ema200=110.0,
            atr14=3.5,
            market_regime="trending",
        )
        assert TechnicalLevels.model_validate_json(tl.model_dump_json()) == tl

    def test_options_context_roundtrip(self):
        oc = OptionsContext(
            selected_expirations=["2024-03-22", "2024-03-29"],
            key_strikes=[125.0, 127.0, 128.0, 130.0, 135.0],
            max_pain=128.0,
            call_wall=135.0,
            put_wall=125.0,
            gamma_flip=127.0,
            atm_iv=0.42,
            iv_environment="normal",
            oi_skew="balanced",
        )
        assert OptionsContext.model_validate_json(oc.model_dump_json()) == oc

    def test_synthesized_view_roundtrip(self):
        sv = SynthesizedView(
            bias=AgentSignal.BULLISH,
            confidence=0.62,
            bull_case="EMA stack intact",
            bear_case="Break below 125",
            price_target=133.0,
            range_low=128.0,
            range_high=138.0,
            invalidation_triggers=["Close below 125"],
            horizon_days=5,
        )
        assert SynthesizedView.model_validate_json(sv.model_dump_json()) == sv

    def test_analysis_memory_to_from_json(self):
        mem = AnalysisMemory(
            ticker="NVDA",
            session_id="abc-123",
            horizon_days=5,
            created_at=_NOW,
            updated_at=_NOW,
            price_context=PriceContext(spot=130.0, risk_free_rate=0.053, bar_count=90),
            synthesized_view=SynthesizedView(
                bias=AgentSignal.BULLISH,
                confidence=0.62,
                horizon_days=5,
            ),
        )
        json_str = mem.to_json()
        restored = AnalysisMemory.from_json(json_str)
        assert restored.ticker == mem.ticker
        assert restored.price_context is not None
        assert restored.price_context.spot == 130.0
        assert restored.synthesized_view is not None
        assert restored.synthesized_view.bias == AgentSignal.BULLISH

    def test_analysis_memory_minimal_valid(self):
        """Only required fields — no crash."""
        mem = AnalysisMemory(
            ticker="TSLA",
            session_id="x",
            created_at=_NOW,
            updated_at=_NOW,
        )
        restored = AnalysisMemory.from_json(mem.to_json())
        assert restored.ticker == "TSLA"
        assert restored.price_context is None
        assert restored.hypotheses == []
        assert restored.unresolved_questions == []


# ===========================================================================
# TestFromOutputs — extraction logic
# ===========================================================================


class TestFromOutputs:
    def _build(self, outputs=None, session=None, conclusions=None, horizon_days=5):
        return AnalysisMemory.from_outputs(
            ticker="NVDA",
            session_id="test-session",
            horizon_days=horizon_days,
            outputs=outputs or _make_full_outputs(),
            session=session or _make_session(),
            conclusions=conclusions or _make_conclusions(),
        )

    def test_price_context_populated(self):
        mem = self._build()
        assert mem.price_context is not None
        assert mem.price_context.spot == 130.0
        assert mem.price_context.risk_free_rate == pytest.approx(0.053)
        assert mem.price_context.bar_count == 90

    def test_price_context_includes_vwap(self):
        mem = self._build()
        assert mem.price_context is not None
        assert mem.price_context.vwap == pytest.approx(129.5)

    def test_price_context_includes_weekly_expected_move(self):
        mem = self._build()
        assert mem.price_context is not None
        assert mem.price_context.weekly_expected_move == pytest.approx(4.5)

    def test_technical_levels_populated(self):
        mem = self._build()
        assert mem.technical_levels is not None
        assert mem.technical_levels.ema9 == pytest.approx(131.0)
        assert mem.technical_levels.ema200 == pytest.approx(110.0)
        assert mem.technical_levels.atr14 == pytest.approx(3.5)
        assert mem.technical_levels.market_regime == "trending"
        assert 120.0 in mem.technical_levels.support_levels
        assert 135.0 in mem.technical_levels.resistance_levels
        assert mem.technical_levels.pivot == pytest.approx(127.5)

    def test_options_context_populated(self):
        mem = self._build()
        assert mem.options_context is not None
        assert mem.options_context.max_pain == pytest.approx(128.0)
        assert mem.options_context.call_wall == pytest.approx(135.0)
        assert mem.options_context.put_wall == pytest.approx(125.0)
        assert mem.options_context.gamma_flip == pytest.approx(127.0)
        assert mem.options_context.atm_iv == pytest.approx(0.42)
        assert mem.options_context.iv_environment == "normal"
        assert mem.options_context.oi_skew == "balanced"

    def test_options_key_strikes_deduped_sorted(self):
        """max_pain, call_wall, put_wall, gamma_flip + positioning.key_strikes → deduped + sorted."""
        mem = self._build()
        assert mem.options_context is not None
        ks = mem.options_context.key_strikes
        assert ks == sorted(set(ks)), "key_strikes must be sorted and deduplicated"
        # The positioning has 127.0, 130.0, 135.0 and options snap has 125, 127, 128, 135
        assert 127.0 in ks
        assert 135.0 in ks
        # 127 appears in both snap and positioning but should only appear once
        assert ks.count(127.0) == 1

    def test_options_expirations_extracted(self):
        mem = self._build()
        assert mem.options_context is not None
        exps = mem.options_context.selected_expirations
        assert "2024-03-22" in exps
        assert "2024-03-29" in exps
        assert "2024-04-19" in exps

    def test_agent_hypotheses_one_per_agent(self):
        """Each unique agent object with a plan.current_hypothesis → one AgentHypothesis."""
        outputs = _make_full_outputs()
        # Attach plan to technical only
        mem = AnalysisMemory.from_outputs(
            ticker="NVDA",
            session_id="s1",
            horizon_days=5,
            outputs=outputs,
            session=_make_session(),
            conclusions=_make_conclusions(),
        )
        # technical has plan from _make_full_outputs
        hyp_agents = {h.agent_name for h in mem.hypotheses}
        assert "TechnicalAnalysisAgent" in hyp_agents
        # Each agent appears at most once (dedup by object identity)
        agent_names = [h.agent_name for h in mem.hypotheses]
        assert len(agent_names) == len(set(agent_names)), "Duplicate hypotheses detected"

    def test_agent_hypotheses_key_evidence_filters_none(self):
        """EvidenceItems with value_summary=None are excluded from key_evidence."""
        outputs = _make_full_outputs()
        mem = AnalysisMemory.from_outputs(
            ticker="NVDA",
            session_id="s1",
            horizon_days=5,
            outputs=outputs,
            session=_make_session(),
            conclusions=_make_conclusions(),
        )
        ta_hyp = next(
            (h for h in mem.hypotheses if h.agent_name == "TechnicalAnalysisAgent"),
            None,
        )
        assert ta_hyp is not None
        # "65.3" should be included; None value_summary excluded
        assert "65.3" in ta_hyp.key_evidence
        assert len(ta_hyp.key_evidence) == 1

    def test_agent_summaries_signal_and_findings(self):
        mem = self._build()
        names = {s.agent_name for s in mem.agent_summaries}
        assert "TechnicalAnalysisAgent" in names
        assert "OptionsFlowAgent" in names
        assert "MarketMakerPositioningAgent" in names
        assert "RiskAgent" in names
        assert "ForecastAgent" in names

        ta_summary = next(s for s in mem.agent_summaries if s.agent_name == "TechnicalAnalysisAgent")
        assert ta_summary.signal == AgentSignal.BULLISH
        assert len(ta_summary.key_findings) > 0
        assert "EMA9 above EMA21" in ta_summary.key_findings

    def test_agent_summaries_forecast_findings_format(self):
        mem = self._build()
        fc_summary = next(s for s in mem.agent_summaries if s.agent_name == "ForecastAgent")
        assert any("bullish" in f.lower() or "62%" in f for f in fc_summary.key_findings)

    def test_synthesized_view_from_forecast(self):
        mem = self._build()
        assert mem.synthesized_view is not None
        assert mem.synthesized_view.bias == AgentSignal.BULLISH
        assert mem.synthesized_view.confidence == pytest.approx(0.62)
        assert mem.synthesized_view.price_target == pytest.approx(133.0)
        assert mem.synthesized_view.range_low == pytest.approx(128.0)
        assert mem.synthesized_view.range_high == pytest.approx(138.0)
        assert "Close below 125" in mem.synthesized_view.invalidation_triggers
        assert mem.synthesized_view.horizon_days == 5

    def test_unresolved_from_open_questions(self):
        cs = _make_conclusions(open_q=["Will NVDA hold 125?"])
        mem = self._build(conclusions=cs)
        questions = [uq.question for uq in mem.unresolved_questions]
        assert "Will NVDA hold 125?" in questions
        q = next(uq for uq in mem.unresolved_questions if uq.question == "Will NVDA hold 125?")
        assert q.raised_by == "orchestrator"
        assert q.priority == "medium"

    def test_unresolved_from_disagreements(self):
        session = _make_session()
        session.add_disagreement(
            DisagreementRecord(
                disagreement_type=DisagreementType.DIRECTIONAL,
                agent_a="TechnicalAnalysisAgent",
                agent_b="OptionsFlowAgent",
                description="TA bullish, Options bearish",
                resolved=False,
            )
        )
        mem = self._build(session=session)
        high_q = [uq for uq in mem.unresolved_questions if uq.priority == "high"]
        assert len(high_q) >= 1
        assert "TechnicalAnalysisAgent/OptionsFlowAgent" in high_q[0].raised_by

    def test_unresolved_resolved_disagreements_excluded(self):
        """Resolved disagreements should NOT appear in unresolved_questions."""
        session = _make_session()
        session.add_disagreement(
            DisagreementRecord(
                disagreement_type=DisagreementType.DIRECTIONAL,
                agent_a="TechnicalAnalysisAgent",
                agent_b="OptionsFlowAgent",
                description="TA vs Options directional conflict",
                resolved=True,
            )
        )
        mem = self._build(session=session)
        high_q = [uq for uq in mem.unresolved_questions if uq.priority == "high"]
        assert len(high_q) == 0

    def test_from_outputs_partial_no_crash(self):
        """Only market_data present — should not crash, just return minimal memory."""
        md = _make_market_data()
        outputs = {"market_data": md, "MarketDataAgent": md}
        mem = AnalysisMemory.from_outputs(
            ticker="NVDA",
            session_id="partial",
            horizon_days=5,
            outputs=outputs,
            session=_make_session(),
            conclusions=_make_conclusions([]),
        )
        assert mem.price_context is not None
        assert mem.price_context.spot == 130.0
        assert mem.technical_levels is None
        assert mem.options_context is None
        assert mem.synthesized_view is None
        assert mem.agent_summaries == []

    def test_from_outputs_empty_no_crash(self):
        """Empty outputs dict and empty conclusions — no crash, all optional fields None/empty."""
        mem = AnalysisMemory.from_outputs(
            ticker="NVDA",
            session_id="empty",
            horizon_days=5,
            outputs={},
            session=_make_session(),
            conclusions=_make_conclusions([]),  # explicitly empty
        )
        assert mem.price_context is None
        assert mem.technical_levels is None
        assert mem.options_context is None
        assert mem.hypotheses == []
        assert mem.agent_summaries == []
        assert mem.unresolved_questions == []
        assert mem.synthesized_view is None


# ===========================================================================
# TestMemoryStore — disk persistence
# ===========================================================================


class TestMemoryStore:
    def _make_memory(self, ticker: str = "NVDA", session_id: str | None = None) -> AnalysisMemory:
        return AnalysisMemory(
            ticker=ticker,
            session_id=session_id or str(uuid.uuid4()),
            horizon_days=5,
            created_at=_NOW,
            updated_at=_NOW,
            price_context=PriceContext(spot=130.0, risk_free_rate=0.053, bar_count=90),
            synthesized_view=SynthesizedView(
                bias=AgentSignal.BULLISH,
                confidence=0.62,
                horizon_days=5,
            ),
        )

    def test_save_creates_file(self, tmp_path: Path):
        store = MemoryStore(base_dir=tmp_path)
        mem = self._make_memory()
        path = store.save(mem)
        assert path.exists()
        assert path.suffix == ".json"
        assert path.parent.name == "NVDA"

    def test_load_roundtrip(self, tmp_path: Path):
        store = MemoryStore(base_dir=tmp_path)
        mem = self._make_memory(session_id="roundtrip-id")
        store.save(mem)
        loaded = store.load("NVDA", "roundtrip-id")
        assert loaded.ticker == "NVDA"
        assert loaded.session_id == "roundtrip-id"
        assert loaded.price_context is not None
        assert loaded.price_context.spot == 130.0
        assert loaded.synthesized_view is not None
        assert loaded.synthesized_view.bias == AgentSignal.BULLISH

    def test_load_latest_returns_most_recent(self, tmp_path: Path):
        store = MemoryStore(base_dir=tmp_path)
        mem1 = self._make_memory(session_id="old-session")
        mem2 = self._make_memory(session_id="new-session")
        store.save(mem1)
        # Small sleep to ensure different mtime
        import time; time.sleep(0.02)
        store.save(mem2)
        latest = store.load_latest("NVDA")
        assert latest is not None
        assert latest.session_id == "new-session"

    def test_list_sessions_metadata(self, tmp_path: Path):
        store = MemoryStore(base_dir=tmp_path)
        mem1 = self._make_memory("NVDA", "s1")
        mem2 = self._make_memory("NVDA", "s2")
        store.save(mem1)
        store.save(mem2)
        sessions = store.list_sessions("NVDA")
        assert len(sessions) == 2
        ids = {s["session_id"] for s in sessions}
        assert "s1" in ids
        assert "s2" in ids
        for s in sessions:
            assert s["ticker"] == "NVDA"
            assert s["created_at"] is not None
            assert s["bias"] == "bullish"
            assert s["confidence"] == pytest.approx(0.62)

    def test_list_sessions_all_tickers(self, tmp_path: Path):
        store = MemoryStore(base_dir=tmp_path)
        store.save(self._make_memory("NVDA", "s1"))
        store.save(self._make_memory("TSLA", "s2"))
        all_sessions = store.list_sessions()
        tickers = {s["ticker"] for s in all_sessions}
        assert "NVDA" in tickers
        assert "TSLA" in tickers

    def test_delete_removes_file(self, tmp_path: Path):
        store = MemoryStore(base_dir=tmp_path)
        mem = self._make_memory(session_id="to-delete")
        store.save(mem)
        result = store.delete("NVDA", "to-delete")
        assert result is True
        with pytest.raises(FileNotFoundError):
            store.load("NVDA", "to-delete")

    def test_delete_nonexistent_returns_false(self, tmp_path: Path):
        store = MemoryStore(base_dir=tmp_path)
        result = store.delete("NVDA", "does-not-exist")
        assert result is False

    def test_load_nonexistent_raises_file_not_found(self, tmp_path: Path):
        store = MemoryStore(base_dir=tmp_path)
        with pytest.raises(FileNotFoundError):
            store.load("NVDA", "no-such-session")

    def test_load_latest_no_sessions_returns_none(self, tmp_path: Path):
        store = MemoryStore(base_dir=tmp_path)
        result = store.load_latest("NVDA")
        assert result is None


# ===========================================================================
# TestSessionIntegration — orchestrator populates session.memory
# ===========================================================================


class TestSessionIntegration:
    @pytest.fixture
    def fake_result(self):
        """Build an OrchestrationResult using fake providers (no network)."""
        from tests.conftest import make_daily_bars, make_chain
        from nvda_agent.multi_agent.orchestrator import MultiAgentOrchestrator

        class _OHLCV:
            def fetch_bars(self, symbol, ticker, lookback_days=90):
                return make_daily_bars(90, 130.0)

            def fetch_context(self, symbols, lookback_days=30):
                return {s: make_daily_bars(30, 130.0) for s in symbols}

        class _Opts:
            def fetch_chain(self, symbol, expiration=None, max_expirations=4):
                return make_chain(130.0)

        class _Rate:
            def get_rate(self):
                return 0.053

        orchestrator = MultiAgentOrchestrator(
            ohlcv_provider=_OHLCV(),
            options_provider=_Opts(),
            rate_provider=_Rate(),
        )
        return orchestrator.analyze("NVDA")

    def test_orchestrator_populates_session_memory(self, fake_result):
        """After analyze(), session.memory is an AnalysisMemory instance."""
        mem = fake_result.session.memory
        assert mem is not None
        assert isinstance(mem, AnalysisMemory)

    def test_session_memory_ticker_matches_symbol(self, fake_result):
        mem = fake_result.session.memory
        assert mem.ticker == "NVDA"

    def test_session_memory_is_json_serialisable(self, fake_result):
        """to_json() / from_json() round-trip must succeed after a real analysis."""
        mem = fake_result.session.memory
        json_str = mem.to_json()
        restored = AnalysisMemory.from_json(json_str)
        assert restored.ticker == mem.ticker
        assert restored.session_id == mem.session_id
