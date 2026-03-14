"""Tests for cross-agent validation: ConsensusEngine, enhanced detector, resolver resolution.

All tests are offline — no real providers, no network calls.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from tests.conftest import make_chain, make_daily_bars
from gamma_mind.multi_agent.disagreement.consensus import ConsensusEngine
from gamma_mind.multi_agent.disagreement.detector import DisagreementDetector
from gamma_mind.multi_agent.disagreement.resolver import DisagreementResolver
from gamma_mind.multi_agent.orchestrator import MultiAgentOrchestrator, build_tool_registry
from gamma_mind.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel
from gamma_mind.multi_agent.schemas.forecast import ForecastReport, PriceTargets, SignalContributions
from gamma_mind.multi_agent.schemas.options import OptionsFlowReport, OptionsInterpretation, OptionsSnapshot
from gamma_mind.multi_agent.schemas.positioning import MMPositioningReport, PositioningModel
from gamma_mind.multi_agent.schemas.session import AnalysisSession, DisagreementRecord, DisagreementType
from gamma_mind.multi_agent.schemas.technical import (
    TechnicalInterpretation,
    TechnicalReport,
    TechnicalSignalSet,
)
from gamma_mind.multi_agent.schemas.validation import AgreementPoint, ConflictPoint, ValidationReport


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_session(symbol: str = "NVDA") -> AnalysisSession:
    return AnalysisSession(symbol=symbol)


def _make_tech(signal: AgentSignal, conf: float = 0.60) -> TechnicalReport:
    confidence = ConfidenceScore(
        value=conf,
        evidence_weight=conf,
        signal_alignment=conf,
        data_quality=conf,
    )
    signals = TechnicalSignalSet(close=130.0)
    interpretation = TechnicalInterpretation(
        bias=signal,
        raw_score=0.5,
        signal_agreement=0.7,
        score_components={},
        key_findings=[],
        contradicting_signals=[],
        confidence_capped=False,
        regime="trending_up",
    )
    return TechnicalReport(
        symbol="NVDA",
        epistemic_layer=EpistemicLabel.INFERENCE,
        agent_name="TechnicalAnalysisAgent",
        confidence=confidence,
        signal=signal,
        signals=signals,
        interpretation=interpretation,
    )


def _make_options(signal: AgentSignal, conf: float = 0.60, atm_iv: float = 0.35) -> OptionsFlowReport:
    confidence = ConfidenceScore(
        value=conf,
        evidence_weight=conf,
        signal_alignment=conf,
        data_quality=conf,
    )
    snapshot = OptionsSnapshot(
        max_pain=130.0,
        call_wall=140.0,
        put_wall=120.0,
        atm_iv=atm_iv,
        total_gex=1e6,
        gamma_flip=128.0,
        oi_skew_interpretation="balanced",
    )
    interpretation = OptionsInterpretation(
        bias=signal,
        composite_score=signal.magnitude(),
        iv_environment="elevated" if atm_iv > 0.40 else "normal",
        key_findings=[],
        contradicting_signals=[],
        expected_weekly_move=3.0,
        max_pain_distance_pct=0.5,
    )
    return OptionsFlowReport(
        symbol="NVDA",
        epistemic_layer=EpistemicLabel.INFERENCE,
        agent_name="OptionsFlowAgent",
        confidence=confidence,
        signal=signal,
        snapshot=snapshot,
        interpretation=interpretation,
    )


def _make_positioning(signal: AgentSignal, conf: float = 0.55) -> MMPositioningReport:
    confidence = ConfidenceScore(
        value=conf,
        evidence_weight=conf,
        signal_alignment=conf,
        data_quality=conf,
    )
    positioning = PositioningModel(
        gamma_regime="long_gamma",
        dealer_spot_hedge_bias=signal,
        squeeze_risk=0.20,
        pinning_probability=0.30,
        expected_move_amplification=1.0,
        regime_transition_risk=0.20,
        reasoning=["Synthetic test"],
    )
    return MMPositioningReport(
        symbol="NVDA",
        epistemic_layer=EpistemicLabel.INFERENCE,
        agent_name="MarketMakerPositioningAgent",
        confidence=confidence,
        signal=signal,
        positioning=positioning,
    )


def _make_forecast(signal: AgentSignal, conf_5d: float = 0.60) -> ForecastReport:
    confidence = ConfidenceScore(
        value=conf_5d,
        evidence_weight=0.8,
        signal_alignment=0.8,
        data_quality=0.8,
    )
    pt = PriceTargets(
        point_estimate=132.0,
        range_1sigma_low=127.0,
        range_1sigma_high=137.0,
        range_2sigma_low=122.0,
        range_2sigma_high=142.0,
        bull_invalidation=125.0,
        bear_invalidation=140.0,
    )
    contribs = SignalContributions(
        composite_score=signal.magnitude(),
    )
    return ForecastReport(
        symbol="NVDA",
        epistemic_layer=EpistemicLabel.INFERENCE,
        agent_name="ForecastAgent",
        confidence=confidence,
        signal=signal,
        bias_5d=signal,
        bias_10d=signal.step_toward_neutral(),
        confidence_5d=conf_5d,
        confidence_10d=conf_5d - 0.05,
        price_targets=pt,
        contributions=contribs,
        bull_case="Test bull",
        bear_case="Test bear",
    )


# ---------------------------------------------------------------------------
# ConsensusEngine tests
# ---------------------------------------------------------------------------


class TestConsensusEngine:
    def setup_method(self):
        self.engine = ConsensusEngine()

    def test_all_bullish_produces_bullish_consensus(self):
        session = _make_session()
        ta = _make_tech(AgentSignal.BULLISH, conf=0.65)
        op = _make_options(AgentSignal.BULLISH, conf=0.65)
        mm = _make_positioning(AgentSignal.MILDLY_BULLISH, conf=0.55)

        report = self.engine.synthesize(session, technical=ta, options=op, positioning=mm)

        assert report.symbol == "NVDA"
        assert AgentSignal(report.consensus_signal).is_bullish()
        assert report.consensus_confidence > 0.0
        assert report.weighted_composite_score > 0.0

    def test_all_bearish_produces_bearish_consensus(self):
        session = _make_session()
        ta = _make_tech(AgentSignal.BEARISH, conf=0.65)
        op = _make_options(AgentSignal.BEARISH, conf=0.65)

        report = self.engine.synthesize(session, technical=ta, options=op)

        assert AgentSignal(report.consensus_signal).is_bearish()
        assert report.weighted_composite_score < 0.0

    def test_conflicting_signals_reduce_confidence(self):
        session = _make_session()
        ta = _make_tech(AgentSignal.STRONGLY_BULLISH, conf=0.70)
        op = _make_options(AgentSignal.STRONGLY_BEARISH, conf=0.70)

        # Add a directional disagreement record
        session.add_disagreement(DisagreementRecord(
            disagreement_type=DisagreementType.DIRECTIONAL,
            agent_a="TechnicalAnalysisAgent",
            agent_b="OptionsFlowAgent",
            description="Opposite signals",
            confidence_penalty=0.10,
        ))

        report_conflict = self.engine.synthesize(session, technical=ta, options=op)

        # No disagreements session for comparison
        clean_session = _make_session()
        report_clean = self.engine.synthesize(clean_session, technical=ta, options=op)

        assert report_conflict.disagreement_penalty_applied > 0.0
        assert report_conflict.consensus_confidence <= report_clean.consensus_confidence

    def test_missing_agents_listed(self):
        session = _make_session()
        ta = _make_tech(AgentSignal.BULLISH)

        report = self.engine.synthesize(session, technical=ta)

        assert "TechnicalAnalysisAgent" in report.agents_considered
        assert "OptionsFlowAgent" in report.agents_missing
        assert "MarketMakerPositioningAgent" in report.agents_missing

    def test_no_agents_returns_neutral_or_inconclusive(self):
        session = _make_session()
        report = self.engine.synthesize(session)

        # With no agent inputs, composite = 0.0 → NEUTRAL; confidence floored at 0.10
        assert AgentSignal(report.consensus_signal).is_neutral()
        assert report.consensus_confidence <= 0.20
        assert report.total_evidence_weight == 0.0

    def test_signal_weights_populated(self):
        session = _make_session()
        ta = _make_tech(AgentSignal.BULLISH, conf=0.65)
        op = _make_options(AgentSignal.BULLISH, conf=0.60)

        report = self.engine.synthesize(session, technical=ta, options=op)

        assert len(report.signal_weights) >= 2
        for sw in report.signal_weights:
            assert sw.agent_name
            assert sw.confidence > 0.0
            assert sw.weight > 0.0

    def test_agreement_points_detected(self):
        session = _make_session()
        ta = _make_tech(AgentSignal.BULLISH, conf=0.65)
        op = _make_options(AgentSignal.MILDLY_BULLISH, conf=0.60)

        report = self.engine.synthesize(session, technical=ta, options=op)

        assert len(report.agreement_points) >= 1
        assert "TechnicalAnalysisAgent" in report.agreement_points[0].agents
        assert "OptionsFlowAgent" in report.agreement_points[0].agents

    def test_conflict_points_from_session_disagreements(self):
        session = _make_session()
        session.add_disagreement(DisagreementRecord(
            disagreement_type=DisagreementType.DIRECTIONAL,
            agent_a="TechnicalAnalysisAgent",
            agent_b="OptionsFlowAgent",
            description="Opposite signals",
            confidence_penalty=0.10,
        ))
        ta = _make_tech(AgentSignal.BULLISH)
        op = _make_options(AgentSignal.BEARISH)

        report = self.engine.synthesize(session, technical=ta, options=op)

        assert len(report.conflict_points) >= 1
        conflict_types = {cp.conflict_type for cp in report.conflict_points}
        assert "directional" in conflict_types

    def test_has_strong_consensus_property(self):
        session = _make_session()
        # Use high raw conf; ConfidenceScore.adjusted will reduce it but still above 0.60
        # when evidence_weight, signal_alignment, data_quality are all 1.0
        from gamma_mind.multi_agent.schemas.base import ConfidenceScore
        high_conf = ConfidenceScore(value=0.90, evidence_weight=1.0, signal_alignment=1.0, data_quality=1.0)
        ta = _make_tech(AgentSignal.BULLISH, conf=0.75)
        ta.confidence = high_conf
        op = _make_options(AgentSignal.BULLISH, conf=0.75)
        op.confidence = high_conf

        report = self.engine.synthesize(session, technical=ta, options=op)

        # consensus_confidence should exceed 0.60 with high adjusted confidence
        assert report.consensus_confidence >= 0.60
        assert report.has_strong_consensus is True

    def test_narrative_populated(self):
        session = _make_session()
        ta = _make_tech(AgentSignal.BULLISH)

        report = self.engine.synthesize(session, technical=ta)

        assert len(report.validation_narrative) > 20


# ---------------------------------------------------------------------------
# Enhanced DetectorTests (new agent pair checks)
# ---------------------------------------------------------------------------


class TestEnhancedDetector:
    def setup_method(self):
        self.detector = DisagreementDetector()

    def test_technical_vs_positioning_directional_conflict(self):
        session = _make_session()
        # Use conf=0.90 so that adjusted (≈0.73) exceeds _HIGH_CONF_THRESHOLD=0.55
        ta = _make_tech(AgentSignal.STRONGLY_BULLISH, conf=0.90)
        mm = _make_positioning(AgentSignal.STRONGLY_BEARISH, conf=0.90)

        count = self.detector.detect_all(session, technical=ta, positioning=mm)

        assert count >= 1
        types = [d.disagreement_type for d in session.disagreements]
        assert DisagreementType.DIRECTIONAL in types
        agents_a = {d.agent_a for d in session.disagreements}
        assert "TechnicalAnalysisAgent" in agents_a or "MarketMakerPositioningAgent" in agents_a

    def test_options_vs_positioning_directional_conflict(self):
        session = _make_session()
        op = _make_options(AgentSignal.BULLISH, conf=0.90)
        mm = _make_positioning(AgentSignal.BEARISH, conf=0.90)

        count = self.detector.detect_all(session, options=op, positioning=mm)

        assert count >= 1
        agents_pairs = {
            frozenset([d.agent_a, d.agent_b]) for d in session.disagreements
        }
        assert frozenset(["OptionsFlowAgent", "MarketMakerPositioningAgent"]) in agents_pairs

    def test_no_conflict_when_same_direction(self):
        session = _make_session()
        ta = _make_tech(AgentSignal.BULLISH, conf=0.90)
        mm = _make_positioning(AgentSignal.MILDLY_BULLISH, conf=0.90)

        count = self.detector.detect_all(session, technical=ta, positioning=mm)

        # No directional conflict (both bullish)
        directional = [d for d in session.disagreements if d.disagreement_type == DisagreementType.DIRECTIONAL]
        assert len(directional) == 0

    def test_identify_agreements_bullish(self):
        ta = _make_tech(AgentSignal.BULLISH, conf=0.65)
        op = _make_options(AgentSignal.MILDLY_BULLISH, conf=0.60)
        mm = _make_positioning(AgentSignal.BULLISH, conf=0.55)

        agreements = self.detector.identify_agreements(technical=ta, options=op, positioning=mm)

        assert len(agreements) >= 1
        assert agreements[0]["strength"] > 0.0
        assert "bullish" in agreements[0]["signal"]

    def test_identify_agreements_bearish(self):
        ta = _make_tech(AgentSignal.BEARISH, conf=0.65)
        op = _make_options(AgentSignal.BEARISH, conf=0.65)

        agreements = self.detector.identify_agreements(technical=ta, options=op)

        assert len(agreements) >= 1
        assert "bearish" in agreements[0]["signal"]

    def test_identify_agreements_empty_when_conflict(self):
        ta = _make_tech(AgentSignal.BULLISH, conf=0.65)
        op = _make_options(AgentSignal.BEARISH, conf=0.65)

        agreements = self.detector.identify_agreements(technical=ta, options=op)

        # No agreement when signals are opposite
        assert len(agreements) == 0

    def test_identify_agreements_requires_two_agents(self):
        ta = _make_tech(AgentSignal.BULLISH)

        agreements = self.detector.identify_agreements(technical=ta)

        assert agreements == []


# ---------------------------------------------------------------------------
# Resolver: resolved flag and resolution_narrative
# ---------------------------------------------------------------------------


class TestResolverResolution:
    def setup_method(self):
        self.resolver = DisagreementResolver()

    def test_resolved_flag_set_after_resolve(self):
        session = _make_session()
        session.add_disagreement(DisagreementRecord(
            disagreement_type=DisagreementType.DIRECTIONAL,
            agent_a="TechnicalAnalysisAgent",
            agent_b="OptionsFlowAgent",
            description="Opposite signals",
            confidence_penalty=0.10,
        ))
        forecast = _make_forecast(AgentSignal.BULLISH, conf_5d=0.65)

        self.resolver.resolve(session, forecast)

        assert all(d.resolved for d in session.disagreements)

    def test_resolution_narrative_populated(self):
        session = _make_session()
        session.add_disagreement(DisagreementRecord(
            disagreement_type=DisagreementType.DIRECTIONAL,
            agent_a="TechnicalAnalysisAgent",
            agent_b="OptionsFlowAgent",
            description="Opposite signals",
            confidence_penalty=0.10,
        ))
        forecast = _make_forecast(AgentSignal.BULLISH, conf_5d=0.65)

        self.resolver.resolve(session, forecast)

        for d in session.disagreements:
            assert d.resolution_narrative is not None
            assert len(d.resolution_narrative) > 10

    def test_directional_resolution_narrative_mentions_signal_step(self):
        session = _make_session()
        session.add_disagreement(DisagreementRecord(
            disagreement_type=DisagreementType.DIRECTIONAL,
            agent_a="TechnicalAnalysisAgent",
            agent_b="OptionsFlowAgent",
            description="Opposite signals",
            confidence_penalty=0.10,
        ))
        forecast = _make_forecast(AgentSignal.STRONGLY_BULLISH, conf_5d=0.70)

        self.resolver.resolve(session, forecast)

        d = session.disagreements[0]
        assert d.resolution_narrative is not None
        # Should mention stepping toward neutral
        assert "step" in d.resolution_narrative.lower() or "penalty" in d.resolution_narrative.lower()

    def test_magnitude_resolution_narrative(self):
        session = _make_session()
        session.add_disagreement(DisagreementRecord(
            disagreement_type=DisagreementType.MAGNITUDE,
            agent_a="TechnicalAnalysisAgent",
            agent_b="OptionsFlowAgent",
            description="Confidence gap too wide",
            confidence_penalty=0.05,
        ))
        forecast = _make_forecast(AgentSignal.BULLISH, conf_5d=0.60)

        self.resolver.resolve(session, forecast)

        d = session.disagreements[0]
        assert d.resolved is True
        assert "magnitude" in d.resolution_narrative.lower() or "penalty" in d.resolution_narrative.lower()

    def test_resolve_none_forecast_returns_none(self):
        session = _make_session()
        result = self.resolver.resolve(session, forecast=None)
        assert result is None

    def test_confidence_reduced_by_penalty(self):
        session = _make_session()
        session.add_disagreement(DisagreementRecord(
            disagreement_type=DisagreementType.DIRECTIONAL,
            agent_a="TechnicalAnalysisAgent",
            agent_b="OptionsFlowAgent",
            description="Opposite signals",
            confidence_penalty=0.10,
        ))
        forecast = _make_forecast(AgentSignal.BULLISH, conf_5d=0.70)
        original_conf = forecast.confidence_5d

        self.resolver.resolve(session, forecast)

        assert forecast.confidence_5d < original_conf


# ---------------------------------------------------------------------------
# Session.validation_report field
# ---------------------------------------------------------------------------


class TestValidationReportOnSession:
    def test_session_has_validation_report_field(self):
        session = _make_session()
        assert hasattr(session, "validation_report")
        assert session.validation_report is None

    def test_session_validation_report_can_be_set(self):
        session = _make_session()
        report = ValidationReport(
            symbol="NVDA",
            consensus_signal="bullish",
            consensus_confidence=0.65,
            weighted_composite_score=0.40,
            total_evidence_weight=0.80,
            validation_narrative="Test narrative.",
        )
        session.validation_report = report
        assert session.validation_report is not None
        assert session.validation_report.consensus_signal == "bullish"


# ---------------------------------------------------------------------------
# Orchestrator integration: validation_report produced
# ---------------------------------------------------------------------------


class _FakeOHLCVProvider:
    def __init__(self, n_bars: int = 90, start_price: float = 130.0):
        self._bars = make_daily_bars(n=n_bars, start_price=start_price)

    def fetch_bars(self, symbol, timeframe, lookback_days=90):
        return self._bars

    def fetch_context(self, symbols, lookback_days=90):
        return {sym: self._bars for sym in symbols}


class _FakeOptionsProvider:
    def fetch_chain(self, symbol, expiration=None, max_expirations=4):
        return make_chain(130.0)

    def get_rate(self):
        return 0.053


class _FakeRateProvider:
    def get_rate(self):
        return 0.053


class TestOrchestratorValidation:
    def setup_method(self):
        self.orchestrator = MultiAgentOrchestrator(
            ohlcv_provider=_FakeOHLCVProvider(),
            options_provider=_FakeOptionsProvider(),
            rate_provider=_FakeRateProvider(),
        )

    def test_validation_report_produced_after_phase1(self):
        result = self.orchestrator.analyze("NVDA")
        assert result.validation_report is not None

    def test_validation_report_has_symbol(self):
        result = self.orchestrator.analyze("NVDA")
        vr = result.validation_report
        assert vr.symbol == "NVDA"

    def test_validation_report_has_consensus_signal(self):
        result = self.orchestrator.analyze("NVDA")
        vr = result.validation_report
        # Must be a valid AgentSignal value
        assert vr.consensus_signal in {s.value for s in AgentSignal}

    def test_validation_report_has_signal_weights(self):
        result = self.orchestrator.analyze("NVDA")
        vr = result.validation_report
        # At least one agent contributed
        assert len(vr.signal_weights) >= 1

    def test_orchestrator_result_validation_report_property(self):
        result = self.orchestrator.analyze("NVDA")
        # Access via OrchestrationResult property
        assert result.validation_report is result.session.validation_report
