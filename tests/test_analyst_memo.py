"""Tests for the Analyst Decision Memo format (ReportAgent 13-section output).

All tests are offline — no providers, no network calls.
"""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from tests.conftest import make_chain, make_daily_bars
from gamma_mind.multi_agent.agents.report import ReportAgent
from gamma_mind.multi_agent.orchestrator import build_tool_registry
from gamma_mind.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel
from gamma_mind.multi_agent.schemas.forecast import ForecastReport, PriceTargets, SignalContributions
from gamma_mind.multi_agent.schemas.market_data import DataQualityReport, MarketDataReport
from gamma_mind.multi_agent.schemas.options import OptionsFlowReport, OptionsInterpretation, OptionsSnapshot
from gamma_mind.multi_agent.schemas.positioning import MMPositioningReport, PositioningModel
from gamma_mind.multi_agent.schemas.risk import RiskFlag, RiskFlagType, RiskReport, RiskSeverity, ScenarioAnalysis
from gamma_mind.multi_agent.schemas.session import AnalysisSession, DisagreementRecord, DisagreementType
from gamma_mind.multi_agent.schemas.strategy import StrategyCandidate, StrategyLegDetail, StrategyMetrics, StrategyReport
from gamma_mind.multi_agent.schemas.technical import (
    TechnicalInterpretation,
    TechnicalReport,
    TechnicalSignalSet,
)
from gamma_mind.schemas import StrategyType


# ---------------------------------------------------------------------------
# Fake providers and registry
# ---------------------------------------------------------------------------


class _FakeOHLCV:
    def fetch_bars(self, symbol, timeframe, lookback_days=90):
        return make_daily_bars(n=90, start_price=130.0)

    def fetch_context(self, symbols, lookback_days=90):
        bars = make_daily_bars(n=90, start_price=130.0)
        return {s: bars for s in symbols}


class _FakeOpts:
    def fetch_chain(self, symbol, expiration=None, max_expirations=4):
        return make_chain(130.0)


class _FakeRate:
    def get_rate(self) -> float:
        return 0.053


def _make_registry():
    return build_tool_registry(
        ohlcv_provider=_FakeOHLCV(),
        options_provider=_FakeOpts(),
        rate_provider=_FakeRate(),
    )


# ---------------------------------------------------------------------------
# Helpers: fake report builders
# ---------------------------------------------------------------------------

def _conf(v: float = 0.7) -> ConfidenceScore:
    return ConfidenceScore(value=v, evidence_weight=0.9, signal_alignment=0.8, data_quality=0.9)


def _session(symbol: str = "NVDA", horizon_days: int = 5) -> AnalysisSession:
    return AnalysisSession(symbol=symbol, horizon_days=horizon_days)


def _price_targets(spot: float = 130.0) -> PriceTargets:
    return PriceTargets(
        point_estimate=spot,
        range_1sigma_low=spot - 5.0,
        range_1sigma_high=spot + 5.0,
        range_2sigma_low=spot - 10.0,
        range_2sigma_high=spot + 10.0,
        bull_invalidation=spot - 8.0,
        bear_invalidation=spot + 8.0,
        iv_based=True,
    )


def _forecast(
    bias: AgentSignal = AgentSignal.BULLISH,
    conf5: float = 0.72,
    spot: float = 130.0,
) -> ForecastReport:
    return ForecastReport(
        symbol="NVDA",
        agent_name="ForecastAgent",
        confidence=_conf(conf5),
        signal=bias,
        epistemic_layer=EpistemicLabel.INFERENCE,
        bias_5d=bias,
        bias_10d=bias,
        confidence_5d=conf5,
        confidence_10d=conf5 * 0.9,
        price_targets=_price_targets(spot),
        contributions=SignalContributions(),
        bull_case="Momentum above all EMAs with improving breadth.",
        bear_case="Failure to hold VWAP could trigger reversal.",
        key_uncertainties=["Fed meeting next week", "Earnings pending"],
        invalidation_triggers=["Close below 122.50 invalidates bull thesis"],
        confidence_reduced_by=0.05,
    )


def _technical(
    ema9: float = 135.0,
    ema21: float = 133.0,
    ema50: float = 130.0,
    ema200: float = 125.0,
    rsi: float = 58.0,
    macd_hist: float = 0.42,
    atr: float = 3.5,
    vwap: float = 129.0,
    close: float = 130.0,
) -> TechnicalReport:
    signals = TechnicalSignalSet(
        close=close,
        ema9=ema9,
        ema21=ema21,
        ema50=ema50,
        ema200=ema200,
        rsi14=rsi,
        macd_hist=macd_hist,
        atr14=atr,
        vwap=vwap,
    )
    interp = TechnicalInterpretation(
        bias=AgentSignal.BULLISH,
        raw_score=0.65,
        signal_agreement=0.80,
        key_findings=["Price above all EMAs", "RSI in neutral zone"],
        contradicting_signals=["Volume below average"],
        confidence_capped=False,
        regime="trending",
    )
    return TechnicalReport(
        symbol="NVDA",
        agent_name="TechnicalAnalysisAgent",
        confidence=_conf(0.72),
        signal=AgentSignal.BULLISH,
        signals=signals,
        interpretation=interp,
    )


def _options() -> OptionsFlowReport:
    snap = OptionsSnapshot(
        spot_price=130.0,
        max_pain=128.0,
        call_wall=135.0,
        put_wall=125.0,
        atm_iv=0.38,
        total_gex=1.5e9,
        gamma_flip=127.0,
        oi_skew_interpretation="call_heavy",
    )
    interp = OptionsInterpretation(
        bias=AgentSignal.MILDLY_BULLISH,
        composite_score=0.55,
        signal_agreement=0.70,
        key_findings=["Call wall at 135 acts as resistance"],
        iv_environment="normal",
        expected_weekly_move=5.0,
        max_pain_distance_pct=1.5,
    )
    return OptionsFlowReport(
        symbol="NVDA",
        agent_name="OptionsFlowAgent",
        confidence=_conf(0.68),
        signal=AgentSignal.MILDLY_BULLISH,
        snapshot=snap,
        interpretation=interp,
    )


def _positioning() -> MMPositioningReport:
    p = PositioningModel(
        gamma_regime="positive_gamma",
        dealer_spot_hedge_bias=AgentSignal.BEARISH,
        squeeze_risk=0.15,
        pinning_probability=0.45,
        expected_move_amplification=0.85,
        reasoning=["GEX above zero at current price", "Dealer delta requires selling rallies"],
    )
    return MMPositioningReport(
        symbol="NVDA",
        agent_name="MarketMakerPositioningAgent",
        confidence=_conf(0.60),
        signal=AgentSignal.INCONCLUSIVE,
        positioning=p,
    )


def _risk(flags: bool = True) -> RiskReport:
    rf = [
        RiskFlag(
            flag_type=RiskFlagType.HIGH_IV_ENVIRONMENT,
            severity=RiskSeverity.MEDIUM,
            description="IV above 35% — elevated premium",
            mitigation="Use defined-risk spreads",
        )
    ] if flags else []
    sc = [
        ScenarioAnalysis(
            scenario="base",
            probability=0.55,
            price_target=133.0,
            description="Continued momentum toward 135 call wall",
        ),
        ScenarioAnalysis(
            scenario="bear",
            probability=0.25,
            price_target=122.0,
            description="Reversal below VWAP triggers selling",
        ),
    ]
    return RiskReport(
        symbol="NVDA",
        agent_name="RiskAgent",
        confidence=_conf(0.65),
        signal=AgentSignal.INCONCLUSIVE,
        risk_flags=rf,
        overall_risk_level=RiskSeverity.MEDIUM,
        position_size_recommendation="half",
        scenarios=sc,
        risk_narrative="Moderate risk environment with elevated IV.",
    )


def _strategy() -> StrategyReport:
    leg = StrategyLegDetail(instrument="NVDA 135C", action="buy", strike=135.0)
    metrics = StrategyMetrics(max_loss=200.0, max_profit=800.0, net_debit_credit=-2.0)
    candidate = StrategyCandidate(
        strategy_type=StrategyType.BULL_CALL_SPREAD,
        rationale="Defined risk play targeting 135 call wall",
        legs=[leg],
        metrics=metrics,
        conviction=0.75,
        iv_environment_match="Suitable for normal IV environment",
        is_primary_recommendation=True,
    )
    return StrategyReport(
        symbol="NVDA",
        agent_name="StrategyAgent",
        confidence=_conf(0.70),
        signal=AgentSignal.BULLISH,
        candidates=[candidate],
        iv_environment="normal",
    )


def _market_data(spot: float = 130.0) -> MarketDataReport:
    dq = DataQualityReport(
        ohlcv_bars_count=90,
        ohlcv_quality="good",
        options_expirations=4,
        options_contracts=80,
        options_quality="good",
        risk_free_rate_available=True,
    )
    return MarketDataReport(
        symbol="NVDA",
        agent_name="MarketDataAgent",
        confidence=_conf(0.95),
        signal=AgentSignal.INCONCLUSIVE,
        spot_price=spot,
        risk_free_rate=0.053,
        data_quality=dq,
    )


def _run_agent(
    symbol: str = "NVDA",
    session: AnalysisSession | None = None,
    market_data: MarketDataReport | None = None,
    technical: TechnicalReport | None = None,
    options: OptionsFlowReport | None = None,
    positioning: MMPositioningReport | None = None,
    forecast: ForecastReport | None = None,
    strategy: StrategyReport | None = None,
    risk: RiskReport | None = None,
):
    if session is None:
        session = _session()
    registry = _make_registry()
    agent = ReportAgent(registry=registry)
    return agent.run(
        symbol=symbol,
        session=session,
        market_data=market_data,
        technical=technical,
        options=options,
        positioning=positioning,
        forecast=forecast,
        strategy=strategy,
        risk=risk,
    )


def _full_run(symbol: str = "NVDA") -> object:
    return _run_agent(
        symbol=symbol,
        market_data=_market_data(),
        technical=_technical(),
        options=_options(),
        positioning=_positioning(),
        forecast=_forecast(),
        strategy=_strategy(),
        risk=_risk(),
    )


# ---------------------------------------------------------------------------
# Tests: memo structure
# ---------------------------------------------------------------------------


class TestMemoStructure:
    def test_returns_final_report(self):
        from gamma_mind.multi_agent.schemas.report import FinalReport
        result = _full_run()
        assert isinstance(result, FinalReport)

    def test_has_thirteen_sections(self):
        result = _full_run()
        assert len(result.sections) == 13

    def test_all_roman_numerals_in_full_markdown(self):
        result = _full_run()
        md = result.full_markdown
        for numeral in ["I.", "II.", "III.", "IV.", "V.", "VI.", "VII.", "VIII.", "IX.", "X.", "XI.", "XII.", "XIII."]:
            assert numeral in md, f"Missing section numeral '{numeral}' in full_markdown"

    def test_section_titles_contain_roman_numerals(self):
        result = _full_run()
        titles = [s.title for s in result.sections]
        expected_prefixes = [
            "I.", "II.", "III.", "IV.", "V.", "VI.", "VII.",
            "VIII.", "IX.", "X.", "XI.", "XII.", "XIII.",
        ]
        for prefix, title in zip(expected_prefixes, titles):
            assert title.startswith(prefix), f"Expected '{prefix}' prefix in title '{title}'"

    def test_all_epistemic_labels_present(self):
        result = _full_run()
        md = result.full_markdown
        for label in ["[FACT]", "[INFERENCE]", "[RECOMMENDATION]", "[META]"]:
            assert label in md, f"Missing epistemic label '{label}' in full_markdown"


# ---------------------------------------------------------------------------
# Tests: memo header
# ---------------------------------------------------------------------------


class TestMemoHeader:
    def test_header_contains_symbol(self):
        result = _full_run("TSLA")
        assert "TSLA" in result.full_markdown

    def test_header_contains_consensus_signal(self):
        result = _full_run()
        md = result.full_markdown
        assert "BULLISH" in md or "INCONCLUSIVE" in md or "BEARISH" in md

    def test_header_contains_confidence(self):
        result = _run_agent(forecast=_forecast(conf5=0.72))
        md = result.full_markdown
        assert "72%" in md

    def test_header_contains_date(self):
        result = _full_run()
        md = result.full_markdown
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        assert today in md

    def test_header_contains_horizon(self):
        session = _session(horizon_days=10)
        result = _run_agent(session=session, forecast=_forecast())
        assert "10 trading days" in result.full_markdown

    def test_header_disclaimer_present(self):
        result = _full_run()
        md = result.full_markdown
        assert "does not constitute financial advice" in md

    def test_analyst_decision_memo_heading(self):
        result = _full_run()
        assert "ANALYST DECISION MEMO" in result.full_markdown


# ---------------------------------------------------------------------------
# Tests: section I — Objective
# ---------------------------------------------------------------------------


class TestSectionObjective:
    def test_contains_symbol(self):
        result = _run_agent(symbol="NVDA")
        s = result.sections[0]
        assert "NVDA" in s.content

    def test_contains_horizon_days(self):
        session = _session(horizon_days=5)
        result = _run_agent(session=session)
        assert "5" in result.sections[0].content

    def test_epistemic_label_is_meta(self):
        result = _full_run()
        assert result.sections[0].epistemic_label == EpistemicLabel.META


# ---------------------------------------------------------------------------
# Tests: section II — Market Facts
# ---------------------------------------------------------------------------


class TestSectionMarketFacts:
    def test_contains_spot_price(self):
        result = _run_agent(market_data=_market_data(130.0))
        s = result.sections[1]
        assert "130.00" in s.content

    def test_contains_risk_free_rate(self):
        result = _run_agent(market_data=_market_data())
        s = result.sections[1]
        assert "5.30%" in s.content

    def test_graceful_fallback_no_market_data(self):
        result = _run_agent()
        s = result.sections[1]
        assert "unavailable" in s.content.lower()

    def test_epistemic_label_is_fact(self):
        result = _full_run()
        assert result.sections[1].epistemic_label == EpistemicLabel.FACT


# ---------------------------------------------------------------------------
# Tests: section III — Technical Findings
# ---------------------------------------------------------------------------


class TestSectionTechnicalFindings:
    def test_contains_ema_read(self):
        result = _run_agent(technical=_technical())
        s = result.sections[2]
        assert "Stacked bullish" in s.content

    def test_contains_rsi_read(self):
        result = _run_agent(technical=_technical(rsi=58.0))
        s = result.sections[2]
        assert "Neutral" in s.content

    def test_rsi_overbought(self):
        result = _run_agent(technical=_technical(rsi=75.0))
        assert "Overbought" in result.sections[2].content

    def test_rsi_oversold(self):
        result = _run_agent(technical=_technical(rsi=25.0))
        assert "Oversold" in result.sections[2].content

    def test_macd_positive_momentum(self):
        result = _run_agent(technical=_technical(macd_hist=0.5))
        assert "Positive momentum" in result.sections[2].content

    def test_macd_negative_momentum(self):
        result = _run_agent(technical=_technical(macd_hist=-0.3))
        assert "Negative momentum" in result.sections[2].content

    def test_contains_vwap_read(self):
        # close > vwap → Above VWAP
        result = _run_agent(technical=_technical(close=130.0, vwap=129.0))
        assert "Above VWAP" in result.sections[2].content

    def test_graceful_fallback_no_technical(self):
        result = _run_agent()
        s = result.sections[2]
        assert "unavailable" in s.content.lower()

    def test_epistemic_label_is_fact(self):
        result = _full_run()
        assert result.sections[2].epistemic_label == EpistemicLabel.FACT


# ---------------------------------------------------------------------------
# Tests: section IV — Options Structure
# ---------------------------------------------------------------------------


class TestSectionOptionsStructure:
    def test_contains_max_pain(self):
        result = _run_agent(options=_options())
        assert "128.00" in result.sections[3].content

    def test_contains_call_wall(self):
        result = _run_agent(options=_options())
        assert "135.00" in result.sections[3].content

    def test_contains_atm_iv(self):
        result = _run_agent(options=_options())
        # 38.0%
        assert "38.0%" in result.sections[3].content

    def test_graceful_fallback_no_options(self):
        result = _run_agent()
        s = result.sections[3]
        assert "unavailable" in s.content.lower()

    def test_epistemic_label_is_fact(self):
        result = _full_run()
        assert result.sections[3].epistemic_label == EpistemicLabel.FACT


# ---------------------------------------------------------------------------
# Tests: section V — MM / Gamma
# ---------------------------------------------------------------------------


class TestSectionMMGamma:
    def test_contains_gamma_regime(self):
        result = _run_agent(positioning=_positioning())
        assert "positive_gamma" in result.sections[4].content

    def test_contains_regime_prose_positive(self):
        result = _run_agent(positioning=_positioning())
        assert "stabilising" in result.sections[4].content

    def test_graceful_fallback_no_positioning(self):
        result = _run_agent()
        s = result.sections[4]
        assert "unavailable" in s.content.lower()

    def test_epistemic_label_is_inference(self):
        result = _full_run()
        assert result.sections[4].epistemic_label == EpistemicLabel.INFERENCE


# ---------------------------------------------------------------------------
# Tests: section VI — Competing Scenarios
# ---------------------------------------------------------------------------


class TestSectionCompetingScenarios:
    def test_contains_scenario_names(self):
        result = _run_agent(risk=_risk())
        s = result.sections[5]
        assert "BASE" in s.content
        assert "BEAR" in s.content

    def test_graceful_fallback_no_risk(self):
        result = _run_agent()
        s = result.sections[5]
        assert "unavailable" in s.content.lower()


# ---------------------------------------------------------------------------
# Tests: section VII — Base / Alt Case
# ---------------------------------------------------------------------------


class TestSectionBaseAltCase:
    def test_base_case_bullish_contains_bull_narrative(self):
        result = _run_agent(forecast=_forecast(bias=AgentSignal.BULLISH))
        s = result.sections[6]
        assert "BULLISH" in s.content
        assert "Momentum" in s.content

    def test_graceful_fallback_no_forecast(self):
        result = _run_agent()
        s = result.sections[6]
        assert "unavailable" in s.content.lower()


# ---------------------------------------------------------------------------
# Tests: section VIII — Friday Close Range
# ---------------------------------------------------------------------------


class TestSectionFridayRange:
    def test_contains_point_estimate(self):
        result = _run_agent(forecast=_forecast(spot=130.0))
        s = result.sections[7]
        assert "130.00" in s.content

    def test_contains_sigma_ranges(self):
        result = _run_agent(forecast=_forecast(spot=130.0))
        s = result.sections[7]
        assert "1σ" in s.content
        assert "2σ" in s.content

    def test_graceful_fallback_no_forecast(self):
        result = _run_agent()
        s = result.sections[7]
        assert "unavailable" in s.content.lower()


# ---------------------------------------------------------------------------
# Tests: section IX — Directional Forecast
# ---------------------------------------------------------------------------


class TestSectionDirectionalForecast:
    def test_contains_5_day_row(self):
        result = _run_agent(forecast=_forecast())
        s = result.sections[8]
        assert "5 days" in s.content

    def test_contains_10_day_row(self):
        result = _run_agent(forecast=_forecast())
        s = result.sections[8]
        assert "10 days" in s.content

    def test_graceful_fallback_no_forecast(self):
        result = _run_agent()
        s = result.sections[8]
        assert "unavailable" in s.content.lower()

    def test_epistemic_label_is_inference(self):
        result = _full_run()
        assert result.sections[8].epistemic_label == EpistemicLabel.INFERENCE


# ---------------------------------------------------------------------------
# Tests: section X — Trade Ideas
# ---------------------------------------------------------------------------


class TestSectionTradeIdeas:
    def test_not_financial_advice_present(self):
        result = _run_agent(strategy=_strategy())
        s = result.sections[9]
        assert "NOT FINANCIAL ADVICE" in s.content

    def test_contains_strategy_candidate(self):
        result = _run_agent(strategy=_strategy())
        s = result.sections[9]
        assert "BULL CALL SPREAD" in s.content

    def test_contains_primary_marker(self):
        result = _run_agent(strategy=_strategy())
        s = result.sections[9]
        assert "★ Focus setup" in s.content

    def test_graceful_fallback_no_strategy(self):
        result = _run_agent()
        s = result.sections[9]
        assert "NOT FINANCIAL ADVICE" in s.content

    def test_epistemic_label_is_recommendation(self):
        result = _full_run()
        assert result.sections[9].epistemic_label == EpistemicLabel.RECOMMENDATION


# ---------------------------------------------------------------------------
# Tests: section XI — Risk Controls
# ---------------------------------------------------------------------------


class TestSectionRiskControls:
    def test_contains_risk_level(self):
        result = _run_agent(risk=_risk())
        s = result.sections[10]
        assert "MEDIUM" in s.content

    def test_contains_position_size(self):
        result = _run_agent(risk=_risk())
        s = result.sections[10]
        assert "half" in s.content

    def test_graceful_fallback_no_risk(self):
        result = _run_agent()
        s = result.sections[10]
        assert "unavailable" in s.content.lower()


# ---------------------------------------------------------------------------
# Tests: section XII — Invalidation Conditions
# ---------------------------------------------------------------------------


class TestSectionInvalidation:
    def test_contains_invalidation_trigger(self):
        result = _run_agent(forecast=_forecast())
        s = result.sections[11]
        assert "122.50" in s.content

    def test_contains_bold_price_levels(self):
        result = _run_agent(forecast=_forecast())
        s = result.sections[11]
        assert "**" in s.content  # bolded prices

    def test_graceful_fallback_no_forecast(self):
        result = _run_agent()
        s = result.sections[11]
        assert "No invalidation" in s.content or "unavailable" in s.content.lower()


# ---------------------------------------------------------------------------
# Tests: section XIII — Confidence & Uncertainty Notes
# ---------------------------------------------------------------------------


class TestSectionUncertaintyNotes:
    def test_contains_confidence(self):
        result = _run_agent(forecast=_forecast(conf5=0.72))
        s = result.sections[12]
        assert "72%" in s.content

    def test_contains_disagreements_count(self):
        session = _session()
        session.add_disagreement(
            DisagreementRecord(
                disagreement_type=DisagreementType.DIRECTIONAL,
                agent_a="TechnicalAnalysisAgent",
                agent_b="OptionsFlowAgent",
                description="Opposite directional bias",
                confidence_penalty=0.10,
            )
        )
        result = _run_agent(session=session, forecast=_forecast())
        s = result.sections[12]
        assert "1" in s.content
        assert "TechnicalAnalysisAgent" in s.content

    def test_contains_key_uncertainties(self):
        result = _run_agent(forecast=_forecast())
        s = result.sections[12]
        assert "Fed meeting" in s.content

    def test_contains_session_summary(self):
        result = _full_run()
        s = result.sections[12]
        assert "Session" in s.content

    def test_epistemic_label_is_meta(self):
        result = _full_run()
        assert result.sections[12].epistemic_label == EpistemicLabel.META


# ---------------------------------------------------------------------------
# Tests: helpers
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_ema_read_stacked_bullish(self):
        s = TechnicalSignalSet(close=130.0, ema9=135.0, ema21=133.0, ema50=130.0, ema200=125.0)
        assert ReportAgent._ema_read(s) == "Stacked bullish"

    def test_ema_read_mixed(self):
        s = TechnicalSignalSet(close=130.0, ema9=133.0, ema21=135.0, ema50=130.0, ema200=125.0)
        assert ReportAgent._ema_read(s) == "Mixed / unclear"

    def test_rsi_overbought(self):
        assert "Overbought" in ReportAgent._rsi_read(75.0)

    def test_rsi_oversold(self):
        assert "Oversold" in ReportAgent._rsi_read(25.0)

    def test_rsi_neutral(self):
        assert ReportAgent._rsi_read(55.0) == "Neutral"

    def test_macd_positive(self):
        assert ReportAgent._macd_read(0.5) == "Positive momentum"

    def test_macd_negative(self):
        assert ReportAgent._macd_read(-0.5) == "Negative momentum"

    def test_macd_zero_is_negative(self):
        assert ReportAgent._macd_read(0.0) == "Negative momentum"

    def test_regime_prose_positive_gamma(self):
        prose = ReportAgent._regime_prose("positive_gamma", 0.85)
        assert "stabilising" in prose

    def test_regime_prose_negative_gamma(self):
        prose = ReportAgent._regime_prose("negative_gamma", 1.30)
        assert "amplifies" in prose

    def test_regime_prose_near_flip(self):
        prose = ReportAgent._regime_prose("near_flip", 1.0)
        assert "flip" in prose

    def test_regime_prose_unavailable(self):
        prose = ReportAgent._regime_prose("unavailable", 1.0)
        assert "unavailable" in prose.lower() or "inconclusive" in prose.lower()
