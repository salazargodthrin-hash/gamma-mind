"""Tests for the enhanced report generator."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from nvda_agent.report.generator import (
    generate_report,
    _section_market_regime,
    _section_technical_trend,
    _section_options_positioning,
    _section_pinning_zone,
    _section_gamma_squeeze,
    _section_directional_bias,
    _section_friday_range,
    _section_stock_strategies,
    _section_options_strategies,
    _section_risk_and_invalidation,
    _header,
    _snapshot,
    _footer,
    _ema_stack,
    _rsi_reading,
    _regime_interpretation,
    _confidence_bar,
)
from nvda_agent.schemas import (
    AgentReport,
    Bias,
    ForecastResult,
    GammaExposure,
    MarketRegime,
    MaxPainResult,
    PriceLevel,
    StrategyProposal,
    StrategyType,
    TechnicalSignals,
    WallsAnalysis,
)
from tests.conftest import make_chain, make_daily_bars, _FUTURE_EXPIRY
from nvda_agent.technical.indicators import compute_signals
from nvda_agent.options_analytics.greeks import enrich_chain
from nvda_agent.options_analytics.max_pain import compute_max_pain
from nvda_agent.options_analytics.gamma_exposure import compute_gex
from nvda_agent.options_analytics.walls import compute_walls


# ---------------------------------------------------------------------------
# Minimal AgentReport factory
# ---------------------------------------------------------------------------


def _make_forecast(price: float = 130.0, bias: Bias = Bias.BULLISH) -> ForecastResult:
    return ForecastResult(
        as_of=datetime.now(tz=timezone.utc),
        symbol="NVDA",
        current_price=price,
        bias_5d=bias,
        bias_10d=bias,
        confidence_5d=0.72,
        confidence_10d=0.60,
        target_friday_close=price * 1.02,
        friday_range_low=price * 0.97,
        friday_range_high=price * 1.05,
        friday_range_low_2s=price * 0.94,
        friday_range_high_2s=price * 1.08,
        technical_score=0.35,
        options_score=0.20,
        regime_score=0.40,
        composite_score=0.31,
        bull_case="EMA stack bullish, RSI mid-range, positive GEX environment.",
        bear_case="RSI stretched, put wall break would accelerate downside.",
        key_risks=["Earnings miss", "FOMC hawkish surprise", "Sector rotation out of semis"],
        bull_invalidation=price * 0.95,
        bear_invalidation=price * 1.07,
        key_levels=[
            PriceLevel(price=price * 0.95, level_type="support", strength=0.8,
                       description="Daily EMA-50"),
            PriceLevel(price=price * 1.07, level_type="resistance", strength=0.7,
                       description="Call wall"),
        ],
    )


def _make_regime() -> MarketRegime:
    return MarketRegime(
        as_of=datetime.now(tz=timezone.utc),
        qqq_trend="uptrend",
        soxx_trend="uptrend",
        vix_level=18.5,
        vix_regime="normal",
        rate_regime="stable",
        regime_score=0.45,
    )


def _make_walls(underlying: float = 130.0) -> WallsAnalysis:
    return WallsAnalysis(
        expiration=_FUTURE_EXPIRY,
        underlying_price=underlying,
        call_wall_strike=140.0,
        call_wall_oi=25000,
        put_wall_strike=120.0,
        put_wall_oi=18000,
        top_call_strikes=[(140.0, 25000), (145.0, 18000), (135.0, 12000)],
        top_put_strikes=[(120.0, 18000), (115.0, 12000), (125.0, 10000)],
        total_call_oi=120000,
        total_put_oi=90000,
        call_put_oi_ratio=1.33,
        interpretation="Call wall overhead; put wall below.",
    )


def _make_gex(underlying: float = 130.0) -> GammaExposure:
    return GammaExposure(
        as_of=datetime.now(tz=timezone.utc),
        underlying_price=underlying,
        by_strike={130.0: 5.0, 135.0: -3.0},
        total_call_gex=8.0,
        total_put_gex=-6.0,
        net_gex=2.0,
        gamma_flip_level=128.0,
        largest_positive_gamma_strike=130.0,
        largest_negative_gamma_strike=135.0,
        is_positive_gamma=True,
        gamma_squeeze_risk=0.25,
        gamma_availability="full",
        gamma_contracts_used=14,
        gamma_contracts_total=14,
    )


def _make_max_pain(underlying: float = 130.0) -> MaxPainResult:
    return MaxPainResult(
        as_of=datetime.now(tz=timezone.utc),
        expiration=_FUTURE_EXPIRY,
        max_pain_strike=130.0,
        pain_by_strike={125.0: 500000.0, 130.0: 200000.0, 135.0: 600000.0},
    )


def _make_report(
    with_options: bool = True,
    bias: Bias = Bias.BULLISH,
    price: float = 130.0,
) -> AgentReport:
    bars = make_daily_bars(n=60, start_price=price)
    signals = compute_signals(bars)
    regime = _make_regime()
    forecast = _make_forecast(price=price, bias=bias)

    strategies: list[StrategyProposal] = [
        StrategyProposal(
            strategy_type=StrategyType.LONG_STOCK,
            rationale="Bullish momentum. Long stock with stop at bull invalidation.",
            conviction=0.65,
        ),
        StrategyProposal(
            strategy_type=StrategyType.BULL_CALL_SPREAD,
            rationale="Low IV environment favours debit call spread.",
            conviction=0.55,
        ),
        StrategyProposal(
            strategy_type=StrategyType.STRADDLE,
            rationale="IV is too low for straddle to be efficient.",
            avoid=True,
            avoid_reason="ATM IV below 30% — straddle purchase is expensive relative to expected move.",
            conviction=0.0,
        ),
    ]

    return AgentReport(
        generated_at=datetime.now(tz=timezone.utc),
        symbol="NVDA",
        data_as_of=signals.as_of,
        forecast=forecast,
        strategies=strategies,
        technical_signals=signals,
        market_regime=regime,
        gamma_exposure=_make_gex(price) if with_options else None,
        max_pain=_make_max_pain(price) if with_options else None,
        walls=_make_walls(price) if with_options else None,
        oi_weighted_close=131.5 if with_options else None,
        data_sources=["YFinanceOHLCVProvider", "YFinanceOptionsProvider"],
    )


# ---------------------------------------------------------------------------
# TestGenerateReport (smoke tests on full output)
# ---------------------------------------------------------------------------


class TestGenerateReport:
    def test_returns_string(self):
        report = _make_report()
        md = generate_report(report)
        assert isinstance(md, str)
        assert len(md) > 500

    def test_contains_symbol(self):
        report = _make_report()
        md = generate_report(report)
        assert "NVDA" in md

    def test_contains_all_ten_section_numbers(self):
        report = _make_report()
        md = generate_report(report)
        for n in range(1, 11):
            assert f"## {n}." in md, f"Section {n} missing from report"

    def test_fact_labels_present(self):
        report = _make_report()
        md = generate_report(report)
        assert "[FACT]" in md

    def test_inference_labels_present(self):
        report = _make_report()
        md = generate_report(report)
        assert "[INFERENCE]" in md

    def test_strategy_labels_present(self):
        report = _make_report()
        md = generate_report(report)
        assert "[STRATEGY]" in md

    def test_not_financial_advice_present(self):
        report = _make_report()
        md = generate_report(report)
        assert "NOT FINANCIAL ADVICE" in md or "NOT ADVICE" in md

    def test_disclaimer_present(self):
        report = _make_report()
        md = generate_report(report)
        assert "educational" in md.lower() or "research purposes" in md.lower()

    def test_current_price_in_report(self):
        report = _make_report(price=130.0)
        md = generate_report(report)
        assert "130" in md

    def test_bull_invalidation_in_report(self):
        report = _make_report()
        md = generate_report(report)
        # Bull invalidation = 130 * 0.95 = 123.50
        assert "123.50" in md

    def test_works_without_options_data(self):
        report = _make_report(with_options=False)
        md = generate_report(report)
        assert isinstance(md, str)
        assert len(md) > 200
        assert "NVDA" in md

    def test_bearish_report(self):
        report = _make_report(bias=Bias.BEARISH)
        md = generate_report(report)
        assert "BEARISH" in md

    def test_report_has_max_pain(self):
        report = _make_report(with_options=True)
        md = generate_report(report)
        assert "Max pain" in md or "Max Pain" in md

    def test_report_has_call_wall(self):
        report = _make_report(with_options=True)
        md = generate_report(report)
        assert "Call Wall" in md or "Call wall" in md

    def test_report_has_gamma_squeeze_section(self):
        report = _make_report(with_options=True)
        md = generate_report(report)
        assert "GAMMA SQUEEZE RISK" in md.upper()

    def test_report_has_pinning_zone_section(self):
        report = _make_report(with_options=True)
        md = generate_report(report)
        assert "PINNING ZONE" in md.upper()

    def test_report_has_friday_range(self):
        report = _make_report()
        md = generate_report(report)
        assert "Friday" in md or "FRIDAY" in md

    def test_no_options_gamma_section_graceful(self):
        report = _make_report(with_options=False)
        md = generate_report(report)
        # Should mention unavailability, not crash
        assert "not available" in md.lower() or "unavailable" in md.lower()


# ---------------------------------------------------------------------------
# Individual section tests
# ---------------------------------------------------------------------------


class TestSectionMarketRegime:
    def test_contains_qqq(self):
        report = _make_report()
        s = _section_market_regime(report)
        assert "QQQ" in s

    def test_contains_vix_level(self):
        report = _make_report()
        s = _section_market_regime(report)
        assert "18" in s  # VIX 18.5

    def test_contains_inference_label(self):
        report = _make_report()
        s = _section_market_regime(report)
        assert "[INFERENCE]" in s

    def test_contains_fact_label(self):
        report = _make_report()
        s = _section_market_regime(report)
        assert "[FACT]" in s


class TestSectionTechnicalTrend:
    def test_contains_rsi_label(self):
        report = _make_report()
        s = _section_technical_trend(report)
        assert "RSI" in s

    def test_contains_ema_stack(self):
        report = _make_report()
        s = _section_technical_trend(report)
        assert "EMA" in s

    def test_contains_fact_and_inference(self):
        report = _make_report()
        s = _section_technical_trend(report)
        assert "[FACT]" in s
        assert "[INFERENCE]" in s

    def test_contains_macd(self):
        report = _make_report()
        s = _section_technical_trend(report)
        assert "MACD" in s


class TestSectionOptionsPositioning:
    def test_contains_max_pain(self):
        report = _make_report(with_options=True)
        s = _section_options_positioning(report)
        assert "Max Pain" in s or "Max pain" in s

    def test_contains_gex_value(self):
        report = _make_report(with_options=True)
        s = _section_options_positioning(report)
        assert "GEX" in s

    def test_graceful_without_options(self):
        report = _make_report(with_options=False)
        s = _section_options_positioning(report)
        assert "unavailable" in s.lower() or "not available" in s.lower()

    def test_contains_call_wall(self):
        report = _make_report(with_options=True)
        s = _section_options_positioning(report)
        assert "Call Wall" in s or "call wall" in s.lower()


class TestSectionPinningZone:
    def test_contains_max_pain(self):
        report = _make_report(with_options=True)
        s = _section_pinning_zone(report)
        assert "Max pain" in s or "Max Pain" in s

    def test_contains_wall_corridor(self):
        report = _make_report(with_options=True)
        s = _section_pinning_zone(report)
        assert "wall" in s.lower()

    def test_graceful_without_options(self):
        report = _make_report(with_options=False)
        s = _section_pinning_zone(report)
        assert isinstance(s, str)

    def test_shows_oi_weighted_close(self):
        report = _make_report(with_options=True)
        s = _section_pinning_zone(report)
        assert "OI" in s


class TestSectionGammaSqueeze:
    def test_has_squeeze_risk_score(self):
        report = _make_report(with_options=True)
        s = _section_gamma_squeeze(report)
        assert "%" in s  # squeeze risk displayed as percentage

    def test_has_gex_table(self):
        report = _make_report(with_options=True)
        s = _section_gamma_squeeze(report)
        assert "Net GEX" in s

    def test_graceful_without_gex(self):
        report = _make_report(with_options=False)
        s = _section_gamma_squeeze(report)
        assert "not available" in s.lower()

    def test_has_conditions_section(self):
        report = _make_report(with_options=True)
        s = _section_gamma_squeeze(report)
        assert "condition" in s.lower() or "trigger" in s.lower() or "flip" in s.lower()


class TestSectionDirectionalBias:
    def test_has_bullish_label(self):
        report = _make_report(bias=Bias.BULLISH)
        s = _section_directional_bias(report)
        assert "BULLISH" in s

    def test_has_confidence_bar(self):
        report = _make_report()
        s = _section_directional_bias(report)
        assert "█" in s  # confidence bar character

    def test_has_score_breakdown(self):
        report = _make_report()
        s = _section_directional_bias(report)
        assert "Technical" in s
        assert "Options" in s
        assert "Regime" in s

    def test_has_bull_and_bear_case(self):
        report = _make_report()
        s = _section_directional_bias(report)
        assert "Bull case" in s or "bull case" in s.lower()
        assert "Bear case" in s or "bear case" in s.lower()


class TestSectionFridayRange:
    def test_has_1sigma_row(self):
        report = _make_report()
        s = _section_friday_range(report)
        assert "1σ" in s or "1s" in s.lower() or "68%" in s

    def test_has_2sigma_row(self):
        report = _make_report()
        s = _section_friday_range(report)
        assert "2σ" in s or "2s" in s.lower() or "95%" in s

    def test_target_price_in_output(self):
        report = _make_report(price=130.0)
        s = _section_friday_range(report)
        # Target = 130 * 1.02 = 132.60
        assert "132.60" in s or "132" in s


class TestSectionStockStrategies:
    def test_has_strategy_label(self):
        report = _make_report()
        s = _section_stock_strategies(report)
        assert "[STRATEGY]" in s

    def test_shows_long_stock(self):
        report = _make_report()
        s = _section_stock_strategies(report)
        assert "Long Stock" in s

    def test_shows_conviction(self):
        report = _make_report()
        s = _section_stock_strategies(report)
        assert "Conviction" in s

    def test_not_financial_advice_warning(self):
        report = _make_report()
        s = _section_stock_strategies(report)
        assert "NOT FINANCIAL ADVICE" in s


class TestSectionOptionsStrategies:
    def test_has_strategy_label(self):
        report = _make_report()
        s = _section_options_strategies(report)
        assert "[STRATEGY]" in s

    def test_shows_avoid_strategy(self):
        report = _make_report()
        s = _section_options_strategies(report)
        assert "Avoid" in s or "avoid" in s.lower()

    def test_not_financial_advice_warning(self):
        report = _make_report()
        s = _section_options_strategies(report)
        assert "NOT FINANCIAL ADVICE" in s


class TestSectionRiskAndInvalidation:
    def test_has_bull_invalidation(self):
        report = _make_report(price=130.0)
        s = _section_risk_and_invalidation(report)
        assert "Bull" in s and "123" in s  # 130 * 0.95 ≈ 123.50

    def test_has_bear_invalidation(self):
        report = _make_report(price=130.0)
        s = _section_risk_and_invalidation(report)
        assert "Bear" in s and "139" in s  # 130 * 1.07 ≈ 139.10

    def test_has_key_risks(self):
        report = _make_report()
        s = _section_risk_and_invalidation(report)
        assert "Earnings" in s or "FOMC" in s  # from our fake key_risks

    def test_has_key_levels_table(self):
        report = _make_report()
        s = _section_risk_and_invalidation(report)
        assert "Price" in s and "Type" in s


# ---------------------------------------------------------------------------
# Interpretive helpers unit tests
# ---------------------------------------------------------------------------


class TestInterpretiveHelpers:
    def test_ema_stack_bullish(self):
        bars = make_daily_bars(n=252, start_price=100.0, drift=0.002)
        sig = compute_signals(bars)
        result = _ema_stack(sig)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_rsi_overbought(self):
        from nvda_agent.schemas import TechnicalSignals
        sig = TechnicalSignals(as_of=datetime.now(tz=timezone.utc), close=130.0, rsi_14=78.0)
        assert "overbought" in _rsi_reading(sig).lower()

    def test_rsi_oversold(self):
        from nvda_agent.schemas import TechnicalSignals
        sig = TechnicalSignals(as_of=datetime.now(tz=timezone.utc), close=130.0, rsi_14=22.0)
        assert "oversold" in _rsi_reading(sig).lower()

    def test_rsi_neutral(self):
        from nvda_agent.schemas import TechnicalSignals
        sig = TechnicalSignals(as_of=datetime.now(tz=timezone.utc), close=130.0, rsi_14=50.0)
        assert "neutral" in _rsi_reading(sig).lower()

    def test_regime_risk_on(self):
        regime = _make_regime()
        text = _regime_interpretation(regime)
        assert "uptrend" in text.lower() or "risk-on" in text.lower() or "tech" in text.lower()

    def test_confidence_bar_full(self):
        bar = _confidence_bar(1.0)
        assert "█" in bar
        assert "100%" in bar

    def test_confidence_bar_zero(self):
        bar = _confidence_bar(0.0)
        assert "0%" in bar

    def test_confidence_bar_half(self):
        bar = _confidence_bar(0.5)
        assert "50%" in bar
