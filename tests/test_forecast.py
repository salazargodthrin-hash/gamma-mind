"""Tests for the forecast engine."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from gamma_mind.forecast.engine import (
    _technical_score,
    _options_score,
    _bias_from_score,
    _confidence_from_score,
    _friday_range,
    _days_to_next_friday,
    run_forecast,
)
from gamma_mind.schemas import (
    Bias,
    GammaExposure,
    MarketRegime,
    MaxPainResult,
    OptionsChain,
    TechnicalSignals,
)
from tests.conftest import make_chain, make_daily_bars


def _make_signals(
    close: float = 100.0,
    rsi: float | None = 55.0,
    ema_9: float | None = 101.0,
    ema_21: float | None = 99.0,
    ema_50: float | None = 97.0,
    macd_hist: float | None = 0.3,
    atr_14: float | None = 2.0,
) -> TechnicalSignals:
    return TechnicalSignals(
        as_of=datetime.now(tz=timezone.utc),
        close=close,
        rsi_14=rsi,
        ema_9=ema_9,
        ema_21=ema_21,
        ema_50=ema_50,
        macd_hist=macd_hist,
        atr_14=atr_14,
    )


def _make_regime(score: float = 0.5) -> MarketRegime:
    return MarketRegime(
        as_of=datetime.now(tz=timezone.utc),
        qqq_trend="uptrend",
        soxx_trend="uptrend",
        vix_level=18.0,
        vix_regime="normal",
        regime_score=score,
    )


# ---------------------------------------------------------------------------
# Sub-score tests
# ---------------------------------------------------------------------------


class TestTechnicalScore:
    def test_bullish_stack_positive_score(self):
        sig = _make_signals(close=105, ema_9=104, ema_21=102, ema_50=100, rsi=60, macd_hist=0.5)
        score = _technical_score(sig)
        assert score > 0

    def test_bearish_stack_negative_score(self):
        sig = _make_signals(close=95, ema_9=97, ema_21=99, ema_50=101, rsi=40, macd_hist=-0.5)
        score = _technical_score(sig)
        assert score < 0

    def test_score_in_range(self):
        sig = _make_signals()
        score = _technical_score(sig)
        assert -1.0 <= score <= 1.0

    def test_overbought_rsi_bearish(self):
        sig = _make_signals(rsi=80.0, ema_9=None, ema_21=None, ema_50=None, macd_hist=None)
        score = _technical_score(sig)
        assert score < 0

    def test_no_data_returns_zero(self):
        sig = TechnicalSignals(
            as_of=datetime.now(tz=timezone.utc),
            close=100.0,
        )
        score = _technical_score(sig)
        assert score == 0.0


class TestOptionsScore:
    def test_max_pain_above_current_is_bullish(self):
        mp = MaxPainResult(
            as_of=datetime.now(tz=timezone.utc),
            expiration=date(2024, 12, 20),
            max_pain_strike=105.0,
            pain_by_strike={105.0: 1000},
        )
        score = _options_score(gex=None, max_pain=mp, current_price=100.0)
        assert score > 0

    def test_max_pain_below_current_is_bearish(self):
        mp = MaxPainResult(
            as_of=datetime.now(tz=timezone.utc),
            expiration=date(2024, 12, 20),
            max_pain_strike=95.0,
            pain_by_strike={95.0: 1000},
        )
        score = _options_score(gex=None, max_pain=mp, current_price=100.0)
        assert score < 0

    def test_no_data_returns_zero(self):
        score = _options_score(gex=None, max_pain=None, current_price=100.0)
        assert score == 0.0


# ---------------------------------------------------------------------------
# Bias and confidence
# ---------------------------------------------------------------------------


class TestBiasConfidence:
    @pytest.mark.parametrize(
        "score, expected_bias",
        [
            (0.5, Bias.BULLISH),
            (-0.5, Bias.BEARISH),
            (0.0, Bias.NEUTRAL),
            (0.14, Bias.NEUTRAL),
            (0.16, Bias.BULLISH),
        ],
    )
    def test_bias_classification(self, score, expected_bias):
        assert _bias_from_score(score) == expected_bias

    def test_confidence_at_zero_score_is_half(self):
        assert _confidence_from_score(0.0) == pytest.approx(0.50)

    def test_confidence_at_unit_score_is_high(self):
        assert _confidence_from_score(1.0) == pytest.approx(0.90)

    def test_confidence_monotone(self):
        c1 = _confidence_from_score(0.3)
        c2 = _confidence_from_score(0.7)
        assert c1 < c2


# ---------------------------------------------------------------------------
# Friday range
# ---------------------------------------------------------------------------


class TestFridayRange:
    def test_iv_based_range_is_symmetric_when_score_zero(self):
        target, lo1, hi1, lo2, hi2 = _friday_range(
            current_price=100.0,
            composite_score=0.0,
            iv_atm=0.40,
            atr_14=None,
            days_to_friday=5,
        )
        # With zero bias, target ≈ current_price
        assert abs(target - 100.0) < 0.5
        # Range should be symmetric around target
        assert abs((target - lo1) - (hi1 - target)) < 0.01

    def test_atr_fallback_works(self):
        target, lo1, hi1, _, _ = _friday_range(
            current_price=100.0,
            composite_score=0.0,
            iv_atm=None,
            atr_14=2.0,
            days_to_friday=5,
        )
        import math
        expected_em = math.sqrt(5) * 2.0
        assert abs((hi1 - lo1) / 2 - expected_em) < 0.01

    def test_bullish_score_shifts_target_up(self):
        target_bull, _, _, _, _ = _friday_range(100.0, 0.8, 0.40, None, 5)
        target_neut, _, _, _, _ = _friday_range(100.0, 0.0, 0.40, None, 5)
        assert target_bull > target_neut

    def test_2s_range_wider_than_1s(self):
        _, lo1, hi1, lo2, hi2 = _friday_range(100.0, 0.0, 0.40, None, 5)
        assert lo2 < lo1 and hi2 > hi1

    def test_days_to_next_friday_valid(self):
        days = _days_to_next_friday()
        assert 1 <= days <= 7


# ---------------------------------------------------------------------------
# Integration: run_forecast
# ---------------------------------------------------------------------------


class TestRunForecast:
    def test_returns_forecast_result(self, technical_signals, market_regime):
        from gamma_mind.technical.levels import find_levels

        levels = find_levels(make_daily_bars(252))
        result = run_forecast(
            symbol="NVDA",
            current_price=100.0,
            signals=technical_signals,
            regime=market_regime,
            levels=levels,
        )
        assert result.symbol == "NVDA"
        assert result.current_price == 100.0
        assert -1.0 <= result.composite_score <= 1.0

    def test_weights_must_sum_to_one(self, technical_signals, market_regime):
        from gamma_mind.technical.levels import find_levels

        levels = find_levels(make_daily_bars(252))
        with pytest.raises(ValueError, match="sum to 1.0"):
            run_forecast(
                symbol="NVDA",
                current_price=100.0,
                signals=technical_signals,
                regime=market_regime,
                levels=levels,
                technical_weight=0.5,
                options_weight=0.5,
                regime_weight=0.5,
            )

    def test_friday_range_is_ordered(self, technical_signals, market_regime):
        from gamma_mind.technical.levels import find_levels

        levels = find_levels(make_daily_bars(252))
        result = run_forecast(
            symbol="NVDA",
            current_price=100.0,
            signals=technical_signals,
            regime=market_regime,
            levels=levels,
        )
        assert result.friday_range_low_2s <= result.friday_range_low
        assert result.friday_range_low <= result.target_friday_close
        assert result.target_friday_close <= result.friday_range_high
        assert result.friday_range_high <= result.friday_range_high_2s

    def test_key_levels_include_max_pain_when_provided(
        self, technical_signals, market_regime
    ):
        from gamma_mind.technical.levels import find_levels

        mp = MaxPainResult(
            as_of=datetime.now(tz=timezone.utc),
            expiration=date(2024, 12, 20),
            max_pain_strike=98.0,
            pain_by_strike={98.0: 1000},
        )
        levels = find_levels(make_daily_bars(252))
        result = run_forecast(
            symbol="NVDA",
            current_price=100.0,
            signals=technical_signals,
            regime=market_regime,
            levels=levels,
            max_pain=mp,
        )
        max_pain_levels = [l for l in result.key_levels if l.level_type == "max_pain"]
        assert len(max_pain_levels) == 1
        assert max_pain_levels[0].price == 98.0
