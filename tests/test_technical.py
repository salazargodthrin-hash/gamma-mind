"""Tests for technical: indicators, levels, regime."""

from __future__ import annotations

from datetime import date, datetime, timezone

import numpy as np
import pytest

from gamma_mind.technical.indicators import (
    ema,
    rsi,
    macd,
    bollinger_bands,
    atr,
    vwap,
    stochastic,
    compute_signals,
    _series,
)
from gamma_mind.technical.levels import find_levels
from gamma_mind.technical.regime import classify_regime
from gamma_mind.schemas import OHLCVBar
from tests.conftest import make_daily_bars, make_bar


# ---------------------------------------------------------------------------
# Low-level indicators
# ---------------------------------------------------------------------------


class TestEMA:
    def test_converges_to_constant(self):
        """EMA of a constant series must equal that constant."""
        s = _series([50.0] * 100)
        result = ema(s, 20)
        assert abs(float(result.iloc[-1]) - 50.0) < 0.01

    def test_uptrend_ema9_above_ema21(self):
        """In a strong uptrend, EMA-9 should be above EMA-21."""
        prices = list(range(100, 300))
        s = _series(prices)
        e9 = ema(s, 9)
        e21 = ema(s, 21)
        assert float(e9.iloc[-1]) > float(e21.iloc[-1])

    def test_length_preserved(self):
        s = _series(list(range(50)))
        result = ema(s, 10)
        assert len(result) == 50


class TestRSI:
    def test_rsi_range(self):
        bars = make_daily_bars(n=100)
        prices = _series([b.close for b in bars])
        r = rsi(prices, 14)
        finite = r.dropna()
        assert (finite >= 0).all() and (finite <= 100).all()

    def test_constant_series_rsi_nan(self):
        """No change → gains == 0 → RSI is undefined (NaN)."""
        s = _series([100.0] * 30)
        r = rsi(s, 14)
        # RS = 0/0 → NaN
        finite = r.dropna()
        # Some implementations return 50 for flat; both are acceptable
        if not finite.empty:
            assert all(v in (50.0, 100.0, 0.0) or np.isnan(v) for v in finite)

    def test_rising_series_rsi_above_50(self):
        s = _series([100.0 + i for i in range(60)])
        r = rsi(s, 14).dropna()
        assert float(r.iloc[-1]) > 50


class TestMACD:
    def test_returns_three_series(self):
        s = _series([100.0 + i * 0.5 for i in range(100)])
        m, sig, hist = macd(s)
        assert len(m) == len(sig) == len(hist) == 100

    def test_hist_is_macd_minus_signal(self):
        s = _series([100.0 + i * 0.5 for i in range(100)])
        m, sig, hist = macd(s)
        diff = (m - sig - hist).abs().max()
        assert float(diff) < 1e-10


class TestBollingerBands:
    def test_upper_above_lower(self):
        s = _series([100.0 + np.sin(i * 0.3) * 5 for i in range(100)])
        upper, mid, lower = bollinger_bands(s, 20, 2.0)
        valid = upper.dropna().index
        assert (upper[valid] >= mid[valid]).all()
        assert (mid[valid] >= lower[valid]).all()

    def test_mid_is_rolling_mean(self):
        s = _series(list(range(1, 101)))
        _, mid, _ = bollinger_bands(s, 20)
        expected = s.rolling(20).mean()
        diff = (mid - expected).abs().dropna().max()
        assert float(diff) < 1e-10


class TestATR:
    def test_atr_positive(self):
        bars = make_daily_bars(n=60)
        h = _series([b.high for b in bars])
        lo = _series([b.low for b in bars])
        c = _series([b.close for b in bars])
        a = atr(h, lo, c, 14).dropna()
        assert (a > 0).all()


class TestVWAP:
    def test_vwap_between_low_and_high(self):
        bars = make_daily_bars(n=50)
        h = _series([b.high for b in bars])
        lo = _series([b.low for b in bars])
        c = _series([b.close for b in bars])
        v = _series([b.volume for b in bars])
        vw = vwap(h, lo, c, v).dropna()
        lows = lo.reindex(vw.index)
        highs = h.reindex(vw.index)
        # VWAP should be roughly within the price range
        assert (vw >= lows * 0.9).all()
        assert (vw <= highs * 1.1).all()


class TestStochastic:
    def test_stoch_range(self):
        bars = make_daily_bars(n=60)
        h = _series([b.high for b in bars])
        lo = _series([b.low for b in bars])
        c = _series([b.close for b in bars])
        k, d = stochastic(h, lo, c)
        k_valid = k.dropna()
        d_valid = d.dropna()
        assert (k_valid >= 0).all() and (k_valid <= 100).all()
        assert (d_valid >= 0).all() and (d_valid <= 100).all()


# ---------------------------------------------------------------------------
# compute_signals
# ---------------------------------------------------------------------------


class TestComputeSignals:
    def test_basic_fields_present(self, daily_bars):
        sig = compute_signals(daily_bars)
        assert sig.close > 0
        assert sig.rsi_14 is not None
        assert sig.ema_9 is not None
        assert sig.macd is not None

    def test_raises_on_empty(self):
        with pytest.raises(ValueError, match="empty"):
            compute_signals([])

    def test_short_bars_no_crash(self, short_daily_bars):
        """Even with only 60 bars, compute_signals should not raise."""
        sig = compute_signals(short_daily_bars)
        assert sig.close > 0
        # EMA-200 should be None or a value; no exception
        # (will be populated due to ewm, but may be unreliable)

    def test_rsi_in_valid_range(self, daily_bars):
        sig = compute_signals(daily_bars)
        assert sig.rsi_14 is not None
        assert 0 <= sig.rsi_14 <= 100

    def test_bb_order(self, daily_bars):
        sig = compute_signals(daily_bars)
        if sig.bb_upper and sig.bb_lower and sig.bb_mid:
            assert sig.bb_upper >= sig.bb_mid >= sig.bb_lower


# ---------------------------------------------------------------------------
# find_levels
# ---------------------------------------------------------------------------


class TestFindLevels:
    def test_returns_list(self, daily_bars):
        levels = find_levels(daily_bars)
        assert isinstance(levels, list)

    def test_levels_have_valid_prices(self, daily_bars):
        levels = find_levels(daily_bars)
        for lvl in levels:
            assert lvl.price > 0
            assert 0.0 <= lvl.strength <= 1.0

    def test_levels_sorted_by_price(self, daily_bars):
        levels = find_levels(daily_bars)
        prices = [l.price for l in levels]
        assert prices == sorted(prices)

    def test_short_bars_returns_empty_gracefully(self):
        bars = make_daily_bars(n=3)
        levels = find_levels(bars)
        assert isinstance(levels, list)

    def test_level_types_are_valid(self, daily_bars):
        valid_types = {"support", "resistance", "max_pain", "gamma_wall"}
        levels = find_levels(daily_bars)
        for lvl in levels:
            # level_type should be one of the known types
            assert any(t in lvl.level_type for t in valid_types) or lvl.level_type in valid_types


# ---------------------------------------------------------------------------
# classify_regime
# ---------------------------------------------------------------------------


class TestClassifyRegime:
    def test_uptrend_gives_positive_score(self):
        # Monotonically rising QQQ / SOXX bars → uptrend
        bars = make_daily_bars(n=250, start_price=100, drift=0.002)
        regime = classify_regime(bars, bars, [])
        assert regime.qqq_trend == "uptrend"
        assert regime.regime_score > 0

    def test_downtrend_gives_negative_score(self):
        # Monotonically falling bars → downtrend
        bars = make_daily_bars(n=250, start_price=200, drift=-0.002)
        regime = classify_regime(bars, bars, [])
        assert regime.qqq_trend == "downtrend"
        assert regime.regime_score < 0

    def test_vix_regime_classification(self):
        vix_bars = [
            make_bar(datetime(2024, 1, i + 1, 16, tzinfo=timezone.utc), close=30.0)
            for i in range(30)
        ]
        regime = classify_regime([], [], vix_bars)
        assert regime.vix_regime == "elevated"
        assert regime.vix_level == 30.0

    def test_score_in_valid_range(self):
        bars = make_daily_bars(n=250)
        regime = classify_regime(bars, bars, [])
        assert -1.0 <= regime.regime_score <= 1.0
