"""Unit tests for the 6 new scoring/aggregation tools in tools/analytics.py.

No providers or network access needed — tools are instantiated directly.
"""

from __future__ import annotations

import math
import sys
import os

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nvda_agent.multi_agent.tools.analytics import (
    AggregateForecastSignalsTool,
    AssessDataQualityTool,
    ComputePositioningMetricsTool,
    EstimateWeeklyMoveTool,
    ScoreOptionsSignalsTool,
    ScoreTechnicalSignalsTool,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ta_run(**signals):
    tool = ScoreTechnicalSignalsTool()
    result = tool.run(signals=signals)
    assert result.success, result.error
    return result.data


def _op_run(**snapshot):
    tool = ScoreOptionsSignalsTool()
    result = tool.run(snapshot=snapshot)
    assert result.success, result.error
    return result.data


def _pos_run(gex_data=None, walls_data=None, iv_data=None, spot=100.0, max_pain=None):
    tool = ComputePositioningMetricsTool()
    result = tool.run(
        gex_data=gex_data or {},
        walls_data=walls_data or {},
        iv_data=iv_data or {},
        spot=spot,
        max_pain=max_pain,
    )
    assert result.success, result.error
    return result.data


def _agg_run(**kwargs):
    tool = AggregateForecastSignalsTool()
    result = tool.run(**kwargs)
    assert result.success, result.error
    return result.data


def _move_run(**kwargs):
    tool = EstimateWeeklyMoveTool()
    result = tool.run(**kwargs)
    assert result.success, result.error
    return result.data


def _dq_run(bars, chain_data):
    tool = AssessDataQualityTool()
    result = tool.run(bars=bars, chain_data=chain_data)
    assert result.success, result.error
    return result.data


# ---------------------------------------------------------------------------
# ScoreTechnicalSignalsTool
# ---------------------------------------------------------------------------

class TestScoreTechnicalSignalsTool:

    def test_bullish(self):
        data = _ta_run(
            close=110.0, ema21=105.0, ema50=100.0, ema200=95.0,
            rsi14=60.0, macd_hist=0.5,
            bb_upper=115.0, bb_lower=90.0, stoch_k=60.0, stoch_d=50.0, vwap=108.0,
        )
        assert "bullish" in data["bias"]

    def test_bearish(self):
        data = _ta_run(
            close=90.0, ema21=100.0, ema50=105.0, ema200=110.0,
            rsi14=35.0, macd_hist=-0.3,
            bb_upper=115.0, bb_lower=85.0, stoch_k=30.0, stoch_d=40.0, vwap=95.0,
        )
        assert "bearish" in data["bias"]

    def test_capped_when_ema_macd_disagree(self):
        # EMA trend bullish, MACD bearish → capped
        data = _ta_run(
            close=110.0, ema21=105.0, ema50=100.0, ema200=95.0,
            rsi14=55.0, macd_hist=-0.2,
            bb_upper=115.0, bb_lower=90.0, stoch_k=60.0, stoch_d=55.0, vwap=108.0,
        )
        assert data["capped"] is True
        assert abs(data["effective_score"]) <= 0.55

    def test_score_components_has_expected_keys(self):
        data = _ta_run(
            close=110.0, ema21=105.0, ema50=100.0, ema200=95.0,
            rsi14=60.0, macd_hist=0.5,
            bb_upper=115.0, bb_lower=90.0, stoch_k=60.0, stoch_d=50.0, vwap=108.0,
        )
        for key in ("ema_trend", "rsi", "macd"):
            assert key in data["score_components"], f"Missing key: {key}"

    def test_empty_signals_neutral(self):
        # When all indicators are None, composite=0.0 → from_magnitude(0.0) = "neutral"
        data = _ta_run(close=None, ema21=None, ema50=None, ema200=None,
                       rsi14=None, macd_hist=None, bb_upper=None, bb_lower=None,
                       stoch_k=None, stoch_d=None, vwap=None)
        assert data["bias"] in ("inconclusive", "neutral")


# ---------------------------------------------------------------------------
# ScoreOptionsSignalsTool
# ---------------------------------------------------------------------------

class TestScoreOptionsSignalsTool:

    def test_bullish_maxpain_above_spot(self):
        data = _op_run(spot_price=100.0, max_pain=105.0)
        assert data["composite"] > 0

    def test_callheavy_skew_bullish(self):
        data = _op_run(spot_price=100.0, oi_skew_interpretation="call_heavy")
        assert data["composite"] > 0

    def test_empty_snapshot_zero_composite(self):
        data = _op_run()
        assert data["composite"] == 0.0


# ---------------------------------------------------------------------------
# ComputePositioningMetricsTool
# ---------------------------------------------------------------------------

class TestComputePositioningMetricsTool:

    def test_neg_gex_call_wall_above_squeeze_risk(self):
        data = _pos_run(
            gex_data={"regime": "negative_gamma", "total_gex": -5e8, "gamma_flip": None},
            walls_data={"call_wall": 103.0, "put_wall": 95.0},
            iv_data={"atm_iv": 0.30},
            spot=100.0,
        )
        assert data["squeeze_risk"] > 0

    def test_pos_gex_dealer_bias_bearish(self):
        data = _pos_run(
            gex_data={"regime": "positive_gamma", "total_gex": 5e8, "gamma_flip": None},
            walls_data={},
            iv_data={"atm_iv": 0.25},
            spot=100.0,
        )
        assert data["dealer_bias"] == "bearish"
        assert data["squeeze_risk"] == pytest.approx(0.05)

    def test_pinning_prob_near_max_pain(self):
        data = _pos_run(
            gex_data={"regime": "positive_gamma", "total_gex": 1e8, "gamma_flip": None},
            walls_data={},
            iv_data={"atm_iv": 0.20},
            spot=100.0,
            max_pain=100.5,  # 0.5% from spot
        )
        assert data["pinning_probability"] > 0.3

    def test_transition_risk_near_gamma_flip(self):
        # gamma_flip 1% from spot → transition_risk > 0
        data = _pos_run(
            gex_data={"regime": "negative_gamma", "total_gex": -3e8, "gamma_flip": 101.0},
            walls_data={},
            iv_data={"atm_iv": 0.30},
            spot=100.0,
        )
        assert data["transition_risk"] > 0

    def test_no_data_all_zeros(self):
        data = _pos_run(gex_data={}, walls_data={}, iv_data={}, spot=0.0)
        assert data["squeeze_risk"] == 0.0
        assert data["pinning_probability"] == 0.0
        assert data["transition_risk"] == 0.0


# ---------------------------------------------------------------------------
# AggregateForecastSignalsTool
# ---------------------------------------------------------------------------

class TestAggregateForecastSignalsTool:

    def test_mixed_signals_near_zero(self):
        data = _agg_run(
            technical_signal="bullish",
            options_signal="bearish",
            mm_signal="inconclusive",
            technical_confidence=0.65,
            options_confidence=0.65,
            mm_confidence=0.5,
        )
        # 0.40*bullish + 0.40*bearish ≈ 0
        assert abs(data["composite_score"]) < 0.15

    def test_all_bullish_positive_composite(self):
        data = _agg_run(
            technical_signal="bullish",
            options_signal="bullish",
            mm_signal="mildly_bullish",
            technical_confidence=0.7,
            options_confidence=0.7,
            mm_confidence=0.6,
        )
        assert data["composite_score"] > 0

    def test_missing_inputs_uses_available(self):
        # Only options signal present (bullish)
        data = _agg_run(
            technical_signal=None,
            options_signal="bullish",
            mm_signal=None,
            technical_confidence=0.0,
            options_confidence=0.65,
            mm_confidence=0.0,
        )
        # Should be 0.40 * magnitude("bullish")
        from nvda_agent.multi_agent.schemas.base import AgentSignal
        expected = 0.40 * AgentSignal("bullish").magnitude()
        assert data["composite_score"] == pytest.approx(expected, abs=1e-6)


# ---------------------------------------------------------------------------
# EstimateWeeklyMoveTool
# ---------------------------------------------------------------------------

class TestEstimateWeeklyMoveTool:

    def test_iv_based(self):
        spot = 100.0
        atm_iv = 0.40
        data = _move_run(spot=spot, atm_iv=atm_iv, atr14=None, composite=0.0)
        expected_1s = spot * atm_iv * math.sqrt(5 / 252)
        assert data["weekly_1sigma"] == pytest.approx(expected_1s, rel=1e-4)
        assert data["iv_based"] is True

    def test_atr_fallback(self):
        atr = 5.0
        data = _move_run(spot=100.0, atm_iv=None, atr14=atr, composite=0.0)
        expected_1s = atr * math.sqrt(5)
        assert data["weekly_1sigma"] == pytest.approx(expected_1s, rel=1e-4)
        assert data["iv_based"] is False

    def test_default_fallback(self):
        data = _move_run(spot=100.0, atm_iv=None, atr14=None, composite=0.0)
        assert data["weekly_1sigma"] == pytest.approx(100.0 * 0.04, rel=1e-4)
        assert data["iv_based"] is False

    def test_bullish_shift_raises_point_estimate(self):
        data = _move_run(spot=100.0, atm_iv=0.30, composite=1.0)
        assert data["point_estimate"] > 100.0

    def test_bearish_shift_lowers_point_estimate(self):
        data = _move_run(spot=100.0, atm_iv=0.30, composite=-1.0)
        assert data["point_estimate"] < 100.0


# ---------------------------------------------------------------------------
# AssessDataQualityTool
# ---------------------------------------------------------------------------

def _make_chain(n_contracts_per_exp: int, n_exps: int = 2) -> dict:
    contracts_by_exp = {
        f"2026-{3+i:02d}-20": [{"strike": 100 + j} for j in range(n_contracts_per_exp)]
        for i in range(n_exps)
    }
    return {"contracts_by_expiration": contracts_by_exp}


class TestAssessDataQualityTool:

    def test_good_quality(self):
        bars = [{}] * 90
        chain = _make_chain(15, 2)  # 30 contracts total → "good"
        data = _dq_run(bars, chain)
        assert data["ohlcv_quality"] == "good"
        assert data["options_quality"] == "good"
        assert data["ohlcv_bars_count"] == 90

    def test_partial_ohlcv(self):
        bars = [{}] * 35
        chain = _make_chain(15, 2)
        data = _dq_run(bars, chain)
        assert data["ohlcv_quality"] == "partial"

    def test_poor_ohlcv(self):
        bars = [{}] * 5
        data = _dq_run(bars, {})
        assert data["ohlcv_quality"] == "poor"

    def test_empty_chain_poor_options(self):
        bars = [{}] * 90
        data = _dq_run(bars, {})
        assert data["options_quality"] == "poor"
        assert data["options_contracts"] == 0
