"""Tests for options_analytics.walls module."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from nvda_agent.options_analytics.walls import (
    WallsResult,
    PinningEstimate,
    compute_walls,
    oi_skew,
    estimate_pinning_probability,
    oi_weighted_expected_close,
    gamma_squeeze_probability_v2,
    call_wall_magnetism,
    put_wall_support,
    iv_skew_slope,
)
from nvda_agent.schemas import OptionsChain
from tests.conftest import make_chain, _FUTURE_EXPIRY


# ---------------------------------------------------------------------------
# compute_walls
# ---------------------------------------------------------------------------


class TestComputeWalls:
    def test_returns_walls_result(self, options_chain):
        result = compute_walls(options_chain)
        assert result is not None
        assert isinstance(result, WallsResult)

    def test_call_wall_is_a_listed_strike(self, options_chain):
        result = compute_walls(options_chain)
        assert result is not None
        strikes = {c.strike for c in options_chain.contracts}
        assert result.call_wall_strike in strikes

    def test_put_wall_is_a_listed_strike(self, options_chain):
        result = compute_walls(options_chain)
        assert result is not None
        strikes = {c.strike for c in options_chain.contracts}
        assert result.put_wall_strike in strikes

    def test_call_put_oi_ratio_positive(self, options_chain):
        result = compute_walls(options_chain)
        assert result is not None
        assert result.call_put_oi_ratio > 0

    def test_top_strikes_length(self, options_chain):
        result = compute_walls(options_chain)
        assert result is not None
        assert len(result.top_call_strikes) <= 3
        assert len(result.top_put_strikes) <= 3

    def test_interpretation_is_string(self, options_chain):
        result = compute_walls(options_chain)
        assert result is not None
        assert isinstance(result.interpretation, str)
        assert len(result.interpretation) > 0

    def test_returns_none_for_empty_chain(self):
        empty = OptionsChain(
            symbol="NVDA",
            as_of=datetime.now(tz=timezone.utc),
            underlying_price=100.0,
        )
        result = compute_walls(empty)
        assert result is None

    def test_total_oi_counts(self, options_chain):
        result = compute_walls(options_chain)
        assert result is not None
        assert result.total_call_oi > 0
        assert result.total_put_oi > 0

    def test_call_wall_oi_highest_among_calls(self, options_chain):
        """Call wall should have the highest call OI of all strikes."""
        result = compute_walls(options_chain)
        assert result is not None
        # Aggregate call OI per strike
        from collections import defaultdict
        call_oi: dict[float, int] = defaultdict(int)
        for c in options_chain.contracts:
            if c.is_call and c.expiration == _FUTURE_EXPIRY:
                call_oi[c.strike] += c.open_interest or 0
        max_call_oi = max(call_oi.values())
        assert result.call_wall_oi == max_call_oi


# ---------------------------------------------------------------------------
# oi_skew
# ---------------------------------------------------------------------------


class TestOISkew:
    def test_returns_dict_with_expected_keys(self, options_chain):
        skew = oi_skew(options_chain)
        assert "call_put_ratio" in skew
        assert "put_call_ratio" in skew
        assert "skew_direction" in skew
        assert "call_oi_above" in skew
        assert "put_oi_below" in skew

    def test_skew_direction_is_valid(self, options_chain):
        skew = oi_skew(options_chain)
        assert skew["skew_direction"] in ("bullish", "bearish", "neutral")

    def test_ratios_are_reciprocals(self, options_chain):
        skew = oi_skew(options_chain)
        if skew["call_put_ratio"] > 0 and skew["put_call_ratio"] > 0:
            assert abs(skew["call_put_ratio"] * skew["put_call_ratio"] - 1.0) < 0.01


# ---------------------------------------------------------------------------
# oi_weighted_expected_close
# ---------------------------------------------------------------------------


class TestOIWeightedExpectedClose:
    def test_returns_float_in_price_range(self, options_chain):
        result = oi_weighted_expected_close(options_chain)
        # Should be within the strike range
        if result is not None:
            strikes = [c.strike for c in options_chain.contracts]
            assert min(strikes) <= result <= max(strikes)

    def test_returns_none_for_empty_chain(self):
        empty = OptionsChain(
            symbol="NVDA",
            as_of=datetime.now(tz=timezone.utc),
            underlying_price=100.0,
        )
        result = oi_weighted_expected_close(empty)
        assert result is None


# ---------------------------------------------------------------------------
# TODO function stubs – verify they return sentinel values and don't crash
# ---------------------------------------------------------------------------


class TestTODOStubs:
    def test_estimate_pinning_probability_returns_placeholder(self, options_chain):
        result = estimate_pinning_probability(
            chain=options_chain,
            max_pain_strike=100.0,
            current_price=100.0,
            days_to_expiry=5,
            atr_14=2.0,
            net_gex=-5.0,
            iv_atm=0.40,
        )
        assert isinstance(result, PinningEstimate)
        assert result.probability == -1.0  # sentinel: not computed
        assert result.model_version == "TODO"

    def test_gamma_squeeze_v2_returns_placeholder(self):
        result = gamma_squeeze_probability_v2(
            net_gex=-500.0,
            gamma_flip_level=125.0,
            current_price=130.0,
            call_wall_oi=50000,
            atr_14=3.5,
            trend_score=0.6,
            iv_atm=0.45,
        )
        assert isinstance(result, dict)
        assert result.get("squeeze_probability") == -1.0  # sentinel
        assert "v2-TODO" in result.get("model_version", "")

    def test_call_wall_magnetism_returns_zero_placeholder(self):
        result = call_wall_magnetism(
            call_wall_strike=140.0,
            current_price=130.0,
            call_wall_oi=25000,
            days_to_expiry=3,
            gamma_at_wall=0.02,
        )
        assert result == 0.0  # placeholder

    def test_put_wall_support_returns_zero_placeholder(self):
        result = put_wall_support(
            put_wall_strike=120.0,
            current_price=130.0,
            put_wall_oi=20000,
            days_to_expiry=3,
            gamma_at_wall=0.015,
        )
        assert result == 0.0  # placeholder

    def test_iv_skew_slope_returns_none_placeholder(self, options_chain):
        result = iv_skew_slope(options_chain)
        assert result is None  # placeholder
