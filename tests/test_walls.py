"""Tests for options_analytics.walls module."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from gamma_mind.options_analytics.walls import (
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
from gamma_mind.schemas import OptionsChain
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
    """Verify that the previously-TODO functions now produce real values."""

    def test_estimate_pinning_probability_returns_real_value(self, options_chain):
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
        assert 0.0 <= result.probability <= 1.0, "probability must be in [0, 1]"
        assert 0.0 <= result.confidence <= 1.0, "confidence must be in [0, 1]"
        assert result.model_version == "v1.0-logit"
        assert result.days_to_expiry == 5

    def test_estimate_pinning_probability_high_when_at_max_pain(self, options_chain):
        """Probability should be higher when price is at max pain."""
        at_pain = estimate_pinning_probability(
            chain=options_chain,
            max_pain_strike=100.0,
            current_price=100.0,
            days_to_expiry=2,
            atr_14=2.0,
            net_gex=1000.0,
            iv_atm=0.20,
        )
        far_away = estimate_pinning_probability(
            chain=options_chain,
            max_pain_strike=100.0,
            current_price=115.0,
            days_to_expiry=10,
            atr_14=2.0,
            net_gex=-1000.0,
            iv_atm=0.60,
        )
        assert at_pain.probability > far_away.probability

    def test_gamma_squeeze_v2_returns_real_probability(self):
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
        assert 0.0 <= result["squeeze_probability"] <= 1.0
        assert result["model_version"] == "v2.0"
        assert "score_gex_regime" in result

    def test_gamma_squeeze_v2_high_conditions(self):
        """All conditions satisfied → higher probability."""
        high = gamma_squeeze_probability_v2(
            net_gex=-500.0, gamma_flip_level=125.0, current_price=130.0,
            call_wall_oi=80000, atr_14=4.0, trend_score=0.9, iv_atm=0.30,
        )
        low = gamma_squeeze_probability_v2(
            net_gex=500.0, gamma_flip_level=150.0, current_price=130.0,
            call_wall_oi=5000, atr_14=1.0, trend_score=-0.5, iv_atm=0.80,
        )
        assert high["squeeze_probability"] > low["squeeze_probability"]

    def test_call_wall_magnetism_above_spot(self):
        result = call_wall_magnetism(
            call_wall_strike=140.0,
            current_price=130.0,
            call_wall_oi=25000,
            days_to_expiry=3,
            gamma_at_wall=0.02,
        )
        assert 0.0 <= result <= 1.0

    def test_call_wall_magnetism_below_spot_zero(self):
        result = call_wall_magnetism(
            call_wall_strike=120.0,   # below spot
            current_price=130.0,
            call_wall_oi=25000,
            days_to_expiry=3,
            gamma_at_wall=0.02,
        )
        assert result == 0.0

    def test_put_wall_support_below_spot(self):
        result = put_wall_support(
            put_wall_strike=120.0,
            current_price=130.0,
            put_wall_oi=20000,
            days_to_expiry=3,
            gamma_at_wall=0.015,
        )
        assert 0.0 <= result <= 1.0

    def test_put_wall_support_above_spot_zero(self):
        result = put_wall_support(
            put_wall_strike=140.0,   # above spot
            current_price=130.0,
            put_wall_oi=20000,
            days_to_expiry=3,
            gamma_at_wall=0.015,
        )
        assert result == 0.0

    def test_iv_skew_slope_returns_float(self, options_chain):
        result = iv_skew_slope(options_chain)
        # May return None if chain lacks sufficient OTM contracts with IV
        assert result is None or isinstance(result, float)

    def test_iv_skew_slope_slope_sign(self):
        """Typical equity put skew → slope should be negative."""
        from gamma_mind.schemas import OptionContract, OptionType, OptionsChain
        from datetime import date, datetime, timezone

        spot = 130.0
        exp = date(2025, 1, 17)
        contracts = []
        # OTM puts with high IV (put skew)
        for strike, iv in [(115, 0.55), (120, 0.50), (125, 0.45)]:
            contracts.append(OptionContract(
                strike=float(strike), expiration=exp,
                option_type=OptionType.PUT,
                bid=1.0, ask=1.2, last=1.1,
                open_interest=100, iv=iv,
                underlying_price=spot,
            ))
        # OTM calls with lower IV
        for strike, iv in [(135, 0.35), (140, 0.30), (145, 0.25)]:
            contracts.append(OptionContract(
                strike=float(strike), expiration=exp,
                option_type=OptionType.CALL,
                bid=1.0, ask=1.2, last=1.1,
                open_interest=100, iv=iv,
                underlying_price=spot,
            ))
        chain = OptionsChain(
            symbol="TEST", as_of=datetime.now(tz=timezone.utc),
            underlying_price=spot, contracts=contracts, expirations=[exp],
        )
        slope = iv_skew_slope(chain)
        assert slope is not None
        assert slope < 0, f"Expected negative slope (put skew), got {slope}"
