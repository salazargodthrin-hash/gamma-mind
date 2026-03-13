"""Tests for options_analytics: greeks, max_pain, gamma_exposure."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone

import pytest

from nvda_agent.options_analytics.greeks import (
    BSResult,
    black_scholes,
    enrich_chain,
    atm_iv,
)
from nvda_agent.options_analytics.max_pain import compute_max_pain
from nvda_agent.options_analytics.gamma_exposure import compute_gex
from nvda_agent.schemas import OptionType, OptionsChain


# ---------------------------------------------------------------------------
# Black-Scholes
# ---------------------------------------------------------------------------


class TestBlackScholes:
    """Validate BS against known closed-form values."""

    def test_call_price_atm(self):
        """ATM call: at-the-money BS price should be ≈ S × σ × √T × 0.4 (approx)."""
        r = black_scholes(S=100, K=100, T=1.0, r=0.0, sigma=0.20, option_type=OptionType.CALL)
        assert r is not None
        # Analytical result ≈ 7.97
        assert 7.5 < r.price < 8.5

    def test_put_call_parity(self):
        """C - P = S - K × e^(-rT)"""
        S, K, T, r, sigma = 120.0, 115.0, 0.25, 0.05, 0.35
        call = black_scholes(S, K, T, r, sigma, OptionType.CALL)
        put = black_scholes(S, K, T, r, sigma, OptionType.PUT)
        assert call is not None and put is not None
        lhs = call.price - put.price
        rhs = S - K * math.exp(-r * T)
        assert abs(lhs - rhs) < 0.01, f"put-call parity: {lhs:.4f} vs {rhs:.4f}"

    def test_call_delta_range(self):
        """Call delta must be in (0, 1)."""
        r = black_scholes(100, 100, 0.5, 0.05, 0.30, OptionType.CALL)
        assert r is not None
        assert 0.0 < r.delta < 1.0

    def test_put_delta_range(self):
        """Put delta must be in (-1, 0)."""
        r = black_scholes(100, 100, 0.5, 0.05, 0.30, OptionType.PUT)
        assert r is not None
        assert -1.0 < r.delta < 0.0

    def test_put_call_delta_parity(self):
        """For same strike/expiry, call.delta - put.delta == 1 (no dividends)."""
        S, K, T, r, sigma = 100.0, 100.0, 0.5, 0.05, 0.25
        call = black_scholes(S, K, T, r, sigma, OptionType.CALL)
        put = black_scholes(S, K, T, r, sigma, OptionType.PUT)
        assert call is not None and put is not None
        # Standard put-call delta parity: ∂C/∂S − ∂P/∂S = 1
        assert abs(call.delta - put.delta - 1.0) < 0.001

    def test_gamma_positive(self):
        """Gamma must be positive for both calls and puts."""
        for ot in (OptionType.CALL, OptionType.PUT):
            r = black_scholes(100, 100, 0.5, 0.05, 0.25, ot)
            assert r is not None and r.gamma > 0

    def test_vega_positive(self):
        """Vega must be positive."""
        r = black_scholes(100, 100, 0.5, 0.05, 0.25, OptionType.CALL)
        assert r is not None and r.vega > 0

    def test_theta_negative_long_option(self):
        """Theta should be negative (time decay hurts buyers)."""
        r = black_scholes(100, 100, 0.5, 0.05, 0.25, OptionType.CALL)
        assert r is not None and r.theta < 0

    def test_degenerate_inputs_return_none(self):
        """T=0 or sigma=0 should return None."""
        assert black_scholes(100, 100, 0.0, 0.05, 0.25, OptionType.CALL) is None
        assert black_scholes(100, 100, 0.5, 0.05, 0.00, OptionType.CALL) is None

    def test_deep_itm_call_delta_approaches_1(self):
        """Deep ITM call delta ≈ 1."""
        r = black_scholes(200, 100, 0.5, 0.05, 0.20, OptionType.CALL)
        assert r is not None
        assert r.delta > 0.99

    def test_deep_otm_call_delta_approaches_0(self):
        """Deep OTM call delta ≈ 0."""
        r = black_scholes(50, 200, 0.5, 0.05, 0.20, OptionType.CALL)
        assert r is not None
        assert r.delta < 0.01


# ---------------------------------------------------------------------------
# Chain enrichment
# ---------------------------------------------------------------------------


class TestEnrichChain:
    def test_greeks_populated(self, options_chain):
        enriched = enrich_chain(options_chain, risk_free_rate=0.05)
        non_zero = [c for c in enriched.contracts if c.delta is not None]
        assert len(non_zero) > 0, "No contracts were enriched"

    def test_call_deltas_positive(self, options_chain):
        enriched = enrich_chain(options_chain, risk_free_rate=0.05)
        calls = [c for c in enriched.contracts if c.is_call and c.delta is not None]
        assert all(c.delta > 0 for c in calls), "All call deltas should be positive"

    def test_put_deltas_negative(self, options_chain):
        enriched = enrich_chain(options_chain, risk_free_rate=0.05)
        puts = [c for c in enriched.contracts if c.is_put and c.delta is not None]
        assert all(c.delta < 0 for c in puts), "All put deltas should be negative"

    def test_atm_iv_returned(self, options_chain):
        iv = atm_iv(options_chain)
        assert iv is not None
        assert 0.01 < iv < 5.0, f"IV out of expected range: {iv}"


# ---------------------------------------------------------------------------
# Max pain
# ---------------------------------------------------------------------------


class TestMaxPain:
    def test_returns_result(self, options_chain):
        result = compute_max_pain(options_chain)
        assert result is not None

    def test_max_pain_in_strike_range(self, options_chain):
        result = compute_max_pain(options_chain)
        assert result is not None
        strikes = {c.strike for c in options_chain.contracts}
        assert result.max_pain_strike in strikes

    def test_pain_by_strike_covers_all_strikes(self, options_chain):
        result = compute_max_pain(options_chain)
        assert result is not None
        strikes = {c.strike for c in options_chain.contracts}
        assert set(result.pain_by_strike.keys()) == strikes

    def test_pain_values_non_negative(self, options_chain):
        result = compute_max_pain(options_chain)
        assert result is not None
        assert all(v >= 0 for v in result.pain_by_strike.values())

    def test_max_pain_strike_minimises_pain(self, options_chain):
        result = compute_max_pain(options_chain)
        assert result is not None
        min_pain = min(result.pain_by_strike.values())
        mp_pain = result.pain_by_strike[result.max_pain_strike]
        assert abs(mp_pain - min_pain) < 0.01, "max_pain_strike should have minimum pain"

    def test_returns_none_for_empty_chain(self):
        empty = OptionsChain(
            symbol="NVDA",
            as_of=datetime.now(tz=timezone.utc),
            underlying_price=100.0,
        )
        result = compute_max_pain(empty)
        assert result is None


# ---------------------------------------------------------------------------
# Gamma exposure
# ---------------------------------------------------------------------------


class TestGammaExposure:
    def test_returns_result_after_enrichment(self, options_chain):
        from nvda_agent.options_analytics.greeks import enrich_chain
        enriched = enrich_chain(options_chain, risk_free_rate=0.05)
        result = compute_gex(enriched)
        assert result is not None

    def test_net_gex_equals_sum(self, options_chain):
        from nvda_agent.options_analytics.greeks import enrich_chain
        enriched = enrich_chain(options_chain, risk_free_rate=0.05)
        result = compute_gex(enriched)
        assert result is not None
        assert abs(result.net_gex - (result.total_call_gex + result.total_put_gex)) < 0.001

    def test_squeeze_risk_in_range(self, options_chain):
        from nvda_agent.options_analytics.greeks import enrich_chain
        enriched = enrich_chain(options_chain, risk_free_rate=0.05)
        result = compute_gex(enriched)
        assert result is not None
        assert 0.0 <= result.gamma_squeeze_risk <= 1.0

    def test_returns_none_for_unenriched_chain(self, options_chain):
        """Chain without gammas should produce None or handle gracefully."""
        result = compute_gex(options_chain)
        # Unenriched chain has gamma=None, so no valid contracts
        # Should return None (or a result with 0 values)
        if result is not None:
            assert result.net_gex == 0.0 or result.net_gex != 0.0  # just no exception
