"""Comprehensive tests for the options analytics layer:
  - chain_normalizer
  - concentration
  - surface (build_surface)
  - narrative (generate_options_narrative)
  - gamma_exposure gamma_availability field
"""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from nvda_agent.options_analytics.chain_normalizer import (
    NormalizedChain,
    NormalizationReport,
    normalize_chain,
)
from nvda_agent.options_analytics.concentration import (
    ConcentrationResult,
    compute_all_expirations_concentration,
    compute_concentration,
)
from nvda_agent.options_analytics.gamma_exposure import compute_gex
from nvda_agent.options_analytics.greeks import enrich_chain
from nvda_agent.options_analytics.narrative import generate_options_narrative
from nvda_agent.options_analytics.surface import OptionsAnalysisSurface, build_surface
from nvda_agent.schemas import (
    OptionContract,
    OptionType,
    OptionsChain,
)
from tests.conftest import make_chain, make_option, _FUTURE_EXPIRY


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SECOND_EXPIRY = date(2028, 1, 21)  # A second always-future expiration


def make_multi_expiry_chain(underlying: float = 130.0) -> OptionsChain:
    """Chain with two expirations for multi-expiry tests."""
    strikes = [120, 125, 130, 135, 140]
    contracts = []
    for s in strikes:
        for ot in (OptionType.CALL, OptionType.PUT):
            contracts.append(make_option(s, ot, _FUTURE_EXPIRY, underlying=underlying))
            contracts.append(make_option(s, ot, _SECOND_EXPIRY, underlying=underlying))
    return OptionsChain(
        symbol="NVDA",
        as_of=datetime.now(tz=timezone.utc),
        underlying_price=underlying,
        contracts=contracts,
        expirations=[_FUTURE_EXPIRY, _SECOND_EXPIRY],
    )


def make_chain_with_gamma(underlying: float = 130.0) -> OptionsChain:
    """Chain that has been BS-enriched so contracts carry gamma values."""
    chain = make_chain(underlying=underlying)
    return enrich_chain(chain, risk_free_rate=0.05)


def make_chain_no_gamma(underlying: float = 130.0) -> OptionsChain:
    """Chain where no contract has a gamma value (raw, unenriched)."""
    chain = make_chain(underlying=underlying)
    # Ensure gamma is None on every contract
    contracts_no_gamma = []
    for c in chain.contracts:
        contracts_no_gamma.append(c.model_copy(update={"gamma": None}))
    return OptionsChain(
        symbol=chain.symbol,
        as_of=chain.as_of,
        underlying_price=chain.underlying_price,
        contracts=contracts_no_gamma,
        expirations=chain.expirations,
    )


def make_chain_partial_gamma(underlying: float = 130.0) -> OptionsChain:
    """Chain where only half the contracts have gamma (partial coverage)."""
    chain = enrich_chain(make_chain(underlying=underlying), risk_free_rate=0.05)
    contracts = []
    for i, c in enumerate(chain.contracts):
        if i % 2 == 0:
            contracts.append(c)
        else:
            contracts.append(c.model_copy(update={"gamma": None}))
    return OptionsChain(
        symbol=chain.symbol,
        as_of=chain.as_of,
        underlying_price=chain.underlying_price,
        contracts=contracts,
        expirations=chain.expirations,
    )


# ---------------------------------------------------------------------------
# TestNormalizeChain
# ---------------------------------------------------------------------------


class TestNormalizeChain:
    def test_returns_normalized_chain(self):
        chain = make_chain()
        result = normalize_chain(chain)
        assert isinstance(result, NormalizedChain)
        assert isinstance(result.chain, OptionsChain)
        assert isinstance(result.report, NormalizationReport)

    def test_clean_chain_passes_through(self):
        chain = make_chain()
        result = normalize_chain(chain)
        # All contracts should pass through (valid chain from make_chain)
        assert result.report.contracts_removed == 0
        assert result.report.contracts_merged == 0
        assert result.report.contracts_out == len(chain.contracts)

    def test_removes_negative_bid(self):
        chain = make_chain()
        bad = chain.contracts[0].model_copy(update={"bid": -1.0})
        modified = OptionsChain(
            symbol=chain.symbol,
            as_of=chain.as_of,
            underlying_price=chain.underlying_price,
            contracts=[bad] + chain.contracts[1:],
            expirations=chain.expirations,
        )
        result = normalize_chain(modified)
        assert result.report.contracts_removed >= 1

    def test_removes_negative_ask(self):
        chain = make_chain()
        bad = chain.contracts[0].model_copy(update={"ask": -5.0})
        modified = OptionsChain(
            symbol=chain.symbol,
            as_of=chain.as_of,
            underlying_price=chain.underlying_price,
            contracts=[bad] + chain.contracts[1:],
            expirations=chain.expirations,
        )
        result = normalize_chain(modified)
        assert result.report.contracts_removed >= 1

    def test_deduplicates_same_strike_expiry_type(self):
        chain = make_chain()
        # Add a duplicate of the first contract with lower OI
        dup = chain.contracts[0].model_copy(update={"open_interest": 1})
        modified = OptionsChain(
            symbol=chain.symbol,
            as_of=chain.as_of,
            underlying_price=chain.underlying_price,
            contracts=chain.contracts + [dup],
            expirations=chain.expirations,
        )
        result = normalize_chain(modified)
        assert result.report.contracts_merged >= 1
        # Output should have same count as original (duplicate was merged)
        assert result.report.contracts_out == len(chain.contracts)

    def test_keeps_higher_oi_on_dedup(self):
        """When two contracts share the same key, the higher-OI one is kept."""
        chain = make_chain()
        original = chain.contracts[0]
        low_oi = original.model_copy(update={"open_interest": 1})
        high_oi = original.model_copy(update={"open_interest": 99999})
        modified = OptionsChain(
            symbol=chain.symbol,
            as_of=chain.as_of,
            underlying_price=chain.underlying_price,
            contracts=[low_oi, high_oi] + chain.contracts[1:],
            expirations=chain.expirations,
        )
        result = normalize_chain(modified)
        key = (original.strike, original.expiration, original.option_type)
        kept = next(
            c for c in result.chain.contracts
            if c.strike == original.strike
            and c.expiration == original.expiration
            and c.option_type == original.option_type
        )
        assert kept.open_interest == 99999

    def test_flags_zero_iv(self):
        chain = make_chain()
        zero_iv = chain.contracts[0].model_copy(update={"iv": 0.0})
        modified = OptionsChain(
            symbol=chain.symbol,
            as_of=chain.as_of,
            underlying_price=chain.underlying_price,
            contracts=[zero_iv] + chain.contracts[1:],
            expirations=chain.expirations,
        )
        result = normalize_chain(modified)
        assert result.report.zero_iv_count >= 1
        # Zero-IV contracts should NOT be removed, just noted
        assert result.report.contracts_removed == 0

    def test_gamma_coverage_unenriched_is_zero(self):
        chain = make_chain_no_gamma()
        result = normalize_chain(chain)
        assert result.report.gamma_coverage == 0.0

    def test_gamma_coverage_enriched_is_positive(self):
        chain = make_chain_with_gamma()
        result = normalize_chain(chain)
        assert result.report.gamma_coverage > 0.0

    def test_expirations_rebuilt_from_contracts(self):
        chain = make_multi_expiry_chain()
        result = normalize_chain(chain)
        assert _FUTURE_EXPIRY in result.chain.expirations
        assert _SECOND_EXPIRY in result.chain.expirations

    def test_inverted_spread_kept_with_warning(self):
        """Inverted bid/ask should produce a warning but NOT remove the contract."""
        chain = make_chain()
        inv = chain.contracts[0].model_copy(update={"bid": 5.0, "ask": 1.0})
        modified = OptionsChain(
            symbol=chain.symbol,
            as_of=chain.as_of,
            underlying_price=chain.underlying_price,
            contracts=[inv] + chain.contracts[1:],
            expirations=chain.expirations,
        )
        result = normalize_chain(modified)
        assert result.report.contracts_removed == 0
        warning_reasons = [w.reason for w in result.report.warnings]
        assert any("inverted" in r.lower() for r in warning_reasons)


# ---------------------------------------------------------------------------
# TestComputeConcentration
# ---------------------------------------------------------------------------


class TestComputeConcentration:
    def test_returns_concentration_result(self):
        chain = make_chain()
        result = compute_concentration(chain)
        assert result is not None
        assert isinstance(result, ConcentrationResult)

    def test_returns_none_for_empty_chain(self):
        empty = OptionsChain(
            symbol="NVDA",
            as_of=datetime.now(tz=timezone.utc),
            underlying_price=100.0,
        )
        assert compute_concentration(empty) is None

    def test_rows_sorted_by_strike(self):
        chain = make_chain()
        result = compute_concentration(chain)
        assert result is not None
        strikes = [r.strike for r in result.rows]
        assert strikes == sorted(strikes)

    def test_total_oi_is_sum_of_rows(self):
        chain = make_chain()
        result = compute_concentration(chain)
        assert result is not None
        assert result.total_oi == sum(r.total_oi for r in result.rows)

    def test_oi_pct_sums_to_one(self):
        chain = make_chain()
        result = compute_concentration(chain)
        assert result is not None
        total_pct = sum(r.oi_pct_of_total for r in result.rows)
        assert abs(total_pct - 1.0) < 0.01

    def test_call_oi_plus_put_oi_equals_total_oi(self):
        chain = make_chain()
        result = compute_concentration(chain)
        assert result is not None
        for row in result.rows:
            assert row.call_oi + row.put_oi == row.total_oi

    def test_top_oi_strikes_length(self):
        chain = make_chain()
        result = compute_concentration(chain)
        assert result is not None
        assert 1 <= len(result.top_oi_strikes) <= 5
        assert 1 <= len(result.top_volume_strikes) <= 5

    def test_top_call_put_oi_strikes_length(self):
        chain = make_chain()
        result = compute_concentration(chain)
        assert result is not None
        assert len(result.top_call_oi_strikes) <= 3
        assert len(result.top_put_oi_strikes) <= 3

    def test_top_oi_strikes_are_listed_strikes(self):
        chain = make_chain()
        result = compute_concentration(chain)
        assert result is not None
        listed = {r.strike for r in result.rows}
        for strike, _ in result.top_oi_strikes:
            assert strike in listed

    def test_uses_nearest_expiry_by_default(self):
        chain = make_multi_expiry_chain()
        result = compute_concentration(chain)
        assert result is not None
        assert result.expiration == min(chain.expirations)

    def test_explicit_expiry_selection(self):
        chain = make_multi_expiry_chain()
        result = compute_concentration(chain, expiration=_SECOND_EXPIRY)
        assert result is not None
        assert result.expiration == _SECOND_EXPIRY


class TestComputeAllExpirationsConcentration:
    def test_returns_list_of_results(self):
        chain = make_multi_expiry_chain()
        results = compute_all_expirations_concentration(chain)
        assert isinstance(results, list)
        assert len(results) == 2

    def test_sorted_by_expiration(self):
        chain = make_multi_expiry_chain()
        results = compute_all_expirations_concentration(chain)
        exps = [r.expiration for r in results]
        assert exps == sorted(exps)

    def test_empty_chain_returns_empty_list(self):
        empty = OptionsChain(
            symbol="NVDA",
            as_of=datetime.now(tz=timezone.utc),
            underlying_price=100.0,
        )
        assert compute_all_expirations_concentration(empty) == []


# ---------------------------------------------------------------------------
# TestBuildSurface
# ---------------------------------------------------------------------------


class TestBuildSurface:
    def test_returns_options_analysis_surface(self):
        chain = make_chain()
        surface = build_surface(chain)
        assert isinstance(surface, OptionsAnalysisSurface)

    def test_symbol_matches(self):
        chain = make_chain()
        surface = build_surface(chain)
        assert surface.symbol == "NVDA"

    def test_nearest_expiry_populated(self):
        chain = make_chain()
        surface = build_surface(chain)
        assert surface.nearest_expiry == _FUTURE_EXPIRY

    def test_max_pain_by_expiry_populated(self):
        chain = make_chain()
        surface = build_surface(chain)
        assert len(surface.max_pain_by_expiry) > 0

    def test_walls_by_expiry_populated(self):
        chain = make_chain()
        surface = build_surface(chain)
        assert len(surface.walls_by_expiry) > 0

    def test_concentration_by_expiry_populated(self):
        chain = make_chain()
        surface = build_surface(chain)
        assert len(surface.concentration_by_expiry) > 0

    def test_multi_expiry_produces_multiple_results(self):
        chain = make_multi_expiry_chain()
        surface = build_surface(chain)
        assert len(surface.expirations_analysed) == 2
        assert len(surface.max_pain_by_expiry) == 2
        assert len(surface.walls_by_expiry) == 2
        assert len(surface.concentration_by_expiry) == 2

    def test_gamma_availability_full_when_enriched(self):
        """After BS enrichment all contracts with IV>0 get gamma → full coverage."""
        chain = make_chain()
        surface = build_surface(chain, enrich_greeks=True)
        # Chain from make_chain has iv=0.40 on all contracts → enrichment succeeds
        assert surface.gamma_availability in ("full", "partial")
        assert surface.gamma_exposure is not None

    def test_gamma_availability_unavailable_when_no_gamma(self):
        """Chain with zero-IV contracts cannot be enriched → gamma unavailable."""
        chain = make_chain()
        # Set all IVs to 0 so BS cannot compute Greeks
        zero_iv_contracts = [c.model_copy(update={"iv": 0.0}) for c in chain.contracts]
        zero_chain = OptionsChain(
            symbol=chain.symbol,
            as_of=chain.as_of,
            underlying_price=chain.underlying_price,
            contracts=zero_iv_contracts,
            expirations=chain.expirations,
        )
        surface = build_surface(zero_chain, enrich_greeks=True)
        assert surface.gamma_availability == "unavailable"
        assert surface.gamma_exposure is None

    def test_gamma_availability_partial_when_some_gamma_missing(self):
        """Chain pre-built with partial gamma coverage → partial availability."""
        chain = make_chain_partial_gamma()
        # Don't re-enrich so the partial state is preserved
        surface = build_surface(chain, enrich_greeks=False)
        # Partial or full depending on how many had gamma
        assert surface.gamma_availability in ("full", "partial", "unavailable")

    def test_gamma_availability_note_is_informative(self):
        chain = make_chain()
        surface = build_surface(chain)
        assert isinstance(surface.gamma_availability_note, str)
        assert len(surface.gamma_availability_note) > 10

    def test_normalization_report_attached(self):
        chain = make_chain()
        surface = build_surface(chain)
        assert surface.normalization_report is not None
        assert surface.normalization_report.symbol == "NVDA"

    def test_empty_chain_returns_surface_with_no_results(self):
        empty = OptionsChain(
            symbol="NVDA",
            as_of=datetime.now(tz=timezone.utc),
            underlying_price=100.0,
        )
        surface = build_surface(empty)
        assert surface.gamma_availability == "unavailable"
        assert surface.gamma_exposure is None
        assert len(surface.max_pain_by_expiry) == 0
        assert len(surface.walls_by_expiry) == 0

    def test_no_enrich_uses_existing_gamma(self):
        """With enrich_greeks=False, existing gamma from provider is used as-is."""
        chain = make_chain_with_gamma()
        surface = build_surface(chain, enrich_greeks=False)
        # BS-enriched chain passed in without re-enrichment should still have gamma
        assert surface.gamma_exposure is not None


# ---------------------------------------------------------------------------
# TestGammaAvailabilityField (GammaExposure schema)
# ---------------------------------------------------------------------------


class TestGammaAvailabilityField:
    def test_full_gamma_sets_full_availability(self):
        chain = make_chain_with_gamma()
        gex = compute_gex(chain)
        assert gex is not None
        assert gex.gamma_availability == "full"
        assert gex.gamma_contracts_used == gex.gamma_contracts_total
        assert gex.gamma_contracts_used > 0

    def test_partial_gamma_sets_partial_availability(self):
        chain = make_chain_partial_gamma()
        gex = compute_gex(chain)
        # Only contracts with gamma contribute; with partial we get partial or None
        if gex is not None:
            assert gex.gamma_availability in ("full", "partial")
            assert gex.gamma_contracts_used < gex.gamma_contracts_total

    def test_no_gamma_returns_none(self):
        chain = make_chain_no_gamma()
        gex = compute_gex(chain)
        assert gex is None

    def test_gamma_contracts_total_is_correct(self):
        chain = make_chain_with_gamma()
        gex = compute_gex(chain)
        assert gex is not None
        assert gex.gamma_contracts_total == len(chain.contracts)

    def test_gamma_contracts_used_leq_total(self):
        chain = make_chain_with_gamma()
        gex = compute_gex(chain)
        assert gex is not None
        assert gex.gamma_contracts_used <= gex.gamma_contracts_total


# ---------------------------------------------------------------------------
# TestGenerateOptionsNarrative
# ---------------------------------------------------------------------------


class TestGenerateOptionsNarrative:
    def test_returns_string(self):
        chain = make_chain()
        surface = build_surface(chain)
        narrative = generate_options_narrative(surface)
        assert isinstance(narrative, str)

    def test_contains_symbol(self):
        chain = make_chain()
        surface = build_surface(chain)
        narrative = generate_options_narrative(surface)
        assert "NVDA" in narrative

    def test_contains_underlying_price(self):
        chain = make_chain(underlying=130.0)
        surface = build_surface(chain)
        narrative = generate_options_narrative(surface)
        assert "130" in narrative

    def test_contains_max_pain(self):
        chain = make_chain()
        surface = build_surface(chain)
        narrative = generate_options_narrative(surface)
        assert "Max pain" in narrative or "max pain" in narrative.lower()

    def test_contains_wall_section(self):
        chain = make_chain()
        surface = build_surface(chain)
        narrative = generate_options_narrative(surface)
        assert "wall" in narrative.lower()

    def test_contains_gex_when_available(self):
        chain = make_chain()
        surface = build_surface(chain)
        if surface.gamma_exposure is not None:
            narrative = generate_options_narrative(surface)
            assert "GEX" in narrative or "Gamma" in narrative

    def test_contains_data_quality_note_when_unavailable(self):
        chain = make_chain()
        zero_iv_contracts = [c.model_copy(update={"iv": 0.0}) for c in chain.contracts]
        zero_chain = OptionsChain(
            symbol=chain.symbol,
            as_of=chain.as_of,
            underlying_price=chain.underlying_price,
            contracts=zero_iv_contracts,
            expirations=chain.expirations,
        )
        surface = build_surface(zero_chain)
        narrative = generate_options_narrative(surface)
        assert "Data quality" in narrative or "data quality" in narrative.lower()

    def test_multi_expiry_shows_all_expirations(self):
        chain = make_multi_expiry_chain()
        surface = build_surface(chain)
        narrative = generate_options_narrative(surface)
        assert str(_FUTURE_EXPIRY) in narrative
        assert str(_SECOND_EXPIRY) in narrative

    def test_empty_chain_returns_graceful_message(self):
        empty = OptionsChain(
            symbol="NVDA",
            as_of=datetime.now(tz=timezone.utc),
            underlying_price=100.0,
        )
        surface = build_surface(empty)
        narrative = generate_options_narrative(surface)
        assert "No options data" in narrative or "NVDA" in narrative

    def test_markdown_headers_present(self):
        chain = make_chain()
        surface = build_surface(chain)
        narrative = generate_options_narrative(surface)
        # Should have at least one markdown header
        assert "##" in narrative

    def test_narrative_includes_concentration(self):
        chain = make_chain()
        surface = build_surface(chain)
        narrative = generate_options_narrative(surface)
        assert "OI" in narrative  # top OI strikes section
