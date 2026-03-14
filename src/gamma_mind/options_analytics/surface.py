"""Unified options analysis surface.

build_surface() is the single entry point for the full options analytics
pipeline.  It:
  1. Normalizes the raw chain (validate, deduplicate).
  2. Optionally enriches Greeks via Black-Scholes.
  3. Runs per-expiration analytics: max pain, walls, concentration.
  4. Computes dealer gamma exposure (GEX) across all expirations.
  5. Returns an OptionsAnalysisSurface aggregating all results.

Gamma availability is explicitly flagged so downstream consumers know
whether GEX numbers are reliable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime

from typing import Optional

from gamma_mind.schemas import GammaExposure, MaxPainResult, OptionsChain

from .chain_normalizer import NormalizationReport, NormalizedChain, normalize_chain
from .concentration import ConcentrationResult, compute_all_expirations_concentration
from .gamma_exposure import compute_gex
from .greeks import enrich_chain
from .max_pain import compute_max_pain
from .walls import WallsResult, compute_walls

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------


@dataclass
class OptionsAnalysisSurface:
    """Complete options analytics output for one chain snapshot.

    All per-expiration dicts use ``str(date)`` as keys (e.g. "2025-01-17")
    so they serialize cleanly to JSON / Markdown without needing a custom
    date serializer.
    """

    as_of: datetime
    symbol: str
    underlying_price: float
    nearest_expiry: Optional[date]

    # Per-expiry results (keyed by ISO date string)
    max_pain_by_expiry: dict[str, MaxPainResult] = field(default_factory=dict)
    walls_by_expiry: dict[str, WallsResult] = field(default_factory=dict)
    concentration_by_expiry: dict[str, ConcentrationResult] = field(default_factory=dict)

    # Aggregate GEX (across all expirations)
    gamma_exposure: Optional[GammaExposure] = None

    # Gamma availability description
    # "full"        – every contract had gamma data
    # "partial"     – only some contracts had gamma; GEX based on subset
    # "unavailable" – no gamma data; GEX is None
    gamma_availability: str = "unavailable"
    gamma_availability_note: str = ""

    # Normalization summary
    normalization_report: Optional[NormalizationReport] = None

    # Expirations that were analysed (sorted, nearest first)
    expirations_analysed: list[date] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_surface(
    chain: OptionsChain,
    risk_free_rate: float = 0.05,
    enrich_greeks: bool = True,
) -> OptionsAnalysisSurface:
    """Run the full options analytics pipeline and return a unified surface.

    Args:
        chain:           Raw options chain from any provider.
        risk_free_rate:  Annualised risk-free rate (default 5%).
        enrich_greeks:   If True, run Black-Scholes enrichment to fill in
                         delta/gamma/theta/vega when IV > 0.  Set False only
                         if the provider already supplies all Greeks.

    Returns:
        OptionsAnalysisSurface with all per-expiry and aggregate analytics.
    """
    # 1. Normalize chain
    normalized: NormalizedChain = normalize_chain(chain)
    clean = normalized.chain
    report = normalized.report

    if not clean.contracts:
        logger.warning("build_surface [%s]: no contracts after normalization", chain.symbol)
        return OptionsAnalysisSurface(
            as_of=chain.as_of,
            symbol=chain.symbol,
            underlying_price=chain.underlying_price,
            nearest_expiry=None,
            gamma_availability="unavailable",
            gamma_availability_note="No contracts after normalization.",
            normalization_report=report,
        )

    # 2. Enrich Greeks (Black-Scholes)
    if enrich_greeks:
        enriched = enrich_chain(clean, risk_free_rate=risk_free_rate)
    else:
        enriched = clean

    # 3. Per-expiry analytics
    max_pain_by_expiry: dict[str, MaxPainResult] = {}
    walls_by_expiry: dict[str, WallsResult] = {}

    expirations = sorted(enriched.expirations)
    for exp in expirations:
        exp_key = str(exp)

        mp = compute_max_pain(enriched, expiration=exp)
        if mp is not None:
            max_pain_by_expiry[exp_key] = mp

        walls = compute_walls(enriched, expiration=exp)
        if walls is not None:
            walls_by_expiry[exp_key] = walls

    concentration_by_expiry: dict[str, ConcentrationResult] = {}
    for conc in compute_all_expirations_concentration(enriched):
        concentration_by_expiry[str(conc.expiration)] = conc

    # 4. Aggregate GEX across all expirations
    gex = compute_gex(enriched)  # None when no gamma data available

    # Determine availability note
    if gex is None:
        gamma_availability = "unavailable"
        gamma_availability_note = (
            "Gamma data is not available on any contract in this chain. "
            "GEX cannot be computed.  Enrich the chain with BS Greeks by "
            "calling enrich_chain() with IV-populated contracts, or use a "
            "provider that includes gamma data directly (for example Polygon)."
        )
    else:
        gamma_availability = gex.gamma_availability
        used = gex.gamma_contracts_used
        total = gex.gamma_contracts_total
        if gamma_availability == "full":
            gamma_availability_note = (
                f"GEX computed from all {used} contracts. Data quality: high."
            )
        else:
            gamma_availability_note = (
                f"GEX computed from {used}/{total} contracts that had gamma data. "
                "Contracts without IV (or with IV=0) could not be enriched by "
                "Black-Scholes.  GEX values may understate true dealer exposure."
            )

    logger.info(
        "build_surface [%s]: %d expirations, GEX=%s, availability=%s",
        chain.symbol,
        len(expirations),
        f"{gex.net_gex:.1f}M" if gex else "N/A",
        gamma_availability,
    )

    return OptionsAnalysisSurface(
        as_of=enriched.as_of,
        symbol=enriched.symbol,
        underlying_price=enriched.underlying_price,
        nearest_expiry=enriched.nearest_expiration(),
        max_pain_by_expiry=max_pain_by_expiry,
        walls_by_expiry=walls_by_expiry,
        concentration_by_expiry=concentration_by_expiry,
        gamma_exposure=gex,
        gamma_availability=gamma_availability,
        gamma_availability_note=gamma_availability_note,
        normalization_report=report,
        expirations_analysed=expirations,
    )
