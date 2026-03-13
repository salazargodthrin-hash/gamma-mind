"""Options chain normalizer.

Cleans and validates a raw OptionsChain across all expirations:
  - Validates bid/ask ordering and price sanity
  - De-duplicates contracts with the same (strike, expiration, type)
  - Flags contracts with zero IV (kept but noted)
  - Reports gamma coverage across the chain
  - Returns a cleaned OptionsChain and a NormalizationReport
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional

from nvda_agent.schemas import OptionContract, OptionType, OptionsChain

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output dataclasses
# ---------------------------------------------------------------------------


@dataclass
class NormalizationWarning:
    """Single issue found during chain normalization."""

    contract_key: str  # "{type}_{strike}_{expiry}"
    reason: str


@dataclass
class NormalizationReport:
    """Summary of cleaning steps applied to the raw chain."""

    symbol: str
    as_of: datetime

    contracts_in: int           # before cleaning
    contracts_out: int          # after cleaning
    contracts_removed: int      # contracts dropped (invalid bid/ask)
    contracts_merged: int       # duplicate rows merged

    zero_iv_count: int          # contracts with iv == 0.0 (kept but noted)
    gamma_coverage: float       # fraction of out-contracts with gamma != None

    # Per-expiry counts
    expirations_found: list[date] = field(default_factory=list)
    contracts_per_expiry: dict[str, int] = field(default_factory=dict)  # str(date) → count

    warnings: list[NormalizationWarning] = field(default_factory=list)


@dataclass
class NormalizedChain:
    """Cleaned chain together with its normalization report."""

    chain: OptionsChain
    report: NormalizationReport


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def normalize_chain(chain: OptionsChain) -> NormalizedChain:
    """Normalize and validate an OptionsChain.

    Steps applied (in order):
    1. Validate bid <= ask and both >= 0; drop contracts that fail.
    2. De-duplicate (strike, expiration, option_type) triples — keep the
       contract with the highest open_interest (most current data).
    3. Rebuild the OptionsChain with cleaned contracts.
    4. Compute normalization statistics.

    Args:
        chain: Raw OptionsChain from any provider.

    Returns:
        NormalizedChain with a cleaned OptionsChain and a NormalizationReport.
    """
    warnings: list[NormalizationWarning] = []
    contracts_removed = 0

    # --- Step 1: Validate price sanity ---
    valid: list[OptionContract] = []
    for c in chain.contracts:
        key = f"{c.option_type.value}_{c.strike}_{c.expiration}"
        if c.bid < 0:
            warnings.append(NormalizationWarning(key, f"negative bid={c.bid:.4f}; contract dropped"))
            contracts_removed += 1
            continue
        if c.ask < 0:
            warnings.append(NormalizationWarning(key, f"negative ask={c.ask:.4f}; contract dropped"))
            contracts_removed += 1
            continue
        if c.bid > c.ask and c.ask > 0:
            # Log the inversion but keep the contract — providers sometimes return
            # stale quotes where bid momentarily exceeds ask.
            warnings.append(NormalizationWarning(key, f"bid={c.bid:.4f} > ask={c.ask:.4f} (inverted spread; kept)"))
        valid.append(c)

    # --- Step 2: De-duplicate ---
    # Key: (strike, expiration, option_type); value: best contract seen so far
    dedup: dict[tuple[float, date, OptionType], OptionContract] = {}
    contracts_merged = 0

    for c in valid:
        key_tuple = (c.strike, c.expiration, c.option_type)
        existing = dedup.get(key_tuple)
        if existing is None:
            dedup[key_tuple] = c
        else:
            contracts_merged += 1
            key_str = f"{c.option_type.value}_{c.strike}_{c.expiration}"
            # Keep whichever has higher OI (more complete data)
            if (c.open_interest or 0) > (existing.open_interest or 0):
                dedup[key_tuple] = c
                warnings.append(
                    NormalizationWarning(
                        key_str,
                        f"duplicate merged; kept OI={c.open_interest} over OI={existing.open_interest}",
                    )
                )
            else:
                warnings.append(
                    NormalizationWarning(
                        key_str,
                        f"duplicate dropped; kept OI={existing.open_interest} over OI={c.open_interest}",
                    )
                )

    cleaned = list(dedup.values())

    # --- Step 3: Collect stats ---
    zero_iv_count = sum(1 for c in cleaned if c.iv == 0.0)
    for c in cleaned:
        if c.iv == 0.0:
            key_str = f"{c.option_type.value}_{c.strike}_{c.expiration}"
            warnings.append(
                NormalizationWarning(key_str, "iv=0.0 (Greeks cannot be enriched from this contract)")
            )

    gamma_count = sum(1 for c in cleaned if c.gamma is not None)
    gamma_coverage = gamma_count / len(cleaned) if cleaned else 0.0

    # Per-expiry summary
    expiry_counts: dict[date, int] = {}
    for c in cleaned:
        expiry_counts[c.expiration] = expiry_counts.get(c.expiration, 0) + 1

    # Re-derive the expirations list from cleaned contracts
    expirations = sorted(expiry_counts.keys())

    # --- Step 4: Build cleaned OptionsChain ---
    cleaned_chain = OptionsChain(
        symbol=chain.symbol,
        as_of=chain.as_of,
        underlying_price=chain.underlying_price,
        contracts=cleaned,
        expirations=expirations,
    )

    report = NormalizationReport(
        symbol=chain.symbol,
        as_of=chain.as_of,
        contracts_in=len(chain.contracts),
        contracts_out=len(cleaned),
        contracts_removed=contracts_removed,
        contracts_merged=contracts_merged,
        zero_iv_count=zero_iv_count,
        gamma_coverage=round(gamma_coverage, 4),
        expirations_found=expirations,
        contracts_per_expiry={str(k): v for k, v in expiry_counts.items()},
        warnings=warnings,
    )

    logger.info(
        "normalize_chain [%s]: %d→%d contracts (%d removed, %d merged, %.0f%% gamma coverage)",
        chain.symbol,
        report.contracts_in,
        report.contracts_out,
        report.contracts_removed,
        report.contracts_merged,
        report.gamma_coverage * 100,
    )

    return NormalizedChain(chain=cleaned_chain, report=report)
