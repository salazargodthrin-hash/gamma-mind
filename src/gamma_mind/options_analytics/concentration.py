"""Strike concentration analysis.

Produces a per-strike, per-expiration breakdown of open interest and volume,
analogous to a heatmap in a trading terminal.  The top OI and volume strikes
are identified for both calls and puts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

from gamma_mind.schemas import OptionsChain

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output dataclasses
# ---------------------------------------------------------------------------


@dataclass
class StrikeConcentrationRow:
    """OI and volume data for a single strike across calls and puts."""

    strike: float
    call_oi: int = 0
    put_oi: int = 0
    total_oi: int = 0
    call_volume: int = 0
    put_volume: int = 0
    total_volume: int = 0
    oi_pct_of_total: float = 0.0      # share of this strike's OI in the expiry
    volume_pct_of_total: float = 0.0  # share of this strike's volume in the expiry


@dataclass
class ConcentrationResult:
    """Strike concentration heatmap for a single expiration."""

    expiration: date
    underlying_price: float

    rows: list[StrikeConcentrationRow] = field(default_factory=list)  # sorted by strike

    # Top-5 strikes by total OI (strike, total_oi)
    top_oi_strikes: list[tuple[float, int]] = field(default_factory=list)
    # Top-5 strikes by total volume (strike, total_volume)
    top_volume_strikes: list[tuple[float, int]] = field(default_factory=list)

    # Top-3 call and put OI strikes (for wall context)
    top_call_oi_strikes: list[tuple[float, int]] = field(default_factory=list)
    top_put_oi_strikes: list[tuple[float, int]] = field(default_factory=list)

    total_oi: int = 0
    total_volume: int = 0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_concentration(
    chain: OptionsChain,
    expiration: Optional[date] = None,
) -> Optional[ConcentrationResult]:
    """Compute strike concentration for a single expiration.

    Args:
        chain:       Options chain (raw or enriched).
        expiration:  Target expiration; defaults to nearest expiry.

    Returns:
        ConcentrationResult, or None if no contracts match.
    """
    exp = expiration or chain.nearest_expiration()
    if exp is None:
        return None

    contracts = [c for c in chain.contracts if c.expiration == exp]
    if not contracts:
        return None

    # Accumulate per-strike
    strike_data: dict[float, StrikeConcentrationRow] = {}
    for c in contracts:
        if c.strike not in strike_data:
            strike_data[c.strike] = StrikeConcentrationRow(strike=c.strike)
        row = strike_data[c.strike]
        oi = c.open_interest or 0
        vol = c.volume or 0
        if c.is_call:
            row.call_oi += oi
            row.call_volume += vol
        else:
            row.put_oi += oi
            row.put_volume += vol
        row.total_oi += oi
        row.total_volume += vol

    rows = sorted(strike_data.values(), key=lambda r: r.strike)

    total_oi = sum(r.total_oi for r in rows)
    total_volume = sum(r.total_volume for r in rows)

    # Compute percentage shares
    for row in rows:
        row.oi_pct_of_total = round(row.total_oi / total_oi, 4) if total_oi > 0 else 0.0
        row.volume_pct_of_total = round(row.total_volume / total_volume, 4) if total_volume > 0 else 0.0

    # Top-5 lists
    top_oi = sorted(rows, key=lambda r: r.total_oi, reverse=True)[:5]
    top_vol = sorted(rows, key=lambda r: r.total_volume, reverse=True)[:5]
    top_call_oi = sorted(rows, key=lambda r: r.call_oi, reverse=True)[:3]
    top_put_oi = sorted(rows, key=lambda r: r.put_oi, reverse=True)[:3]

    logger.info(
        "Concentration [%s]: %d strikes, total_oi=%d, top_oi_strike=%.0f",
        exp,
        len(rows),
        total_oi,
        top_oi[0].strike if top_oi else 0,
    )

    return ConcentrationResult(
        expiration=exp,
        underlying_price=chain.underlying_price,
        rows=rows,
        top_oi_strikes=[(r.strike, r.total_oi) for r in top_oi],
        top_volume_strikes=[(r.strike, r.total_volume) for r in top_vol],
        top_call_oi_strikes=[(r.strike, r.call_oi) for r in top_call_oi],
        top_put_oi_strikes=[(r.strike, r.put_oi) for r in top_put_oi],
        total_oi=total_oi,
        total_volume=total_volume,
    )


def compute_all_expirations_concentration(
    chain: OptionsChain,
) -> list[ConcentrationResult]:
    """Compute strike concentration for every expiration in the chain.

    Returns:
        List of ConcentrationResult, sorted by expiration (nearest first).
        Empty list if the chain has no contracts.
    """
    results: list[ConcentrationResult] = []
    for exp in sorted(chain.expirations):
        result = compute_concentration(chain, expiration=exp)
        if result is not None:
            results.append(result)
    return results
