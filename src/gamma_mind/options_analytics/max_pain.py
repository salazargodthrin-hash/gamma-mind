"""Max-pain analysis.

Max pain = the strike price at which the total dollar value of all expiring
options (calls + puts) held by option buyers is minimised, i.e. where the
market maker / writer side experiences maximum profit.

Theory reference:
    Pinning at expiration is observed empirically; academic support is mixed.
    Use as one input signal, not as a sole price-target mechanism.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from typing import Optional

from gamma_mind.schemas import MaxPainResult, OptionsChain

logger = logging.getLogger(__name__)


def compute_max_pain(
    chain: OptionsChain,
    expiration: Optional[date] = None,
) -> Optional[MaxPainResult]:
    """Compute the max-pain strike for one expiration.

    For each candidate settlement price (every listed strike), total ITM
    option-holder value is:
        ΣCall-holders:  max(settlement - strike, 0) × OI × 100
        ΣPut-holders:   max(strike - settlement, 0) × OI × 100

    Max pain = the settlement price that minimises this total.

    Args:
        chain:       Enriched (or raw) options chain.
        expiration:  Expiration to analyse.  Defaults to nearest expiry.

    Returns:
        MaxPainResult, or None if there is insufficient data.
    """
    exp = expiration or chain.nearest_expiration()
    if exp is None:
        logger.warning("No expiration available for max-pain analysis")
        return None

    contracts = [c for c in chain.contracts if c.expiration == exp]
    if len(contracts) < 4:
        logger.warning(
            "Too few contracts (%d) for max-pain analysis at %s", len(contracts), exp
        )
        return None

    strikes = sorted({c.strike for c in contracts})

    pain_by_strike: dict[float, float] = {}
    for settlement in strikes:
        total: float = 0.0
        for c in contracts:
            oi = c.open_interest or 0
            if c.is_call and settlement > c.strike:
                total += (settlement - c.strike) * oi * 100
            elif c.is_put and settlement < c.strike:
                total += (c.strike - settlement) * oi * 100
        pain_by_strike[settlement] = total

    max_pain_strike = min(pain_by_strike, key=lambda s: pain_by_strike[s])

    logger.info(
        "Max pain for %s expiry %s: $%.2f  (analysed %d strikes)",
        chain.symbol,
        exp,
        max_pain_strike,
        len(strikes),
    )

    return MaxPainResult(
        as_of=chain.as_of,
        expiration=exp,
        max_pain_strike=max_pain_strike,
        pain_by_strike=pain_by_strike,
    )
