"""Dealer Gamma Exposure (GEX) analysis.

Convention (SpotGamma / Nomura style):
    Dealers are assumed to be net SHORT calls (sold to retail/funds who buy
    calls for upside exposure) and net SHORT puts (sold to funds who buy puts
    for downside protection).

    Call GEX per strike  = +gamma × call_OI × 100 × S²× 0.01
    Put  GEX per strike  = -gamma × put_OI  × 100 × S²× 0.01

    Net GEX > 0  →  dealers are net long gamma  → mean-reversion / pinning.
    Net GEX < 0  →  dealers are net short gamma → trend amplification.

    The "gamma flip" level is where cumulative GEX changes sign as spot
    moves away from current price.

References:
    Bouchaud, Bonart, Donier, Gould – Trades, Quotes and Prices (2018)
    SpotGamma GEX methodology notes
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import numpy as np

from gamma_mind.schemas import GammaExposure, OptionType, OptionsChain

logger = logging.getLogger(__name__)

# Scale factor: converts per-contract gamma → $ per 1% spot move per contract lot
_SCALE = 100  # one lot = 100 shares


def compute_gex(
    chain: OptionsChain,
    expiration: Optional[date] = None,
) -> Optional[GammaExposure]:
    """Compute dealer Gamma Exposure across strikes.

    The chain must have been enriched by options_analytics.greeks.enrich_chain()
    so that gamma values are populated.

    Args:
        chain:       Enriched options chain.
        expiration:  If supplied, restrict GEX to this single expiration.
                     If None, aggregate across all expirations in the chain.

    Returns:
        GammaExposure, or None if fewer than 3 valid contracts with gamma.
    """
    S = chain.underlying_price
    if S <= 0:
        logger.warning("Invalid underlying price %.2f – cannot compute GEX", S)
        return None

    contracts = chain.contracts
    if expiration is not None:
        contracts = [c for c in contracts if c.expiration == expiration]

    total_contracts = len(contracts)
    valid = [c for c in contracts if c.gamma is not None]
    n_valid = len(valid)

    if n_valid == 0:
        logger.warning(
            "No contracts with gamma values – GEX cannot be computed. "
            "Enrich the chain with greeks.enrich_chain() before calling compute_gex()."
        )
        return None

    if n_valid < total_contracts:
        logger.warning(
            "%d/%d contracts have gamma – GEX computed on partial data",
            n_valid, total_contracts,
        )

    # Determine availability label
    if n_valid == total_contracts:
        availability = "full"
    elif n_valid >= 3:
        availability = "partial"
    else:
        logger.warning(
            "Only %d contracts with gamma values – GEX may be unreliable", n_valid
        )
        availability = "partial"

    by_strike: dict[float, float] = {}
    total_call_gex = 0.0
    total_put_gex = 0.0

    for c in valid:
        g = c.gamma or 0.0
        oi = c.open_interest or 0
        # Dollar GEX: gamma × OI × lot_size × S² × 0.01
        # (≈ $ of delta change per 1% spot move)
        dollar_gex = g * oi * _SCALE * (S**2) * 0.01

        if c.is_call:
            gex_contribution = +dollar_gex
            total_call_gex += gex_contribution
        else:
            gex_contribution = -dollar_gex
            total_put_gex += gex_contribution

        by_strike[c.strike] = by_strike.get(c.strike, 0.0) + gex_contribution

    net_gex = total_call_gex + total_put_gex

    # Gamma flip: walk strikes from current price outward and find sign change
    sorted_strikes = sorted(by_strike.keys())
    gamma_flip = _find_gamma_flip(by_strike, sorted_strikes, S)

    # Largest concentrations
    if by_strike:
        pos_strikes = {k: v for k, v in by_strike.items() if v > 0}
        neg_strikes = {k: v for k, v in by_strike.items() if v < 0}
        largest_pos = max(pos_strikes, key=pos_strikes.get) if pos_strikes else None  # type: ignore[arg-type]
        largest_neg = min(neg_strikes, key=neg_strikes.get) if neg_strikes else None  # type: ignore[arg-type]
    else:
        largest_pos = largest_neg = None

    # Gamma squeeze risk: high when net_gex is very negative relative to call GEX
    squeeze_risk = _gamma_squeeze_risk(total_call_gex, total_put_gex, net_gex)

    # Express by_strike in $M for readability in the report
    by_strike_mm = {k: v / 1_000_000 for k, v in by_strike.items()}

    logger.info(
        "GEX: net=%.1fM  calls=%.1fM  puts=%.1fM  flip=%.2f  squeeze_risk=%.2f",
        net_gex / 1_000_000,
        total_call_gex / 1_000_000,
        total_put_gex / 1_000_000,
        gamma_flip or 0,
        squeeze_risk,
    )

    return GammaExposure(
        as_of=chain.as_of,
        underlying_price=S,
        by_strike=by_strike_mm,
        total_call_gex=total_call_gex / 1_000_000,
        total_put_gex=total_put_gex / 1_000_000,
        net_gex=net_gex / 1_000_000,
        gamma_flip_level=gamma_flip,
        largest_positive_gamma_strike=largest_pos,
        largest_negative_gamma_strike=largest_neg,
        is_positive_gamma=net_gex >= 0,
        gamma_squeeze_risk=squeeze_risk,
        gamma_availability=availability,
        gamma_contracts_used=n_valid,
        gamma_contracts_total=total_contracts,
    )


def _find_gamma_flip(
    by_strike: dict[float, float],
    sorted_strikes: list[float],
    spot: float,
) -> Optional[float]:
    """Find the closest strike above and below spot where cumulative GEX flips sign."""
    if not sorted_strikes:
        return None

    # Cumulative GEX walking upward from spot
    cumulative = 0.0
    prev_sign: Optional[int] = None
    for strike in sorted_strikes:
        cumulative += by_strike.get(strike, 0.0)
        sign = int(np.sign(cumulative))
        if prev_sign is not None and sign != prev_sign and sign != 0:
            return strike
        if sign != 0:
            prev_sign = sign

    return None


def _gamma_squeeze_risk(
    call_gex: float, put_gex: float, net_gex: float
) -> float:
    """Heuristic squeeze-risk score in [0, 1].

    High risk when:
    - Net GEX is deeply negative (dealers short gamma → forced to chase)
    - Call GEX heavily outweighs put GEX (large call OI ready to accelerate)
    """
    if call_gex == 0 and put_gex == 0:
        return 0.0

    total_abs = abs(call_gex) + abs(put_gex)
    # Normalised net GEX: -1 means entirely negative, +1 means entirely positive
    norm_net = net_gex / total_abs if total_abs > 0 else 0.0

    # Call skew: how much of GEX is on the call side
    call_share = abs(call_gex) / total_abs if total_abs > 0 else 0.5

    # Squeeze risk is higher when net_gex is negative AND calls dominate
    risk = ((-norm_net + 1) / 2) * call_share
    return float(np.clip(risk, 0.0, 1.0))
