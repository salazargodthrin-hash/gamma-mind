"""Black-Scholes Greeks computation.

All Greeks are computed analytically from the implied volatility (IV) that
is already present on each OptionContract (supplied by the data source).

References:
    Hull, J.C. – Options, Futures and Other Derivatives, 11th ed.
    https://en.wikipedia.org/wiki/Black%E2%80%93Scholes_model
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Optional

import numpy as np
from scipy.stats import norm

from gamma_mind.schemas import OptionContract, OptionType, OptionsChain

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core Black-Scholes implementation
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class BSResult:
    """Black-Scholes price and Greeks for one contract."""

    price: float
    delta: float
    gamma: float
    theta: float   # $ per calendar day
    vega: float    # $ per +1% absolute IV change
    rho: float     # $ per +1% absolute rate change


def black_scholes(
    S: float,            # underlying spot price
    K: float,            # strike
    T: float,            # time to expiry in years (> 0)
    r: float,            # risk-free rate (annualised, e.g. 0.05)
    sigma: float,        # implied volatility (annualised, e.g. 0.45)
    option_type: OptionType,
) -> Optional[BSResult]:
    """Compute Black-Scholes price and Greeks.

    Returns None if inputs are degenerate (T≤0 or sigma≤0).

    Convention:
        theta  = value change per calendar day (negative for long options).
        vega   = value change per 1 percentage-point rise in IV.
        rho    = value change per 1 percentage-point rise in the risk-free rate.
    """
    if T <= 1e-10 or sigma <= 1e-10 or S <= 0 or K <= 0:
        return None

    sqrt_T = math.sqrt(T)
    log_SK = math.log(S / K)
    d1 = (log_SK + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    nd1_pdf = norm.pdf(d1)   # φ(d1)
    exp_rT = math.exp(-r * T)

    # gamma and vega are identical for calls and puts
    gamma = nd1_pdf / (S * sigma * sqrt_T)
    vega = S * nd1_pdf * sqrt_T / 100.0  # per 1% IV

    if option_type == OptionType.CALL:
        Nd1 = norm.cdf(d1)
        Nd2 = norm.cdf(d2)
        price = S * Nd1 - K * exp_rT * Nd2
        delta = Nd1
        theta = (
            -S * nd1_pdf * sigma / (2.0 * sqrt_T)
            - r * K * exp_rT * Nd2
        ) / 365.0
        rho = K * T * exp_rT * Nd2 / 100.0
    else:  # PUT
        Nnd1 = norm.cdf(-d1)
        Nnd2 = norm.cdf(-d2)
        price = K * exp_rT * Nnd2 - S * Nnd1
        delta = -Nnd1  # = N(d1) - 1  (negative for puts)
        theta = (
            -S * nd1_pdf * sigma / (2.0 * sqrt_T)
            + r * K * exp_rT * Nnd2
        ) / 365.0
        rho = -K * T * exp_rT * Nnd2 / 100.0

    return BSResult(
        price=price,
        delta=delta,
        gamma=gamma,
        theta=theta,
        vega=vega,
        rho=rho,
    )


def _years_to_expiry(expiration: date, as_of: Optional[datetime] = None) -> float:
    """Calendar days from *as_of* to *expiration*, expressed in years (ACT/365)."""
    ref = (as_of or datetime.now(tz=timezone.utc)).date()
    days = (expiration - ref).days
    return max(days, 0) / 365.0


# ---------------------------------------------------------------------------
# Chain enrichment
# ---------------------------------------------------------------------------


def enrich_chain(
    chain: OptionsChain,
    risk_free_rate: float = 0.05,
) -> OptionsChain:
    """Return a *new* OptionsChain where every contract has Greeks filled in.

    Contracts that already have delta != None are left unchanged (e.g. if a
    premium data source provided them).  Contracts with IV == 0 get skipped.

    Args:
        chain:           Raw chain from market_data.OptionsChainFetcher.
        risk_free_rate:  Annualised risk-free rate; use market_data.get_risk_free_rate().
    """
    S = chain.underlying_price
    as_of = chain.as_of
    enriched: list[OptionContract] = []
    skipped = 0

    for c in chain.contracts:
        if c.delta is not None:
            # Already has Greeks (from a premium source) – keep as-is
            enriched.append(c)
            continue

        if c.iv <= 0 or S <= 0:
            skipped += 1
            enriched.append(c)
            continue

        T = _years_to_expiry(c.expiration, as_of)
        if T <= 0:
            skipped += 1
            enriched.append(c)
            continue

        result = black_scholes(S, c.strike, T, risk_free_rate, c.iv, c.option_type)
        if result is None:
            skipped += 1
            enriched.append(c)
            continue

        enriched.append(
            c.model_copy(
                update=dict(
                    delta=result.delta,
                    gamma=result.gamma,
                    theta=result.theta,
                    vega=result.vega,
                    rho=result.rho,
                )
            )
        )

    if skipped:
        logger.debug("Skipped Greeks for %d contracts (IV=0 or T=0)", skipped)

    return chain.model_copy(update={"contracts": enriched})


# ---------------------------------------------------------------------------
# ATM IV surface helpers
# ---------------------------------------------------------------------------


def atm_iv(chain: OptionsChain, expiration: Optional[date] = None) -> Optional[float]:
    """Return the average IV of the two options (call + put) nearest to ATM.

    Args:
        chain:       Options chain (should be enriched or have raw IV).
        expiration:  Filter to this expiration.  Defaults to nearest expiry.
    """
    exp = expiration or chain.nearest_expiration()
    if exp is None:
        return None

    S = chain.underlying_price
    candidates = [c for c in chain.contracts if c.expiration == exp and c.iv > 0]
    if not candidates:
        return None

    # Find nearest strike for calls and puts separately
    calls = sorted(
        [c for c in candidates if c.is_call],
        key=lambda c: abs(c.strike - S),
    )
    puts = sorted(
        [c for c in candidates if c.is_put],
        key=lambda c: abs(c.strike - S),
    )

    ivs = []
    if calls:
        ivs.append(calls[0].iv)
    if puts:
        ivs.append(puts[0].iv)

    return float(np.mean(ivs)) if ivs else None
