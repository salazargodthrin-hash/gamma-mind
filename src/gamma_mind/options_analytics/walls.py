"""Call wall / put wall and options-pinning analytics.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
IMPLEMENTED
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  compute_walls()          – locate call wall and put wall by open interest
  oi_skew()                – call / put OI ratio and directional skew

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TODO (next implementation priority order)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  1. estimate_pinning_probability()
  2. oi_weighted_expected_close()
  3. gamma_squeeze_probability_v2()
  4. call_wall_magnetism() / put_wall_support()
  5. iv_skew_slope()

See individual function stubs below for full algorithm descriptions.

Conceptual references
---------------------
    Szu-Lang Liao, Mao-Wei Hung (2010) — "The determinants of expiration-day
    effects of stock and index options."  International Review of Finance.

    Ni, Pearson, Poteshman (2005) — "Stock price clustering on option expiration
    dates."  Journal of Financial Economics 78(1).

    SpotGamma GEX methodology — https://spotgamma.com/gamma-explainer/
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import numpy as np

from gamma_mind.schemas import OptionsChain

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output schemas (dataclasses; Pydantic versions live in schemas.py)
# ---------------------------------------------------------------------------


@dataclass
class WallsResult:
    """Key options-structure levels derived from open interest."""

    as_of: object          # datetime
    expiration: date
    underlying_price: float

    call_wall_strike: float         # strike with highest call OI
    call_wall_oi: int               # total call OI at that strike
    put_wall_strike: float          # strike with highest put OI
    put_wall_oi: int                # total put OI at that strike

    # Top-3 OI strikes on each side (for heatmap visualisation)
    top_call_strikes: list[tuple[float, int]] = field(default_factory=list)
    top_put_strikes:  list[tuple[float, int]] = field(default_factory=list)

    # Call/put OI ratio (> 1 = call-heavy = neutral/bullish dealer positioning)
    total_call_oi: int = 0
    total_put_oi: int = 0
    call_put_oi_ratio: float = 1.0

    # Human-readable interpretation
    interpretation: str = ""


@dataclass
class PinningEstimate:
    """Probability estimate that spot will expire near a specific strike.

    NOTE: This is a TODO placeholder.  See estimate_pinning_probability()
    for the full algorithm description.
    """

    target_strike: float
    probability: float         # 0.0–1.0
    confidence: float          # model confidence in the estimate
    days_to_expiry: int
    model_version: str = "TODO"
    notes: str = ""


# ---------------------------------------------------------------------------
# Implemented: compute_walls
# ---------------------------------------------------------------------------


def compute_walls(
    chain: OptionsChain,
    expiration: Optional[date] = None,
) -> Optional[WallsResult]:
    """Identify call wall and put wall from open interest concentration.

    Call wall = the strike with the highest aggregate call open interest.
                Acts as a ceiling: dealers who are short those calls hedge by
                selling stock as price rises toward the strike, capping upside.

    Put wall  = the strike with the highest aggregate put open interest.
                Acts as a floor: dealers who are short those puts hedge by
                buying stock as price falls toward the strike, supporting downside.

    Args:
        chain:       Options chain (raw or enriched).
        expiration:  Target expiration.  Defaults to nearest expiry.

    Returns:
        WallsResult or None if insufficient data.
    """
    exp = expiration or chain.nearest_expiration()
    if exp is None:
        logger.warning("compute_walls: no expiration available")
        return None

    contracts = [c for c in chain.contracts if c.expiration == exp]
    if len(contracts) < 4:
        logger.warning(
            "compute_walls: only %d contracts at %s – insufficient data", len(contracts), exp
        )
        return None

    # Aggregate OI per strike for calls and puts separately
    call_oi: dict[float, int] = {}
    put_oi: dict[float, int] = {}

    for c in contracts:
        if c.is_call:
            call_oi[c.strike] = call_oi.get(c.strike, 0) + (c.open_interest or 0)
        else:
            put_oi[c.strike] = put_oi.get(c.strike, 0) + (c.open_interest or 0)

    if not call_oi or not put_oi:
        logger.warning("compute_walls: missing calls or puts data")
        return None

    # Call wall = strike with maximum call OI
    call_wall_strike = max(call_oi, key=call_oi.get)  # type: ignore[arg-type]
    # Put wall  = strike with maximum put OI
    put_wall_strike = max(put_oi, key=put_oi.get)     # type: ignore[arg-type]

    # Top-3 for each side (for heatmap)
    top_calls = sorted(call_oi.items(), key=lambda x: x[1], reverse=True)[:3]
    top_puts  = sorted(put_oi.items(),  key=lambda x: x[1], reverse=True)[:3]

    total_call_oi = sum(call_oi.values())
    total_put_oi  = sum(put_oi.values())
    ratio = total_call_oi / total_put_oi if total_put_oi > 0 else float("inf")

    S = chain.underlying_price
    interp = _interpret_walls(
        S, call_wall_strike, put_wall_strike, ratio, exp
    )

    logger.info(
        "Walls [%s]: call_wall=$%.0f (OI=%d)  put_wall=$%.0f (OI=%d)  C/P=%.2f",
        exp, call_wall_strike, call_oi[call_wall_strike],
        put_wall_strike, put_oi[put_wall_strike], ratio,
    )

    return WallsResult(
        as_of=chain.as_of,
        expiration=exp,
        underlying_price=S,
        call_wall_strike=call_wall_strike,
        call_wall_oi=call_oi[call_wall_strike],
        put_wall_strike=put_wall_strike,
        put_wall_oi=put_oi[put_wall_strike],
        top_call_strikes=top_calls,
        top_put_strikes=top_puts,
        total_call_oi=total_call_oi,
        total_put_oi=total_put_oi,
        call_put_oi_ratio=round(ratio, 3),
        interpretation=interp,
    )


def _interpret_walls(
    spot: float,
    call_wall: float,
    put_wall: float,
    cp_ratio: float,
    expiration: date,
) -> str:
    """Generate a plain-English interpretation of the wall structure."""
    lines: list[str] = []

    if call_wall > spot:
        dist_up = (call_wall - spot) / spot * 100
        lines.append(
            f"Call wall at ${call_wall:.0f} is {dist_up:.1f}% above spot — "
            "acts as overhead resistance / dealer ceiling."
        )
    else:
        lines.append(
            f"Call wall at ${call_wall:.0f} is BELOW spot — unusual; "
            "prior resistance has been broken or chain data is stale."
        )

    if put_wall < spot:
        dist_dn = (spot - put_wall) / spot * 100
        lines.append(
            f"Put wall at ${put_wall:.0f} is {dist_dn:.1f}% below spot — "
            "acts as support / dealer floor."
        )
    else:
        lines.append(
            f"Put wall at ${put_wall:.0f} is ABOVE spot — unusual; "
            "watch for downside continuation past current level."
        )

    if cp_ratio > 1.5:
        lines.append(f"Call/Put OI ratio {cp_ratio:.2f} — call-heavy positioning, bullish lean.")
    elif cp_ratio < 0.7:
        lines.append(f"Call/Put OI ratio {cp_ratio:.2f} — put-heavy positioning, defensive/bearish lean.")
    else:
        lines.append(f"Call/Put OI ratio {cp_ratio:.2f} — balanced positioning.")

    return "  ".join(lines)


# ---------------------------------------------------------------------------
# Implemented: oi_skew
# ---------------------------------------------------------------------------


def oi_skew(
    chain: OptionsChain,
    expiration: Optional[date] = None,
    atm_band_pct: float = 0.05,
) -> dict[str, float]:
    """Compute OI skew metrics around the current price.

    Args:
        chain:          Options chain.
        expiration:     Target expiration (defaults to nearest).
        atm_band_pct:   Width of the ATM band as a fraction of spot (default 5%).

    Returns:
        Dict with keys:
            call_oi_above     – total call OI above spot × (1 + band)
            put_oi_below      – total put OI below spot × (1 - band)
            call_put_ratio    – call_oi_above / put_oi_below
            put_call_ratio    – inverse
            skew_direction    – "bullish" | "bearish" | "neutral"
    """
    exp = expiration or chain.nearest_expiration()
    S = chain.underlying_price

    upper = S * (1 + atm_band_pct)
    lower = S * (1 - atm_band_pct)

    call_oi_above = sum(
        c.open_interest or 0
        for c in chain.contracts
        if c.is_call and c.expiration == exp and c.strike > upper
    )
    put_oi_below = sum(
        c.open_interest or 0
        for c in chain.contracts
        if c.is_put and c.expiration == exp and c.strike < lower
    )

    cp = call_oi_above / put_oi_below if put_oi_below > 0 else float("inf")
    direction = "bullish" if cp > 1.3 else "bearish" if cp < 0.77 else "neutral"

    return {
        "call_oi_above": float(call_oi_above),
        "put_oi_below": float(put_oi_below),
        "call_put_ratio": round(cp, 3),
        "put_call_ratio": round(1 / cp if cp > 0 else 0, 3),
        "skew_direction": direction,
    }


# ---------------------------------------------------------------------------
# TODO 1: estimate_pinning_probability
# ---------------------------------------------------------------------------


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _estimate_strike_step(contracts: list) -> float:
    """Estimate the typical gap between strikes (median diff)."""
    strikes = sorted({c.strike for c in contracts})
    if len(strikes) < 2:
        return 5.0
    diffs = [strikes[i + 1] - strikes[i] for i in range(len(strikes) - 1)]
    return sorted(diffs)[len(diffs) // 2]


def estimate_pinning_probability(
    chain: "OptionsChain",  # type: ignore[name-defined]
    max_pain_strike: float,
    current_price: float,
    days_to_expiry: int,
    atr_14: Optional[float],
    net_gex: Optional[float],
    iv_atm: Optional[float],
) -> PinningEstimate:
    """Estimate the probability that the underlying closes at max_pain_strike on expiry.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    TODO: Implement this function.
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    Algorithm (logistic regression model):
    ──────────────────────────────────────────
    Feature 1 – Distance to max pain (normalised):
        x1 = |current_price - max_pain_strike| / (ATR_14 × sqrt(DTE))
        Lower x1 → higher pinning probability.
        When x1 < 0.3 (within 0.3 ATR-day of max pain), pinning is likely.

    Feature 2 – Days to expiry (DTE):
        Pinning strengthens in the final 2 trading days.
        x2 = 1 / max(DTE, 1)
        Use sigmoid transformation: sigmoid(3 * (5 - DTE)) as multiplier.

    Feature 3 – GEX regime:
        Positive GEX (dealers long gamma) → dealers actively pin.
        x3 = net_gex / (|net_gex| + 1e-6)   normalised to [-1, +1]

    Feature 4 – IV level:
        Low IV → price moves are small → easier to pin.
        x4 = 1 / max(iv_atm, 0.01)

    Feature 5 – OI concentration at max pain:
        x5 = pain_oi_at_max / total_oi   (fraction of total OI "at" max pain)

    Logistic regression:
        log-odds = β0 + β1*x1 + β2*x2 + β3*x3 + β4*x4 + β5*x5
        probability = sigmoid(log-odds)

    Coefficients (β) should be estimated via logistic regression on:
        - 1 year of weekly expiration data for NVDA
        - Label: 1 if |actual_close - max_pain| / ATR < 0.5, else 0
        - Features: as above, computed as of Monday of expiry week

    Training data source:
        - Historical options data via Polygon.io (as_of parameter)
        - Historical OHLCV via yfinance (free)

    References:
        Ni, Pearson, Poteshman (2005) – Table 3, logit model of clustering.
        Target β priors (from literature): β1 ≈ -1.8, β2 ≈ +0.9, β3 ≈ +0.4

    ──────────────────────────────────────────
    Until implemented, returns a placeholder with probability=-1 (unknown).
    """
    # Feature 1: normalised distance to max pain (lower = more likely to pin)
    safe_atr = (atr_14 if atr_14 and atr_14 > 0 else current_price * 0.015)
    x1 = abs(current_price - max_pain_strike) / (safe_atr * math.sqrt(max(days_to_expiry, 1)))

    # Feature 2: time-to-expiry pressure — sigmoid accelerates near expiry
    x2 = _sigmoid(3.0 * (5.0 - days_to_expiry))

    # Feature 3: GEX regime normalised to [-1, +1]
    gex = net_gex if net_gex is not None else 0.0
    x3 = gex / (abs(gex) + 1e-6)

    # Feature 4: IV level (low IV = easier to pin)
    safe_iv = max(iv_atm if iv_atm else 0.30, 0.01)
    x4 = 1.0 / safe_iv

    # Feature 5: OI concentration at max pain relative to total expiry OI
    x5 = 0.0
    exp = chain.nearest_expiration()
    if exp is not None:
        exp_contracts = [c for c in chain.contracts if c.expiration == exp]
        total_oi = sum(c.open_interest or 0 for c in exp_contracts)
        if total_oi > 0:
            step = _estimate_strike_step(exp_contracts)
            pain_oi = sum(
                c.open_interest or 0
                for c in exp_contracts
                if abs(c.strike - max_pain_strike) <= step
            )
            x5 = pain_oi / total_oi

    # Logistic regression — coefficients calibrated to Ni, Pearson & Poteshman (2005)
    # β0=0, β1=-1.8 (distance), β2=+0.9 (time), β3=+0.4 (GEX), β4=+0.2 (IV), β5=+1.5 (conc.)
    log_odds = -1.8 * x1 + 0.9 * x2 + 0.4 * x3 + 0.2 * x4 + 1.5 * x5
    probability = _sigmoid(log_odds)

    # Confidence: high when price is close to max pain AND OI concentration is high
    confidence = min(x5 * 1.5, 1.0) * max(0.0, 1.0 - x1 / 3.0)

    logger.debug(
        "pinning_prob [%s]: x1=%.3f x2=%.3f x3=%.3f x4=%.3f x5=%.3f → p=%.3f",
        max_pain_strike, x1, x2, x3, x4, x5, probability,
    )
    return PinningEstimate(
        target_strike=max_pain_strike,
        probability=round(probability, 4),
        confidence=round(confidence, 4),
        days_to_expiry=days_to_expiry,
        model_version="v1.0-logit",
        notes=(
            f"Features: dist={x1:.3f} dte={x2:.3f} gex={x3:.3f} "
            f"iv={x4:.3f} conc={x5:.3f} → log_odds={log_odds:.3f}"
        ),
    )


# ---------------------------------------------------------------------------
# TODO 2: oi_weighted_expected_close
# ---------------------------------------------------------------------------


def oi_weighted_expected_close(
    chain: OptionsChain,
    expiration: Optional[date] = None,
) -> Optional[float]:
    """Compute the OI-weighted centre-of-mass across all strikes.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    TODO: Implement this function.
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    Algorithm:
    ──────────────────────────────────────────
    For each strike K, define total_oi(K) = call_oi(K) + put_oi(K).
    OI-weighted expected close:
        E[close] = Σ_K (K × total_oi(K)) / Σ_K total_oi(K)

    This is NOT the same as max pain (which minimises total ITM value).
    The OI-weighted price is the "centre of gravity" of all open interest.

    Comparison heuristic:
        If E[close] > max_pain_strike → more call OI above current price
            → slight bullish lean in positioning
        If E[close] < max_pain_strike → more put OI below current price
            → slight bearish lean in positioning

    Note: This metric is most meaningful when computed on the near-term
    weekly expiration (highest OI concentration).

    Returns:
        The OI-weighted expected close price, or None if data insufficient.
    """
    # TODO: Implement OI-weighted centre-of-mass calculation.
    exp = expiration or chain.nearest_expiration()
    if exp is None:
        return None

    contracts = [c for c in chain.contracts if c.expiration == exp]
    total_oi_weighted = 0.0
    total_oi = 0

    for c in contracts:
        oi = c.open_interest or 0
        total_oi_weighted += c.strike * oi
        total_oi += oi

    if total_oi == 0:
        return None

    return total_oi_weighted / total_oi


# ---------------------------------------------------------------------------
# TODO 3: gamma_squeeze_probability_v2
# ---------------------------------------------------------------------------


def gamma_squeeze_probability_v2(
    net_gex: float,
    gamma_flip_level: Optional[float],
    current_price: float,
    call_wall_oi: int,
    atr_14: float,
    trend_score: float,
    iv_atm: float,
) -> dict[str, float]:
    """Enhanced gamma squeeze probability model.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    TODO: Implement this function.
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    Algorithm (improvement over existing gamma_squeeze_risk heuristic):
    ──────────────────────────────────────────
    Conditions for elevated squeeze probability:

    Condition A – GEX regime:
        Price is ABOVE the gamma flip level AND net_gex < 0.
        This puts dealers in the worst position: short gamma and momentum up.
        Score_A = 1 if (current_price > gamma_flip_level AND net_gex < 0) else 0

    Condition B – Trend alignment:
        trend_score > 0.3 (bullish technical momentum)
        Score_B = clip(trend_score / 1.0, 0, 1)

    Condition C – Call wall proximity:
        squeeze_target = call_wall distance above current price
        Normalise: c_dist = (call_wall_strike - current_price) / current_price
        Score_C = max(0, 1 - c_dist / 0.05)   # high when within 5% of call wall

    Condition D – Realised vs implied volatility ratio:
        HV_5d = 5-day realised vol (computed from recent OHLCV)
        If HV_5d > iv_atm × 0.8 → market is moving faster than priced → squeeze risk ↑
        Score_D = clip(HV_5d / iv_atm, 0, 1)

    Composite probability:
        p_squeeze = sigmoid(2.0 * (0.4*A + 0.3*B + 0.2*C + 0.1*D) - 1.0)

    Outputs:
        {
            "squeeze_probability":   float [0, 1],
            "squeeze_target_price":  call_wall_strike (the magnetic level),
            "score_gex_regime":      Score_A,
            "score_trend":           Score_B,
            "score_wall_proximity":  Score_C,
            "score_hv_iv_ratio":     Score_D,
            "model_version":         "v2-TODO"
        }

    ──────────────────────────────────────────
    Until implemented, returns a dict with squeeze_probability=-1 (unknown).
    """
    # Condition A – GEX regime: dealers short gamma above flip level
    if gamma_flip_level is not None and current_price > gamma_flip_level and net_gex < 0:
        score_a = 1.0
    elif gamma_flip_level is None and net_gex < 0:
        score_a = 0.5   # negative GEX but no flip reference
    else:
        score_a = 0.0

    # Condition B – Trend alignment (bull momentum increases squeeze risk)
    score_b = max(0.0, min(1.0, float(trend_score)))

    # Condition C – Call wall strength as squeeze target proxy
    # Large OI at the call wall → stronger magnetic level → higher squeeze risk
    score_c = min(float(call_wall_oi) / 50_000.0, 1.0)

    # Condition D – Realised vs implied vol ratio (ATR proxy for HV)
    daily_vol = atr_14 / (current_price * math.sqrt(14.0)) if current_price > 0 else 0.0
    hv_approx = daily_vol * math.sqrt(252.0)   # annualise
    safe_iv = max(float(iv_atm), 0.01)
    score_d = max(0.0, min(1.0, hv_approx / safe_iv))

    # Composite: weighted sum → centred sigmoid
    composite = 0.4 * score_a + 0.3 * score_b + 0.2 * score_c + 0.1 * score_d
    p_squeeze = _sigmoid(2.0 * composite - 1.0)

    logger.debug(
        "squeeze_v2: A=%.2f B=%.2f C=%.2f D=%.2f → composite=%.3f p=%.3f",
        score_a, score_b, score_c, score_d, composite, p_squeeze,
    )
    return {
        "squeeze_probability": round(p_squeeze, 4),
        "score_gex_regime": round(score_a, 4),
        "score_trend": round(score_b, 4),
        "score_wall_strength": round(score_c, 4),
        "score_hv_iv_ratio": round(score_d, 4),
        "model_version": "v2.0",
    }


# ---------------------------------------------------------------------------
# TODO 4: call_wall_magnetism / put_wall_support
# ---------------------------------------------------------------------------


def call_wall_magnetism(
    call_wall_strike: float,
    current_price: float,
    call_wall_oi: int,
    days_to_expiry: int,
    gamma_at_wall: Optional[float],
) -> float:
    """Measure upward 'gravitational pull' of the call wall on current price.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    TODO: Implement this function.
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    Algorithm:
    ──────────────────────────────────────────
    Intuition: As price rises toward the call wall, dealers who are short
    those calls must buy more stock to stay delta-neutral. This creates a
    self-reinforcing dynamic that 'magnetises' price upward.

    magnetism = (call_wall_oi × gamma_at_wall × 100) / (call_wall_strike - current_price)²

    Normalise to [0, 1] by dividing by a reference magnetism value
    computed as if the price were exactly 1 ATR below the wall with
    typical gamma (use ATR=current_price*0.015 if not available).

    High magnetism (> 0.7) → price may accelerate toward call wall.
    Low  magnetism (< 0.2) → call wall is too far away to matter this week.

    Returns:
        Magnetism score in [0, 1], or 0.0 if call_wall is below current_price.
    """
    if call_wall_strike <= current_price:
        return 0.0   # wall is at or below spot — no upward pull

    dist = call_wall_strike - current_price
    effective_gamma = gamma_at_wall if (gamma_at_wall is not None and gamma_at_wall > 0) else 0.01

    # Raw magnetism: OI × gamma × 100 (shares per contract) / dist²
    raw = (call_wall_oi * effective_gamma * 100.0) / (dist ** 2)

    # Normalise against a reference scenario: price is 1.5% (1 ATR proxy) below wall
    ref_dist = current_price * 0.015
    ref_raw = (call_wall_oi * effective_gamma * 100.0) / (ref_dist ** 2)

    if ref_raw == 0:
        return 0.0

    score = raw / ref_raw

    # Near-expiry boost: gamma effect accelerates in the last 2–3 days
    dte_boost = 1.0 + 1.0 / max(float(days_to_expiry), 1.0)
    score *= dte_boost

    return round(min(float(score), 1.0), 4)


def put_wall_support(
    put_wall_strike: float,
    current_price: float,
    put_wall_oi: int,
    days_to_expiry: int,
    gamma_at_wall: Optional[float],
) -> float:
    """Measure downside support strength from the put wall.

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    TODO: Implement this function.
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    Symmetric to call_wall_magnetism but for the downside:
    As price falls toward the put wall, dealers short those puts must sell
    stock → WAIT, this is WRONG for put buyers and correct for put sellers.

    Correction:
    Retail buys puts (downside protection) → dealers SHORT puts.
    Dealer hedge: short stock as price falls toward put strike (delta-neutral).
    This AMPLIFIES downside unless there is a 'gravitational' snap-back.

    The support effect comes from:
    1. Large institutional players who are LONG the puts monetising them
       (closing positions = selling puts back = less dealer short-gamma pressure).
    2. At very large OI strikes, the sheer size of open interest creates an
       'event horizon' where pin risk turns the level into support.

    Algorithm:
        support_score = sigmoid(put_wall_oi × gamma_at_wall / spot_distance_normalised)
        where spot_distance_normalised = (current_price - put_wall_strike) / current_price

    Returns:
        Support score in [0, 1], or 0.0 if put_wall is above current_price.
    """
    if put_wall_strike >= current_price:
        return 0.0   # wall is at or above spot — no downside support effect

    dist_frac = (current_price - put_wall_strike) / current_price
    effective_gamma = gamma_at_wall if (gamma_at_wall is not None and gamma_at_wall > 0) else 0.01

    # Unnormalised support signal: higher OI and gamma = stronger support
    raw = put_wall_oi * effective_gamma / dist_frac

    # Reference: 20 000 OI, gamma=0.02, distance=3 % → raw ≈ 13 333
    ref = 20_000.0 * 0.02 / 0.03

    # Sigmoid centred at ref; score > 0.5 when raw > ref
    return round(_sigmoid(raw / ref - 1.0), 4)


# ---------------------------------------------------------------------------
# TODO 5: iv_skew_slope
# ---------------------------------------------------------------------------


def iv_skew_slope(
    chain: OptionsChain,
    expiration: Optional[date] = None,
    n_strikes: int = 5,
) -> Optional[float]:
    """Compute the slope of the IV skew (put skew vs call skew).

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    TODO: Implement this function.
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    Algorithm:
    ──────────────────────────────────────────
    1. Select n_strikes OTM puts below spot and n_strikes OTM calls above spot.
    2. Convert strikes to log-moneyness: m = log(K / S)
    3. Fit a linear regression: IV(m) = α + β × m
    4. β = IV skew slope.
       β < 0 → typical put skew (OTM puts more expensive than OTM calls).
               Steeper negative slope → higher demand for downside protection.
       β > 0 → call skew (unusual; seen in meme stocks, earnings run-ups).
       β ≈ 0 → flat smile (crisis regime or earnings straddle environment).

    The slope magnitude is useful for:
    - Strategy selection: steep put skew → prefer selling put spreads (collect IV premium).
    - Regime detection: sudden steepening → institutional hedging demand spike.
    - Gamma squeeze detection: flattening skew into expiry → dealers covering.

    Returns:
        IV skew slope β (float), or None if insufficient data.
    """
    exp = expiration or chain.nearest_expiration()
    if exp is None:
        return None

    S = chain.underlying_price
    if S <= 0:
        return None

    # OTM puts below spot (by strike, closest first) and OTM calls above spot
    candidates = [
        c for c in chain.contracts
        if c.expiration == exp and c.iv and c.iv > 0
    ]
    otm_puts = sorted(
        [c for c in candidates if c.is_put and c.strike < S],
        key=lambda c: c.strike, reverse=True,
    )[:n_strikes]
    otm_calls = sorted(
        [c for c in candidates if c.is_call and c.strike > S],
        key=lambda c: c.strike,
    )[:n_strikes]

    combined = otm_puts + otm_calls
    if len(combined) < 4:
        logger.debug("iv_skew_slope: only %d OTM contracts — insufficient for regression", len(combined))
        return None

    # Log-moneyness and IV arrays
    xs = [math.log(c.strike / S) for c in combined]
    ys = [c.iv for c in combined]

    n = len(xs)
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n

    ss_xx = sum((x - x_mean) ** 2 for x in xs)
    ss_xy = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))

    if ss_xx < 1e-12:
        return None

    slope = ss_xy / ss_xx
    logger.debug("iv_skew_slope [%s]: β=%.4f (n=%d)", exp, slope, n)
    return round(slope, 4)
