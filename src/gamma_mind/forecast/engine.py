"""Forecast engine.

Combines technical, options, and regime signals into a directional forecast
and a probability-weighted Friday close range.

Scoring model:
    composite_score = w_tech × technical_score
                    + w_opts × options_score
                    + w_reg  × regime_score

    Each sub-score ∈ [-1, +1], composite ∈ [-1, +1].

    Default weights:  technical=0.40, options=0.40, regime=0.20

Friday close range:
    Expected move (1σ) = S × ATM_IV × √(T/252)
    where T = calendar days to next Friday.

    If IV is not available, falls back to ATR-based estimate:
    Expected move ≈ √T × daily_ATR

    The point estimate is shifted by up to ±0.5σ based on composite_score.
"""

from __future__ import annotations

import logging
import math
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import numpy as np

from gamma_mind.schemas import (
    Bias,
    ForecastResult,
    GammaExposure,
    MarketRegime,
    MaxPainResult,
    OptionsChain,
    PriceLevel,
    TechnicalSignals,
)
from gamma_mind.options_analytics.greeks import atm_iv

logger = logging.getLogger(__name__)

# Default weights
W_TECH = 0.40
W_OPTS = 0.40
W_REG = 0.20


# ---------------------------------------------------------------------------
# Sub-score functions
# ---------------------------------------------------------------------------


def _technical_score(sig: TechnicalSignals) -> float:
    """Return a score in [-1, +1] from technical indicators."""
    score = 0.0
    weight_sum = 0.0

    # --- RSI (weight 1.5) ---
    if sig.rsi_14 is not None:
        w = 1.5
        if sig.rsi_14 > 70:
            s = -0.7   # overbought
        elif sig.rsi_14 < 30:
            s = +0.7   # oversold (contrarian)
        elif sig.rsi_14 > 55:
            s = +0.3
        elif sig.rsi_14 < 45:
            s = -0.3
        else:
            s = 0.0
        score += w * s
        weight_sum += w

    # --- MACD histogram (weight 1.0) ---
    if sig.macd_hist is not None and sig.atr_14 and sig.atr_14 > 0:
        w = 1.0
        # Normalise histogram by ATR to make it scale-independent
        norm_h = sig.macd_hist / sig.atr_14
        s = float(np.clip(norm_h * 2, -1.0, 1.0))
        score += w * s
        weight_sum += w

    # --- EMA alignment (weight 2.0) ---
    if all(
        x is not None
        for x in [sig.ema_9, sig.ema_21, sig.ema_50, sig.close]
    ):
        w = 2.0
        c = sig.close
        e9, e21, e50 = sig.ema_9, sig.ema_21, sig.ema_50  # type: ignore[assignment]
        if c > e9 > e21 > e50:
            s = +1.0  # full bullish stack
        elif c < e9 < e21 < e50:
            s = -1.0  # full bearish stack
        elif c > e21 > e50:
            s = +0.5
        elif c < e21 < e50:
            s = -0.5
        elif c > e9:
            s = +0.2
        elif c < e9:
            s = -0.2
        else:
            s = 0.0
        score += w * s
        weight_sum += w

    # --- Stochastic (weight 0.75) ---
    if sig.stoch_k is not None and sig.stoch_d is not None:
        w = 0.75
        k, d = sig.stoch_k, sig.stoch_d
        if k > 80 and d > 80:
            s = -0.5   # overbought
        elif k < 20 and d < 20:
            s = +0.5   # oversold
        elif k > d:
            s = +0.2   # bullish cross
        else:
            s = -0.2
        score += w * s
        weight_sum += w

    # --- Bollinger Band position (weight 0.75) ---
    if (
        sig.bb_upper is not None
        and sig.bb_lower is not None
        and sig.bb_mid is not None
    ):
        w = 0.75
        band_width = sig.bb_upper - sig.bb_lower
        if band_width > 0:
            pos = (sig.close - sig.bb_lower) / band_width  # 0=lower, 1=upper
            s = float(np.clip((pos - 0.5) * 2, -1.0, 1.0))
            # Invert at extremes (mean-reversion signal)
            if pos > 0.9:
                s = -0.4
            elif pos < 0.1:
                s = +0.4
            score += w * s
            weight_sum += w

    if weight_sum == 0:
        return 0.0
    return float(np.clip(score / weight_sum, -1.0, 1.0))


def _options_score(
    gex: Optional[GammaExposure],
    max_pain: Optional[MaxPainResult],
    current_price: float,
) -> float:
    """Return a score in [-1, +1] from options structure."""
    score = 0.0
    weight_sum = 0.0

    # --- Max pain pull (weight 1.5) ---
    if max_pain is not None and current_price > 0:
        w = 1.5
        # Normalise pull by expected weekly move ≈ 2-3%
        pull = (max_pain.max_pain_strike - current_price) / current_price
        s = float(np.clip(pull / 0.03, -1.0, 1.0))
        score += w * s
        weight_sum += w

    # --- GEX regime (weight 2.0) ---
    if gex is not None:
        w = 2.0
        if gex.is_positive_gamma:
            # Positive GEX → pinning → slight bias toward max pain
            if max_pain is not None:
                direction = np.sign(max_pain.max_pain_strike - current_price)
                s = float(direction * 0.3)
            else:
                s = 0.0
        else:
            # Negative GEX → dealers short gamma → amplify current momentum
            # Use the sign of net_gex relative to current price vs flip level
            if gex.gamma_flip_level is not None:
                s = +0.4 if current_price > gex.gamma_flip_level else -0.4
            else:
                s = 0.0
        score += w * s
        weight_sum += w

        # --- Gamma squeeze risk (weight 0.5) ---
        if gex.gamma_squeeze_risk > 0.6:
            w2 = 0.5
            # High squeeze risk → bullish momentum bias when above flip
            if gex.gamma_flip_level and current_price > gex.gamma_flip_level:
                score += w2 * 0.5
            weight_sum += w2

    if weight_sum == 0:
        return 0.0
    return float(np.clip(score / weight_sum, -1.0, 1.0))


# ---------------------------------------------------------------------------
# Bias and confidence helpers
# ---------------------------------------------------------------------------


def _bias_from_score(score: float) -> Bias:
    if score > 0.15:
        return Bias.BULLISH
    if score < -0.15:
        return Bias.BEARISH
    return Bias.NEUTRAL


def _confidence_from_score(score: float) -> float:
    """Map |score| → confidence in [0.50, 0.90].

    |score|=0   → 50% (coin flip)
    |score|=1   → 90% (strong conviction)
    """
    return round(0.50 + 0.40 * min(abs(score), 1.0), 3)


# ---------------------------------------------------------------------------
# Friday close range
# ---------------------------------------------------------------------------


def _days_to_next_friday(as_of: Optional[date] = None) -> int:
    """Calendar days from today (or as_of) to the next (or current) Friday."""
    d = as_of or date.today()
    # weekday: Mon=0 … Fri=4 … Sun=6
    days_ahead = (4 - d.weekday()) % 7
    return days_ahead if days_ahead > 0 else 7


def _friday_range(
    current_price: float,
    composite_score: float,
    iv_atm: Optional[float],
    atr_14: Optional[float],
    days_to_friday: int,
) -> tuple[float, float, float, float, float]:
    """Return (target, low_1s, high_1s, low_2s, high_2s)."""
    T_years = days_to_friday / 252.0

    if iv_atm and iv_atm > 0:
        # IV-based expected move (most accurate)
        expected_move_1s = current_price * iv_atm * math.sqrt(T_years)
        logger.debug(
            "Friday range via IV: iv_atm=%.2f%%  days=%d  EM_1s=%.2f",
            iv_atm * 100,
            days_to_friday,
            expected_move_1s,
        )
    elif atr_14 and atr_14 > 0:
        # ATR-based (random walk approximation)
        expected_move_1s = math.sqrt(days_to_friday) * atr_14
        logger.debug(
            "Friday range via ATR: atr=%.2f  days=%d  EM_1s=%.2f",
            atr_14,
            days_to_friday,
            expected_move_1s,
        )
    else:
        # Fallback: assume 3% weekly move
        expected_move_1s = current_price * 0.03
        logger.warning("No IV or ATR available – using 3%% default expected move")

    # Bias-shift: shift centre by up to ±0.4σ based on composite_score
    bias_shift = composite_score * 0.4 * expected_move_1s
    target = current_price + bias_shift

    return (
        target,
        target - expected_move_1s,
        target + expected_move_1s,
        target - 2 * expected_move_1s,
        target + 2 * expected_move_1s,
    )


# ---------------------------------------------------------------------------
# Narrative helpers
# ---------------------------------------------------------------------------


def _build_narratives(
    sig: TechnicalSignals,
    regime: MarketRegime,
    gex: Optional[GammaExposure],
    max_pain: Optional[MaxPainResult],
    composite_score: float,
) -> tuple[str, str, list[str]]:
    """Generate plain-English bull case, bear case, and key risks."""
    bull_parts: list[str] = []
    bear_parts: list[str] = []
    risks: list[str] = []

    # Technical
    if sig.rsi_14 is not None:
        if sig.rsi_14 < 35:
            bull_parts.append(f"RSI ({sig.rsi_14:.0f}) is oversold — potential mean-reversion bounce.")
        elif sig.rsi_14 > 65:
            bear_parts.append(f"RSI ({sig.rsi_14:.0f}) is overbought — momentum may be exhausted.")

    if sig.ema_9 and sig.ema_21 and sig.close > sig.ema_9 > sig.ema_21:
        bull_parts.append("Price is above rising short-term EMAs (9/21) — uptrend intact.")
    elif sig.ema_9 and sig.ema_21 and sig.close < sig.ema_9 < sig.ema_21:
        bear_parts.append("Price is below falling short-term EMAs (9/21) — downtrend intact.")

    if sig.macd_hist is not None and sig.macd_hist > 0:
        bull_parts.append("MACD histogram is positive — bullish momentum.")
    elif sig.macd_hist is not None and sig.macd_hist < 0:
        bear_parts.append("MACD histogram is negative — bearish momentum.")

    # Options
    if max_pain is not None and sig.close > 0:
        pull = max_pain.max_pain_strike - sig.close
        direction = "above" if pull > 0 else "below"
        bull_parts.append(
            f"Max pain is ${max_pain.max_pain_strike:.0f} ({direction} current price) "
            f"— options market gravity pull."
        ) if pull > 0 else bear_parts.append(
            f"Max pain is ${max_pain.max_pain_strike:.0f} ({direction} current price) "
            f"— options market gravity pull."
        )

    if gex is not None:
        if gex.is_positive_gamma:
            bull_parts.append(
                f"Positive GEX (${gex.net_gex:.1f}M) — dealer hedging should dampen volatility."
            )
        else:
            risks.append(
                f"Negative GEX (${gex.net_gex:.1f}M) — dealers are short gamma; "
                "moves could be amplified."
            )
        if gex.gamma_squeeze_risk > 0.65:
            risks.append(
                f"Elevated gamma squeeze risk ({gex.gamma_squeeze_risk:.0%}) — "
                "watch for sharp intraday acceleration."
            )

    # Regime
    if regime.qqq_trend == "uptrend":
        bull_parts.append(f"QQQ is in an uptrend — macro tailwind for tech.")
    elif regime.qqq_trend == "downtrend":
        bear_parts.append(f"QQQ is in a downtrend — macro headwind for tech.")

    if regime.soxx_trend == "uptrend":
        bull_parts.append(f"SOXX (semiconductors) is in an uptrend — sector tailwind.")
    elif regime.soxx_trend == "downtrend":
        bear_parts.append(f"SOXX is in a downtrend — semiconductor sector pressure.")

    if regime.vix_regime in ("elevated", "high"):
        risks.append(
            f"VIX at {regime.vix_level:.1f} ({regime.vix_regime}) — "
            "elevated macro uncertainty; wider swings likely."
        )

    bull_case = " ".join(bull_parts) if bull_parts else "No strong bullish signals identified."
    bear_case = " ".join(bear_parts) if bear_parts else "No strong bearish signals identified."
    if not risks:
        risks.append("No specific elevated risk factors identified at this time.")

    return bull_case, bear_case, risks


# ---------------------------------------------------------------------------
# Invalidation levels
# ---------------------------------------------------------------------------


def _invalidation_levels(
    current_price: float,
    levels: list[PriceLevel],
    atr_14: Optional[float],
) -> tuple[float, float]:
    """Compute bull and bear invalidation prices.

    Bull invalidation: first support level below current price (or 1.5×ATR below).
    Bear invalidation: first resistance level above current price (or 1.5×ATR above).
    """
    default_offset = (atr_14 or current_price * 0.03) * 1.5

    supports = sorted(
        [l.price for l in levels if l.level_type == "support" and l.price < current_price],
        reverse=True,
    )
    resistances = sorted(
        [l.price for l in levels if l.level_type == "resistance" and l.price > current_price]
    )

    bull_inv = supports[0] if supports else current_price - default_offset
    bear_inv = resistances[0] if resistances else current_price + default_offset

    return round(bull_inv, 2), round(bear_inv, 2)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_forecast(
    symbol: str,
    current_price: float,
    signals: TechnicalSignals,
    regime: MarketRegime,
    levels: list[PriceLevel],
    chain: Optional[OptionsChain] = None,
    gex: Optional[GammaExposure] = None,
    max_pain: Optional[MaxPainResult] = None,
    technical_weight: float = W_TECH,
    options_weight: float = W_OPTS,
    regime_weight: float = W_REG,
    as_of: Optional[datetime] = None,
) -> ForecastResult:
    """Run the forecast engine and return a ForecastResult.

    Args:
        symbol:        Ticker symbol (e.g. "NVDA").
        current_price: Latest underlying price.
        signals:       TechnicalSignals from the technical module.
        regime:        MarketRegime from the regime module.
        levels:        Key price levels from the levels module.
        chain:         Options chain (optional; needed for IV-based range).
        gex:           GammaExposure (optional).
        max_pain:      MaxPainResult (optional).
        technical_weight / options_weight / regime_weight: Blend weights
            (must sum to 1.0).
        as_of:         Override reference datetime (default: now UTC).

    Returns:
        ForecastResult with directional bias, confidence, and Friday range.
    """
    if not math.isclose(technical_weight + options_weight + regime_weight, 1.0, abs_tol=1e-6):
        raise ValueError("Weights must sum to 1.0")

    now = as_of or datetime.now(tz=timezone.utc)

    # Sub-scores
    t_score = _technical_score(signals)
    o_score = _options_score(gex, max_pain, current_price)
    r_score = regime.regime_score  # already in [-1, +1]

    composite = (
        technical_weight * t_score
        + options_weight * o_score
        + regime_weight * r_score
    )
    composite = float(np.clip(composite, -1.0, 1.0))

    # Longer-horizon (10d) bias weights regime more heavily
    composite_10d = (
        0.35 * t_score
        + 0.30 * o_score
        + 0.35 * r_score
    )
    composite_10d = float(np.clip(composite_10d, -1.0, 1.0))

    bias_5d = _bias_from_score(composite)
    bias_10d = _bias_from_score(composite_10d)
    conf_5d = _confidence_from_score(composite)
    conf_10d = _confidence_from_score(composite_10d)

    # Friday close range
    iv = atm_iv(chain) if chain else None
    days_to_friday = _days_to_next_friday(now.date())
    target, lo1, hi1, lo2, hi2 = _friday_range(
        current_price,
        composite,
        iv,
        signals.atr_14,
        days_to_friday,
    )

    # Combine provided levels with options-derived levels
    all_levels = list(levels)
    if max_pain is not None:
        all_levels.append(
            PriceLevel(
                price=max_pain.max_pain_strike,
                level_type="max_pain",
                strength=0.7,
                description=f"Max pain ({max_pain.expiration})",
            )
        )
    if gex is not None:
        if gex.largest_positive_gamma_strike is not None:
            all_levels.append(
                PriceLevel(
                    price=gex.largest_positive_gamma_strike,
                    level_type="gamma_wall",
                    strength=0.8,
                    description="Largest positive gamma strike (call wall)",
                )
            )
        if gex.largest_negative_gamma_strike is not None:
            all_levels.append(
                PriceLevel(
                    price=gex.largest_negative_gamma_strike,
                    level_type="gamma_wall",
                    strength=0.7,
                    description="Largest negative gamma strike (put wall)",
                )
            )

    # Narratives
    bull_case, bear_case, risks = _build_narratives(signals, regime, gex, max_pain, composite)

    # Invalidation
    bull_inv, bear_inv = _invalidation_levels(current_price, all_levels, signals.atr_14)

    logger.info(
        "Forecast: bias_5d=%s (%.0f%%)  composite=%.3f  "
        "target=$%.2f  range=[$%.2f, $%.2f]",
        bias_5d.value,
        conf_5d * 100,
        composite,
        target,
        lo1,
        hi1,
    )

    return ForecastResult(
        as_of=now,
        symbol=symbol,
        current_price=current_price,
        bias_5d=bias_5d,
        bias_10d=bias_10d,
        confidence_5d=conf_5d,
        confidence_10d=conf_10d,
        target_friday_close=round(target, 2),
        friday_range_low=round(lo1, 2),
        friday_range_high=round(hi1, 2),
        friday_range_low_2s=round(lo2, 2),
        friday_range_high_2s=round(hi2, 2),
        key_levels=all_levels,
        technical_score=round(t_score, 3),
        options_score=round(o_score, 3),
        regime_score=round(r_score, 3),
        composite_score=round(composite, 3),
        technical_weight=technical_weight,
        options_weight=options_weight,
        regime_weight=regime_weight,
        bull_case=bull_case,
        bear_case=bear_case,
        key_risks=risks,
        bull_invalidation=bull_inv,
        bear_invalidation=bear_inv,
    )
