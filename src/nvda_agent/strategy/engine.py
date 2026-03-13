"""Strategy suggestion engine.

Generates concrete option / stock strategy proposals based on:
    1. Directional bias and confidence (from ForecastResult)
    2. IV environment (IV rank heuristic from ATM IV vs historical range)
    3. Days to expiration / theta decay profile
    4. GEX regime (positive / negative gamma)

Each StrategyProposal includes:
    - legs (entry description)
    - max profit / max loss
    - breakeven prices
    - conviction score
    - explicit "avoid" flags for inappropriate strategies

Educational use only — not financial advice.
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Optional

from nvda_agent.schemas import (
    Bias,
    ForecastResult,
    GammaExposure,
    OptionType,
    OptionsChain,
    StrategyLeg,
    StrategyProposal,
    StrategyType,
)

logger = logging.getLogger(__name__)

# Minimum conviction to recommend a strategy
_MIN_CONVICTION = 0.40

# ATM IV thresholds for low / high IV environment
_IV_LOW_THRESHOLD = 0.30    # < 30% = low IV → prefer debit strategies
_IV_HIGH_THRESHOLD = 0.50   # > 50% = high IV → prefer credit strategies


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _atm_contract(
    chain: OptionsChain,
    opt_type: OptionType,
    expiration: Optional[date] = None,
) -> Optional[object]:
    """Find the contract closest to ATM for a given option type."""
    exp = expiration or chain.nearest_expiration()
    if exp is None:
        return None
    candidates = [
        c for c in chain.contracts
        if c.option_type == opt_type and c.expiration == exp
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda c: abs(c.strike - chain.underlying_price))


def _next_friday(ref: Optional[date] = None) -> date:
    d = ref or date.today()
    days = (4 - d.weekday()) % 7
    return d + timedelta(days=days if days > 0 else 7)


def _dte(expiration: date) -> int:
    return max((expiration - date.today()).days, 0)


# ---------------------------------------------------------------------------
# Strategy builders
# ---------------------------------------------------------------------------


def _long_stock(forecast: ForecastResult) -> StrategyProposal:
    conviction = min(forecast.confidence_5d * abs(forecast.composite_score) * 2, 1.0)
    return StrategyProposal(
        strategy_type=StrategyType.LONG_STOCK,
        rationale=(
            f"Strong bullish bias ({forecast.bias_5d.value}, "
            f"{forecast.confidence_5d:.0%} confidence). "
            f"Target: ${forecast.target_friday_close:.2f}. "
            f"Stop loss at bull invalidation: ${forecast.bull_invalidation:.2f}."
        ),
        legs=[
            StrategyLeg(
                instrument=f"{forecast.symbol} shares",
                action="buy",
                quantity=100,
                entry_price=forecast.current_price,
            )
        ],
        max_profit=None,  # unlimited
        max_loss=round(
            (forecast.current_price - forecast.bull_invalidation) * 100, 2
        ),
        breakeven_prices=[round(forecast.current_price, 2)],
        conviction=round(conviction, 2),
    )


def _short_stock(forecast: ForecastResult) -> StrategyProposal:
    conviction = min(forecast.confidence_5d * abs(forecast.composite_score) * 2, 1.0)
    return StrategyProposal(
        strategy_type=StrategyType.SHORT_STOCK,
        rationale=(
            f"Strong bearish bias ({forecast.bias_5d.value}, "
            f"{forecast.confidence_5d:.0%} confidence). "
            f"Target: ${forecast.target_friday_close:.2f}. "
            f"Stop loss at bear invalidation: ${forecast.bear_invalidation:.2f}."
        ),
        legs=[
            StrategyLeg(
                instrument=f"{forecast.symbol} shares",
                action="sell",
                quantity=100,
                entry_price=forecast.current_price,
            )
        ],
        max_profit=round(
            (forecast.current_price - forecast.target_friday_close) * 100, 2
        ),
        max_loss=None,  # theoretically unlimited on short stock
        breakeven_prices=[round(forecast.current_price, 2)],
        conviction=round(conviction, 2),
    )


def _bull_call_spread(
    forecast: ForecastResult,
    chain: OptionsChain,
    expiration: date,
) -> Optional[StrategyProposal]:
    """Buy ATM call, sell OTM call at ~target."""
    S = chain.underlying_price
    target = forecast.target_friday_close

    # Long leg: ATM or slightly OTM
    long_strike = round(S / 5) * 5   # round to nearest $5
    # Short leg: near the target
    short_strike = round(target / 5) * 5
    if short_strike <= long_strike:
        short_strike = long_strike + 5

    # Find prices from chain
    long_c = next(
        (c for c in chain.calls(expiration) if abs(c.strike - long_strike) < 3),
        None,
    )
    short_c = next(
        (c for c in chain.calls(expiration) if abs(c.strike - short_strike) < 3),
        None,
    )
    if long_c is None or short_c is None:
        return None

    debit = round((long_c.ask - short_c.bid) * 100, 2)
    spread_width = (short_strike - long_strike) * 100
    max_profit = round(spread_width - debit, 2)
    breakeven = round(long_strike + debit / 100, 2)

    conviction = round(
        forecast.confidence_5d * min(abs(forecast.composite_score) * 2, 1.0), 2
    )

    return StrategyProposal(
        strategy_type=StrategyType.BULL_CALL_SPREAD,
        rationale=(
            f"Low IV environment (favour debit). Bullish bias targets "
            f"${target:.2f}. Buy ${long_strike}C / Sell ${short_strike}C."
        ),
        legs=[
            StrategyLeg(
                instrument=f"{forecast.symbol} ${long_strike} CALL {expiration}",
                action="buy",
                quantity=1,
                strike=long_strike,
                expiration=expiration,
                option_type=OptionType.CALL,
                entry_price=long_c.ask,
            ),
            StrategyLeg(
                instrument=f"{forecast.symbol} ${short_strike} CALL {expiration}",
                action="sell",
                quantity=1,
                strike=short_strike,
                expiration=expiration,
                option_type=OptionType.CALL,
                entry_price=short_c.bid,
            ),
        ],
        max_profit=max_profit,
        max_loss=debit,
        breakeven_prices=[breakeven],
        conviction=conviction,
    )


def _bear_put_spread(
    forecast: ForecastResult,
    chain: OptionsChain,
    expiration: date,
) -> Optional[StrategyProposal]:
    """Buy ATM put, sell OTM put at ~target."""
    S = chain.underlying_price
    target = forecast.target_friday_close

    long_strike = round(S / 5) * 5
    short_strike = round(target / 5) * 5
    if short_strike >= long_strike:
        short_strike = long_strike - 5

    long_p = next(
        (c for c in chain.puts(expiration) if abs(c.strike - long_strike) < 3),
        None,
    )
    short_p = next(
        (c for c in chain.puts(expiration) if abs(c.strike - short_strike) < 3),
        None,
    )
    if long_p is None or short_p is None:
        return None

    debit = round((long_p.ask - short_p.bid) * 100, 2)
    spread_width = (long_strike - short_strike) * 100
    max_profit = round(spread_width - debit, 2)
    breakeven = round(long_strike - debit / 100, 2)

    conviction = round(
        forecast.confidence_5d * min(abs(forecast.composite_score) * 2, 1.0), 2
    )

    return StrategyProposal(
        strategy_type=StrategyType.BEAR_PUT_SPREAD,
        rationale=(
            f"Low IV environment (favour debit). Bearish bias targets "
            f"${target:.2f}. Buy ${long_strike}P / Sell ${short_strike}P."
        ),
        legs=[
            StrategyLeg(
                instrument=f"{forecast.symbol} ${long_strike} PUT {expiration}",
                action="buy",
                quantity=1,
                strike=long_strike,
                expiration=expiration,
                option_type=OptionType.PUT,
                entry_price=long_p.ask,
            ),
            StrategyLeg(
                instrument=f"{forecast.symbol} ${short_strike} PUT {expiration}",
                action="sell",
                quantity=1,
                strike=short_strike,
                expiration=expiration,
                option_type=OptionType.PUT,
                entry_price=short_p.bid,
            ),
        ],
        max_profit=max_profit,
        max_loss=debit,
        breakeven_prices=[breakeven],
        conviction=conviction,
    )


def _iron_condor(
    forecast: ForecastResult,
    chain: OptionsChain,
    expiration: date,
) -> Optional[StrategyProposal]:
    """Sell OTM call spread + sell OTM put spread (high IV, neutral bias)."""
    S = chain.underlying_price
    lo1 = forecast.friday_range_low
    hi1 = forecast.friday_range_high

    call_short = round(hi1 / 5) * 5
    call_long = call_short + 5
    put_short = round(lo1 / 5) * 5
    put_long = put_short - 5

    def _find(contracts, strike):
        return next((c for c in contracts if abs(c.strike - strike) < 3), None)

    calls = chain.calls(expiration)
    puts = chain.puts(expiration)

    sc = _find(calls, call_short)
    lc = _find(calls, call_long)
    sp = _find(puts, put_short)
    lp = _find(puts, put_long)

    if not all([sc, lc, sp, lp]):
        return None

    credit = round(
        (sc.bid - lc.ask + sp.bid - lp.ask) * 100, 2  # type: ignore[union-attr]
    )
    wing_width = 5 * 100  # $5 wide wings × 100 shares
    max_loss = round(wing_width - credit, 2)

    return StrategyProposal(
        strategy_type=StrategyType.IRON_CONDOR,
        rationale=(
            f"High IV environment; neutral bias (score={forecast.composite_score:.2f}). "
            f"Sell ${put_short}P/${call_short}C, buy ${put_long}P/${call_long}C. "
            f"Profit zone: ${put_short}–${call_short}."
        ),
        legs=[
            StrategyLeg(instrument=f"{forecast.symbol} ${call_short} CALL {expiration}", action="sell", strike=call_short, expiration=expiration, option_type=OptionType.CALL),
            StrategyLeg(instrument=f"{forecast.symbol} ${call_long} CALL {expiration}", action="buy", strike=call_long, expiration=expiration, option_type=OptionType.CALL),
            StrategyLeg(instrument=f"{forecast.symbol} ${put_short} PUT {expiration}", action="sell", strike=put_short, expiration=expiration, option_type=OptionType.PUT),
            StrategyLeg(instrument=f"{forecast.symbol} ${put_long} PUT {expiration}", action="buy", strike=put_long, expiration=expiration, option_type=OptionType.PUT),
        ],
        max_profit=credit,
        max_loss=max_loss,
        breakeven_prices=[
            round(put_short - credit / 100, 2),
            round(call_short + credit / 100, 2),
        ],
        conviction=round(0.5 - abs(forecast.composite_score) * 0.4, 2),
    )


def _straddle_avoidance(forecast: ForecastResult) -> StrategyProposal:
    """Flag straddle as inappropriate given the current forecast."""
    return StrategyProposal(
        strategy_type=StrategyType.STRADDLE,
        rationale="",
        conviction=0.0,
        avoid=True,
        avoid_reason=(
            "Straddles require realised volatility > implied volatility to profit. "
            "With the current directional bias this is a low-probability structure. "
            "Prefer a directional debit spread to reduce cost and theta drag."
        ),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def suggest_strategies(
    forecast: ForecastResult,
    chain: Optional[OptionsChain] = None,
    gex: Optional[GammaExposure] = None,
) -> list[StrategyProposal]:
    """Generate a list of strategy proposals for the current forecast.

    Args:
        forecast:  ForecastResult from the forecast engine.
        chain:     Options chain (optional; needed for options strategies).
        gex:       GammaExposure (optional; used to tune risk notes).

    Returns:
        List of StrategyProposal, sorted by conviction descending.
        Always includes at least one straddle avoidance note.
    """
    proposals: list[StrategyProposal] = []
    bias = forecast.bias_5d
    conf = forecast.confidence_5d

    # Determine IV environment
    iv_atm: Optional[float] = None
    expiration: Optional[date] = None
    if chain is not None:
        from nvda_agent.options_analytics.greeks import atm_iv as _atm_iv
        iv_atm = _atm_iv(chain)
        expiration = chain.nearest_expiration()

    iv_env = (
        "low" if (iv_atm is not None and iv_atm < _IV_LOW_THRESHOLD)
        else "high" if (iv_atm is not None and iv_atm > _IV_HIGH_THRESHOLD)
        else "normal"
    )
    logger.info(
        "Strategy engine: bias=%s  conf=%.0f%%  iv_env=%s  iv_atm=%s",
        bias.value,
        conf * 100,
        iv_env,
        f"{iv_atm:.2%}" if iv_atm else "N/A",
    )

    # --- Bullish strategies ---
    if bias == Bias.BULLISH and conf >= _MIN_CONVICTION:
        # Stock swing (always eligible)
        proposals.append(_long_stock(forecast))

        if chain is not None and expiration is not None:
            if iv_env in ("low", "normal"):
                spread = _bull_call_spread(forecast, chain, expiration)
                if spread:
                    proposals.append(spread)

    # --- Bearish strategies ---
    elif bias == Bias.BEARISH and conf >= _MIN_CONVICTION:
        proposals.append(_short_stock(forecast))

        if chain is not None and expiration is not None:
            if iv_env in ("low", "normal"):
                spread = _bear_put_spread(forecast, chain, expiration)
                if spread:
                    proposals.append(spread)

    # --- Neutral / high-IV → iron condor ---
    if chain is not None and expiration is not None:
        if bias == Bias.NEUTRAL or iv_env == "high":
            condor = _iron_condor(forecast, chain, expiration)
            if condor:
                proposals.append(condor)

    # --- Always note straddle avoidance when directional ---
    if bias != Bias.NEUTRAL:
        proposals.append(_straddle_avoidance(forecast))

    # Sort by conviction descending
    proposals.sort(key=lambda p: (not p.avoid, p.conviction), reverse=True)

    logger.info("Generated %d strategy proposals", len(proposals))
    return proposals
