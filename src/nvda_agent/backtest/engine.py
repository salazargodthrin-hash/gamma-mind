"""Walk-forward backtest engine.

Methodology:
    For each Monday over the evaluation period:
        1. Slice OHLCV history to bars available as-of that Monday open.
           (Strict look-ahead prevention: no future bars used.)
        2. Compute technical signals and regime from the slice.
        3. Run the forecast engine → predicted bias + Friday close.
        4. Record actual Friday close and directional return.
        5. Aggregate metrics across all weeks.

Options backtest:
    Historical options chain data is required for a full options backtest.
    This requires a paid data subscription (Polygon, Tradier, CBOE DataShop).

    TODO: Implement historical options backtest:
        - Fetch historical chains for each Monday via Polygon:
          GET /v3/snapshot/options/{ticker}?as_of=YYYY-MM-DD
          (requires Polygon Options Starter plan or higher)
        - Feed historical chain into forecast.engine.run_forecast()
        - Simulate strategy PnL with realistic fills

    Current implementation: technical-only backtest (free, no credentials).
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from nvda_agent.market_data.ohlcv import OHLCVFetcher, fetch_context_bars
from nvda_agent.schemas import (
    Bias,
    BacktestResult,
    BacktestWeek,
    OHLCVBar,
    Timeframe,
)
from nvda_agent.technical.indicators import compute_signals
from nvda_agent.technical.levels import find_levels
from nvda_agent.technical.regime import classify_regime
from nvda_agent.forecast.engine import run_forecast

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _monday_of_week(d: date) -> date:
    """Return the Monday on or before *d*."""
    return d - timedelta(days=d.weekday())


def _friday_of_week(monday: date) -> date:
    return monday + timedelta(days=4)


def _bars_up_to(bars: list[OHLCVBar], cutoff: date) -> list[OHLCVBar]:
    """Return bars with ts.date() <= cutoff (strict look-ahead fence)."""
    return [b for b in bars if b.ts.date() <= cutoff]


def _find_close_on(bars: list[OHLCVBar], target: date) -> Optional[float]:
    """Return the closing price on *target*, or the nearest prior day."""
    candidates = [b for b in bars if b.ts.date() <= target]
    if not candidates:
        return None
    return candidates[-1].close


def _actual_bias(ret: float) -> Bias:
    """Convert actual 5d return to directional Bias."""
    if ret > 0.005:     # > +0.5%
        return Bias.BULLISH
    if ret < -0.005:    # < -0.5%
        return Bias.BEARISH
    return Bias.NEUTRAL


def _generate_mondays(start: date, end: date) -> list[date]:
    """All Mondays in [start, end]."""
    d = _monday_of_week(start)
    if d < start:
        d += timedelta(weeks=1)
    mondays: list[date] = []
    while d <= end:
        mondays.append(d)
        d += timedelta(weeks=1)
    return mondays


# ---------------------------------------------------------------------------
# Single-week simulation
# ---------------------------------------------------------------------------


def _simulate_week(
    monday: date,
    all_daily: list[OHLCVBar],
    context: dict[str, list[OHLCVBar]],
    min_bars: int = 50,
) -> Optional[BacktestWeek]:
    """Simulate one week and return a BacktestWeek, or None if data insufficient."""
    friday = _friday_of_week(monday)

    # Slice history up to the Monday open (use Sunday-or-prior as cutoff)
    cutoff = monday - timedelta(days=1)
    historical = _bars_up_to(all_daily, cutoff)

    if len(historical) < min_bars:
        logger.debug("Skipping week %s: only %d historical bars", monday, len(historical))
        return None

    monday_open_close = _find_close_on(all_daily, monday)
    friday_close = _find_close_on(all_daily, friday)

    if monday_open_close is None or friday_close is None:
        logger.debug("Skipping week %s: missing price data", monday)
        return None

    # Compute signals and regime from historical slice
    try:
        signals = compute_signals(historical)
        levels = find_levels(historical)
        qqq = _bars_up_to(context.get("QQQ", []), cutoff)
        soxx = _bars_up_to(context.get("SOXX", []), cutoff)
        vix = _bars_up_to(context.get("^VIX", []), cutoff)
        regime = classify_regime(qqq, soxx, vix)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Signal computation failed for week %s: %s", monday, exc)
        return None

    current_price = historical[-1].close

    try:
        forecast = run_forecast(
            symbol="NVDA",
            current_price=current_price,
            signals=signals,
            regime=regime,
            levels=levels,
            chain=None,    # No historical options data in free backtest
            gex=None,
            max_pain=None,
            as_of=pd.Timestamp(monday).to_pydatetime(),
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Forecast failed for week %s: %s", monday, exc)
        return None

    error = abs(friday_close - forecast.target_friday_close)
    pct_error = error / friday_close if friday_close > 0 else 0.0
    ret_5d = (friday_close - monday_open_close) / monday_open_close

    bias_actual = _actual_bias(ret_5d)
    bias_correct = forecast.bias_5d == bias_actual or (
        forecast.bias_5d == Bias.NEUTRAL and abs(ret_5d) < 0.01
    )

    return BacktestWeek(
        week_start=monday,
        week_end=friday,
        friday_close_actual=round(friday_close, 2),
        friday_close_predicted=forecast.target_friday_close,
        friday_close_error=round(error, 2),
        friday_close_pct_error=round(pct_error, 4),
        bias_predicted=forecast.bias_5d,
        bias_actual=bias_actual,
        bias_correct=bias_correct,
        return_5d_actual=round(ret_5d, 5),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_backtest(
    symbol: str = "NVDA",
    months: int = 12,
    min_bars_per_week: int = 50,
) -> BacktestResult:
    """Run walk-forward backtest over the past *months* of daily data.

    NOTE: This is a technical-only backtest (no options signals).
    For a full options backtest see the TODO note at the top of this module.

    Args:
        symbol:             Ticker to backtest.
        months:             How many months of history to use.
        min_bars_per_week:  Minimum bars required to run a forecast.

    Returns:
        BacktestResult with per-week details and aggregate metrics.
    """
    lookback_days = months * 31 + 30  # buffer
    logger.info("Running backtest: %s  months=%d", symbol, months)

    # Fetch full history
    fetcher = OHLCVFetcher(symbol)
    all_daily = fetcher.fetch(Timeframe.DAILY, lookback_days=lookback_days)

    if not all_daily:
        raise RuntimeError(f"No daily data fetched for {symbol}")

    context = fetch_context_bars(lookback_days=lookback_days)

    # Determine evaluation window
    end_date = all_daily[-1].ts.date()
    start_date = end_date - timedelta(days=months * 31)

    mondays = _generate_mondays(start_date, end_date - timedelta(days=5))
    logger.info(
        "Backtesting %d weeks from %s to %s", len(mondays), start_date, end_date
    )

    weeks: list[BacktestWeek] = []
    for monday in mondays:
        week = _simulate_week(monday, all_daily, context, min_bars=min_bars_per_week)
        if week is not None:
            weeks.append(week)

    if not weeks:
        raise RuntimeError("Backtest produced no valid weeks – check data availability")

    # Aggregate metrics
    errors = [w.friday_close_error for w in weeks]
    pct_errors = [w.friday_close_pct_error for w in weeks]
    hit_rate = sum(1 for w in weeks if w.bias_correct) / len(weeks)

    logger.info(
        "Backtest complete: %d weeks  hit_rate=%.1f%%  mean_error=$%.2f",
        len(weeks),
        hit_rate * 100,
        float(np.mean(errors)),
    )

    return BacktestResult(
        symbol=symbol,
        start_date=weeks[0].week_start,
        end_date=weeks[-1].week_end,
        weeks_tested=len(weeks),
        mean_close_error=round(float(np.mean(errors)), 2),
        median_close_error=round(float(np.median(errors)), 2),
        mean_close_pct_error=round(float(np.mean(pct_errors)), 4),
        directional_hit_rate_5d=round(hit_rate, 4),
        weeks=weeks,
    )
