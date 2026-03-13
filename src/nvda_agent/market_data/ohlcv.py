"""OHLCV market data fetching.

Primary source : yfinance (free, no credentials required).
Context symbols: QQQ, SOXX, ^VIX fetched alongside NVDA.

TODO: Replace yfinance with a paid data vendor (Polygon, Alpaca, Refinitiv)
      for intraday data reliability in production:
        polygon_api_key  → config.settings.polygon_api_key
        Base URL: https://api.polygon.io/v2/aggs/ticker/{ticker}/range/...
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import yfinance as yf

from nvda_agent.schemas import OHLCVBar, Timeframe

logger = logging.getLogger(__name__)

# Symbols used for market regime context
CONTEXT_SYMBOLS = ["QQQ", "SOXX", "^VIX"]

# yfinance intraday history limits
_INTRADAY_MAX_DAYS: dict[str, int] = {
    "5m": 60,
    "15m": 60,
    "30m": 60,
    "1h": 730,
}


def _interval_str(tf: Timeframe) -> str:
    return tf.value


def _max_lookback(tf: Timeframe, requested: int) -> int:
    limit = _INTRADAY_MAX_DAYS.get(tf.value)
    if limit is None:
        return requested  # daily has no practical limit
    return min(requested, limit)


def _df_to_bars(df: "pandas.DataFrame") -> list[OHLCVBar]:  # type: ignore[name-defined]
    bars: list[OHLCVBar] = []
    for ts, row in df.iterrows():
        try:
            bars.append(
                OHLCVBar(
                    ts=(
                        ts.to_pydatetime().replace(tzinfo=timezone.utc)
                        if ts.tzinfo is None
                        else ts.to_pydatetime()
                    ),
                    open=float(row["Open"]),
                    high=float(row["High"]),
                    low=float(row["Low"]),
                    close=float(row["Close"]),
                    volume=float(row.get("Volume", 0) or 0),
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Skipping malformed bar at %s: %s", ts, exc)
    return bars


class OHLCVFetcher:
    """Fetch OHLCV bars for one symbol from yfinance."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        self._ticker = yf.Ticker(symbol)

    def fetch(self, timeframe: Timeframe, lookback_days: int = 252) -> list[OHLCVBar]:
        """Return a list of OHLCVBar sorted oldest-first.

        Args:
            timeframe:     Timeframe enum value.
            lookback_days: How many calendar days of history to request.
                           Intraday bars are capped by yfinance limits.
        """
        actual_days = _max_lookback(timeframe, lookback_days)
        end = datetime.now(tz=timezone.utc)
        start = end - timedelta(days=actual_days)

        logger.info(
            "Fetching %s %s bars from %s to %s",
            self.symbol,
            timeframe.value,
            start.date(),
            end.date(),
        )
        try:
            df = self._ticker.history(
                start=start.strftime("%Y-%m-%d"),
                end=end.strftime("%Y-%m-%d"),
                interval=_interval_str(timeframe),
                auto_adjust=True,
                prepost=False,
            )
        except Exception as exc:
            logger.error("yfinance fetch failed for %s: %s", self.symbol, exc)
            raise

        if df is None or df.empty:
            logger.warning("No data returned for %s %s", self.symbol, timeframe.value)
            return []

        bars = _df_to_bars(df)
        logger.info("Fetched %d bars for %s (%s)", len(bars), self.symbol, timeframe.value)
        return bars

    def fetch_multi_timeframe(
        self, lookback_days: int = 252
    ) -> dict[Timeframe, list[OHLCVBar]]:
        """Fetch daily, 15m, and 5m bars in one call."""
        return {
            Timeframe.DAILY: self.fetch(Timeframe.DAILY, lookback_days),
            Timeframe.FIFTEEN_MIN: self.fetch(Timeframe.FIFTEEN_MIN, 60),
            Timeframe.FIVE_MIN: self.fetch(Timeframe.FIVE_MIN, 30),
        }


def fetch_context_bars(lookback_days: int = 252) -> dict[str, list[OHLCVBar]]:
    """Fetch daily OHLCV bars for QQQ, SOXX, and ^VIX (regime context)."""
    result: dict[str, list[OHLCVBar]] = {}
    for sym in CONTEXT_SYMBOLS:
        try:
            result[sym] = OHLCVFetcher(sym).fetch(Timeframe.DAILY, lookback_days)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not fetch context symbol %s: %s", sym, exc)
            result[sym] = []
    return result


def get_risk_free_rate() -> float:
    """Return the current annualised risk-free rate.

    Priority:
    1. Live 13-week T-bill rate (^IRX) via yfinance
    2. Configured default (config.settings.risk_free_rate_default)

    TODO: Use FRED API for a more reliable live rate:
        https://fred.stlouisfed.org/series/DTB3
        Requires config.settings.fred_api_key
    """
    from nvda_agent.config import settings  # local import avoids circular

    try:
        irx = yf.Ticker("^IRX")
        rate = irx.fast_info.get("lastPrice")
        if rate and rate > 0:
            rate_decimal = float(rate) / 100.0
            logger.debug("Risk-free rate from ^IRX: %.4f", rate_decimal)
            return rate_decimal
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not fetch ^IRX: %s", exc)

    logger.info(
        "Using default risk-free rate: %.4f", settings.risk_free_rate_default
    )
    return settings.risk_free_rate_default
