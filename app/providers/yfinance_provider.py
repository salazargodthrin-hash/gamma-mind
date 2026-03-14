"""yfinance-backed provider implementations.

Free tier — no API credentials required.

Limitations vs paid providers:
    - Options chain data is scraped from Yahoo Finance; may be delayed or
      incomplete during pre/post-market hours.
    - Greeks are NOT provided; they are computed via Black-Scholes after fetch.
    - Intraday history limited to 60 days (15m) or 30 days (5m).
    - No historical options data (cannot backtest options signals without a
      paid source such as Polygon.io or Databento).
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

from gamma_mind.market_data.ohlcv import OHLCVFetcher
from gamma_mind.market_data.ohlcv import fetch_context_bars as _fetch_context
from gamma_mind.market_data.ohlcv import get_risk_free_rate as _get_rfr
from gamma_mind.market_data.options_chain import OptionsChainFetcher
from gamma_mind.schemas import OHLCVBar, OptionsChain, Timeframe

from .base import DataUnavailableError

logger = logging.getLogger(__name__)


class YFinanceOHLCVProvider:
    """OHLCVProvider backed by yfinance (free)."""

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        lookback_days: int = 252,
    ) -> list[OHLCVBar]:
        bars = OHLCVFetcher(symbol).fetch(timeframe, lookback_days=lookback_days)
        if not bars:
            raise DataUnavailableError(
                f"yfinance returned no {timeframe.value} bars for {symbol}"
            )
        return bars

    def fetch_context(
        self,
        symbols: list[str],
        lookback_days: int = 252,
    ) -> dict[str, list[OHLCVBar]]:
        # _fetch_context always fetches QQQ/SOXX/^VIX; symbols arg overrides
        result: dict[str, list[OHLCVBar]] = {}
        for sym in symbols:
            try:
                bars = OHLCVFetcher(sym).fetch(Timeframe.DAILY, lookback_days=lookback_days)
                result[sym] = bars
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not fetch context %s: %s", sym, exc)
                result[sym] = []
        return result


class YFinanceOptionsProvider:
    """OptionsProvider backed by yfinance (free)."""

    def fetch_chain(
        self,
        symbol: str,
        expiration: Optional[date] = None,
        max_expirations: int = 4,
    ) -> OptionsChain:
        chain = OptionsChainFetcher(symbol).fetch(
            expiration=expiration, max_expirations=max_expirations
        )
        if not chain.contracts:
            raise DataUnavailableError(
                f"yfinance returned an empty options chain for {symbol}"
            )
        return chain


class YFinanceRateProvider:
    """RateProvider that reads ^IRX (13-week T-bill) via yfinance."""

    def get_rate(self) -> float:
        return _get_rfr()
