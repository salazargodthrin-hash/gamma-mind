"""Provider registry – selects the best available provider at runtime.

Selection logic (first available wins):

    OHLCV:
        1. PolygonOHLCVProvider  if POLYGON_API_KEY is set
        2. YFinanceOHLCVProvider (free fallback)

    Options:
        1. PolygonOptionsProvider  if POLYGON_API_KEY is set
        2. TradierOptionsProvider  if TRADIER_API_KEY is set
        3. YFinanceOptionsProvider (free fallback – no Greeks)

    Rate:
        Always YFinanceRateProvider (^IRX via yfinance).
        TODO: Add FREDRateProvider when FRED_API_KEY is set.

The registry logs which provider it selects so you can verify the right
data source is active in production.
"""

from __future__ import annotations

import logging

from nvda_agent.config import settings

from .base import OHLCVProvider, OptionsProvider, RateProvider
from .polygon_provider import PolygonOHLCVProvider, PolygonOptionsProvider
from .tradier_provider import TradierOptionsProvider
from .yfinance_provider import (
    YFinanceOHLCVProvider,
    YFinanceOptionsProvider,
    YFinanceRateProvider,
)

logger = logging.getLogger(__name__)


def build_ohlcv_provider() -> OHLCVProvider:
    """Return the best available OHLCV provider."""
    if settings.polygon_api_key:
        logger.info("OHLCV provider: Polygon.io")
        return PolygonOHLCVProvider()  # type: ignore[return-value]
    logger.info("OHLCV provider: yfinance (free fallback)")
    return YFinanceOHLCVProvider()


def build_options_provider() -> OptionsProvider:
    """Return the best available options chain provider."""
    if settings.polygon_api_key:
        logger.info("Options provider: Polygon.io")
        return PolygonOptionsProvider()  # type: ignore[return-value]
    if settings.tradier_api_key:
        logger.info(
            "Options provider: Tradier (%s)",
            "sandbox" if settings.tradier_sandbox else "live",
        )
        return TradierOptionsProvider()  # type: ignore[return-value]
    logger.info("Options provider: yfinance (free fallback – Greeks computed via BS)")
    return YFinanceOptionsProvider()


def build_rate_provider() -> RateProvider:
    """Return the risk-free rate provider."""
    # TODO: Return FREDRateProvider() when settings.fred_api_key is set.
    logger.info("Rate provider: ^IRX via yfinance")
    return YFinanceRateProvider()
