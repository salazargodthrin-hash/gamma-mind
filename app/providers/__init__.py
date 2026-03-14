"""Provider interfaces for market data.

Defines the structural Protocols that every data-source adapter must satisfy.
Concrete implementations live alongside this file:

    yfinance_provider.py   – free, no credentials required
    polygon_provider.py    – Polygon.io (Starter plan, API key required)
    databento_provider.py  – Databento OPRA.PILLAR (API key required)

Adding a new provider:
    1. Implement OHLCVProvider + OptionsProvider protocols.
    2. Register the new provider class in registry.py.
    3. Add the API key to config.py and .env.example.
"""

from .base import OHLCVProvider, OptionsProvider, RateProvider
from .databento_provider import DatabentoOptionsProvider
from .polygon_provider import PolygonOHLCVProvider, PolygonOptionsProvider
from .registry import build_ohlcv_provider, build_options_provider, build_rate_provider
from .yfinance_provider import YFinanceOHLCVProvider, YFinanceOptionsProvider, YFinanceRateProvider

__all__ = [
    "OHLCVProvider",
    "OptionsProvider",
    "RateProvider",
    "PolygonOHLCVProvider",
    "PolygonOptionsProvider",
    "DatabentoOptionsProvider",
    "YFinanceOHLCVProvider",
    "YFinanceOptionsProvider",
    "YFinanceRateProvider",
    "build_ohlcv_provider",
    "build_options_provider",
    "build_rate_provider",
]
