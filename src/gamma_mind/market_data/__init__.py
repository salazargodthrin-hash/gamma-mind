"""Market data package.

Exports:
    OHLCVFetcher   – daily / intraday OHLCV bars (yfinance, free)
    OptionsChainFetcher – options chain snapshot (yfinance fallback;
                          Polygon.io / Databento when API keys are set)
    get_risk_free_rate  – current risk-free rate (^IRX / FRED / default)
"""

from .ohlcv import OHLCVFetcher, get_risk_free_rate
from .options_chain import OptionsChainFetcher

__all__ = ["OHLCVFetcher", "OptionsChainFetcher", "get_risk_free_rate"]
