"""Tests for provider interfaces and registry."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest

from app.providers.base import (
    CredentialsMissingError,
    DataUnavailableError,
    OHLCVProvider,
    OptionsProvider,
    RateProvider,
)
from app.providers.polygon_provider import PolygonOHLCVProvider, PolygonOptionsProvider
from app.providers.tradier_provider import TradierOptionsProvider
from app.providers.yfinance_provider import (
    YFinanceOHLCVProvider,
    YFinanceOptionsProvider,
    YFinanceRateProvider,
)
from nvda_agent.schemas import OHLCVBar, OptionsChain, Timeframe
from tests.conftest import make_chain, make_daily_bars


# ---------------------------------------------------------------------------
# Protocol conformance checks
# ---------------------------------------------------------------------------


class TestProtocolConformance:
    """Verify that all concrete providers satisfy the Protocol interfaces."""

    def test_yfinance_ohlcv_is_ohlcv_provider(self):
        assert isinstance(YFinanceOHLCVProvider(), OHLCVProvider)

    def test_yfinance_options_is_options_provider(self):
        assert isinstance(YFinanceOptionsProvider(), OptionsProvider)

    def test_yfinance_rate_is_rate_provider(self):
        assert isinstance(YFinanceRateProvider(), RateProvider)

    def test_polygon_ohlcv_is_ohlcv_provider(self):
        assert isinstance(PolygonOHLCVProvider(), OHLCVProvider)

    def test_polygon_options_is_options_provider(self):
        assert isinstance(PolygonOptionsProvider(), OptionsProvider)

    def test_tradier_options_is_options_provider(self):
        assert isinstance(TradierOptionsProvider(), OptionsProvider)


# ---------------------------------------------------------------------------
# Stub providers raise NotImplementedError
# ---------------------------------------------------------------------------


class TestStubProviders:
    def test_polygon_ohlcv_raises(self):
        with pytest.raises(NotImplementedError):
            PolygonOHLCVProvider().fetch_bars("NVDA", Timeframe.DAILY)

    def test_polygon_options_raises(self):
        with pytest.raises(NotImplementedError):
            PolygonOptionsProvider().fetch_chain("NVDA")

    def test_tradier_options_raises(self):
        with pytest.raises(NotImplementedError):
            TradierOptionsProvider().fetch_chain("NVDA")


# ---------------------------------------------------------------------------
# Registry selects correct provider
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_no_api_key_selects_yfinance_ohlcv(self):
        from app.providers.registry import build_ohlcv_provider
        from nvda_agent.config import settings

        original = settings.polygon_api_key
        settings.polygon_api_key = ""
        try:
            provider = build_ohlcv_provider()
            assert isinstance(provider, YFinanceOHLCVProvider)
        finally:
            settings.polygon_api_key = original

    def test_no_api_key_selects_yfinance_options(self):
        from app.providers.registry import build_options_provider
        from nvda_agent.config import settings

        orig_poly = settings.polygon_api_key
        orig_tradier = settings.tradier_api_key
        settings.polygon_api_key = ""
        settings.tradier_api_key = ""
        try:
            provider = build_options_provider()
            assert isinstance(provider, YFinanceOptionsProvider)
        finally:
            settings.polygon_api_key = orig_poly
            settings.tradier_api_key = orig_tradier

    def test_polygon_key_selects_polygon_provider(self):
        from app.providers.registry import build_ohlcv_provider
        from nvda_agent.config import settings

        original = settings.polygon_api_key
        settings.polygon_api_key = "test-key-12345"
        try:
            provider = build_ohlcv_provider()
            assert isinstance(provider, PolygonOHLCVProvider)
        finally:
            settings.polygon_api_key = original

    def test_rate_provider_always_yfinance(self):
        from app.providers.registry import build_rate_provider

        provider = build_rate_provider()
        assert isinstance(provider, YFinanceRateProvider)


# ---------------------------------------------------------------------------
# YFinanceOHLCVProvider (mocked to avoid network calls)
# ---------------------------------------------------------------------------


class _FakeOHLCVFetcher:
    def fetch(self, timeframe, lookback_days=252):
        return make_daily_bars(n=60)


class TestYFinanceOHLCVProvider:
    def test_fetch_bars_returns_non_empty(self):
        provider = YFinanceOHLCVProvider()
        with patch("app.providers.yfinance_provider.OHLCVFetcher", return_value=_FakeOHLCVFetcher()):
            bars = provider.fetch_bars("NVDA", Timeframe.DAILY, lookback_days=60)
        assert len(bars) > 0
        assert all(isinstance(b, OHLCVBar) for b in bars)

    def test_fetch_bars_raises_on_empty(self):
        provider = YFinanceOHLCVProvider()

        class _EmptyFetcher:
            def fetch(self, *a, **kw):
                return []

        with patch("app.providers.yfinance_provider.OHLCVFetcher", return_value=_EmptyFetcher()):
            with pytest.raises(DataUnavailableError):
                provider.fetch_bars("FAKE", Timeframe.DAILY)


# ---------------------------------------------------------------------------
# YFinanceOptionsProvider (mocked)
# ---------------------------------------------------------------------------


class TestYFinanceOptionsProvider:
    def test_fetch_chain_returns_chain(self):
        provider = YFinanceOptionsProvider()
        fake_chain = make_chain()

        class _FakeFetcher:
            def fetch(self, *a, **kw):
                return fake_chain

        with patch("app.providers.yfinance_provider.OptionsChainFetcher", return_value=_FakeFetcher()):
            chain = provider.fetch_chain("NVDA")
        assert isinstance(chain, OptionsChain)
        assert len(chain.contracts) > 0

    def test_fetch_chain_raises_on_empty(self):
        provider = YFinanceOptionsProvider()
        empty_chain = OptionsChain(
            symbol="NVDA",
            as_of=datetime.now(tz=timezone.utc),
            underlying_price=100.0,
        )

        class _FakeFetcher:
            def fetch(self, *a, **kw):
                return empty_chain

        with patch("app.providers.yfinance_provider.OptionsChainFetcher", return_value=_FakeFetcher()):
            with pytest.raises(DataUnavailableError):
                provider.fetch_chain("NVDA")
