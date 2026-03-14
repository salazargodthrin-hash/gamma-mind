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
from app.providers.databento_provider import DatabentoOptionsProvider
from app.providers.polygon_provider import PolygonOHLCVProvider, PolygonOptionsProvider
from app.providers.yfinance_provider import (
    YFinanceOHLCVProvider,
    YFinanceOptionsProvider,
    YFinanceRateProvider,
)
from gamma_mind.schemas import OHLCVBar, OptionsChain, Timeframe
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

    def test_databento_options_is_options_provider(self):
        assert isinstance(DatabentoOptionsProvider(api_key="dummy"), OptionsProvider)


# ---------------------------------------------------------------------------
# Providers without credentials fail fast
# ---------------------------------------------------------------------------


class TestStubProviders:
    def test_polygon_ohlcv_raises(self):
        with pytest.raises(CredentialsMissingError):
            PolygonOHLCVProvider().fetch_bars("NVDA", Timeframe.DAILY)

    def test_polygon_options_raises(self):
        with pytest.raises(CredentialsMissingError):
            PolygonOptionsProvider().fetch_chain("NVDA")

    def test_databento_options_raises_import_error_without_sdk(self):
        """DatabentoOptionsProvider raises ImportError when databento package is absent."""
        import sys
        from unittest.mock import patch

        provider = DatabentoOptionsProvider(api_key="dummy")
        with patch.dict(sys.modules, {"databento": None}):
            with pytest.raises(ImportError):
                provider.fetch_chain("NVDA")


# ---------------------------------------------------------------------------
# Registry selects correct provider
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_no_api_key_selects_yfinance_ohlcv(self):
        from app.providers.registry import build_ohlcv_provider
        from gamma_mind.config import settings

        original = settings.polygon_api_key
        settings.polygon_api_key = ""
        try:
            provider = build_ohlcv_provider()
            assert isinstance(provider, YFinanceOHLCVProvider)
        finally:
            settings.polygon_api_key = original

    def test_no_api_key_selects_yfinance_options(self):
        from app.providers.registry import build_options_provider
        from gamma_mind.config import settings

        orig_poly = settings.polygon_api_key
        orig_databento = settings.databento_api_key
        settings.polygon_api_key = ""
        settings.databento_api_key = ""
        try:
            provider = build_options_provider()
            assert isinstance(provider, YFinanceOptionsProvider)
        finally:
            settings.polygon_api_key = orig_poly
            settings.databento_api_key = orig_databento

    def test_polygon_key_selects_polygon_provider(self):
        from app.providers.registry import build_ohlcv_provider
        from gamma_mind.config import settings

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


class TestOptionsChainFetcherCompatibility:
    def test_fetch_falls_back_to_yfinance_when_paid_providers_are_unset(self):
        from gamma_mind.config import settings
        from gamma_mind.market_data.options_chain import OptionsChainFetcher

        original_polygon = settings.polygon_api_key
        original_databento = settings.databento_api_key
        settings.polygon_api_key = ""
        settings.databento_api_key = ""
        try:
            with patch(
                "gamma_mind.market_data.options_chain._fetch_yfinance",
                return_value=make_chain(),
            ) as fetch_yfinance:
                chain = OptionsChainFetcher("NVDA").fetch()
        finally:
            settings.polygon_api_key = original_polygon
            settings.databento_api_key = original_databento

        fetch_yfinance.assert_called_once_with("NVDA", max_expirations=4)
        assert isinstance(chain, OptionsChain)
