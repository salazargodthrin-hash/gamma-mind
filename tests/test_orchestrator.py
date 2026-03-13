"""Tests for AnalysisOrchestrator."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest

from app.orchestrator import AnalysisOrchestrator
from app.providers.base import DataUnavailableError
from nvda_agent.schemas import AgentReport, ForecastResult, OHLCVBar, OptionsChain, Timeframe
from tests.conftest import make_chain, make_daily_bars


# ---------------------------------------------------------------------------
# Fake providers for deterministic tests
# ---------------------------------------------------------------------------


class _FakeOHLCVProvider:
    def __init__(self, n_bars: int = 252):
        self._bars = make_daily_bars(n=n_bars, start_price=130.0)

    def fetch_bars(self, symbol, timeframe, lookback_days=252):
        return self._bars

    def fetch_context(self, symbols, lookback_days=252):
        return {sym: self._bars for sym in symbols}


class _FakeOptionsProvider:
    def __init__(self, fail: bool = False):
        self._fail = fail

    def fetch_chain(self, symbol, expiration=None, max_expirations=4):
        if self._fail:
            raise DataUnavailableError("Simulated options fetch failure")
        return make_chain(underlying=130.0)


class _FakeRateProvider:
    def get_rate(self) -> float:
        return 0.053


# ---------------------------------------------------------------------------
# Orchestrator: run_analysis
# ---------------------------------------------------------------------------


class TestRunAnalysis:
    def _make_orch(self, options_fail: bool = False) -> AnalysisOrchestrator:
        return AnalysisOrchestrator(
            ohlcv_provider=_FakeOHLCVProvider(),
            options_provider=_FakeOptionsProvider(fail=options_fail),
            rate_provider=_FakeRateProvider(),
        )

    def test_returns_agent_report(self):
        report = self._make_orch().run_analysis("NVDA", horizon_days=10)
        assert isinstance(report, AgentReport)
        assert report.symbol == "NVDA"

    def test_report_has_forecast(self):
        report = self._make_orch().run_analysis("NVDA", horizon_days=10)
        assert report.forecast is not None
        assert report.forecast.current_price > 0

    def test_report_has_strategies(self):
        report = self._make_orch().run_analysis("NVDA", horizon_days=10)
        assert isinstance(report.strategies, list)

    def test_report_has_technical_signals(self):
        report = self._make_orch().run_analysis("NVDA", horizon_days=10)
        assert report.technical_signals is not None
        assert report.technical_signals.rsi_14 is not None

    def test_report_has_market_regime(self):
        report = self._make_orch().run_analysis("NVDA", horizon_days=10)
        assert report.market_regime is not None
        assert report.market_regime.qqq_trend in ("uptrend", "downtrend", "sideways")

    def test_options_failure_still_produces_report(self):
        """Options pipeline failure should NOT abort the analysis."""
        report = self._make_orch(options_fail=True).run_analysis("NVDA", horizon_days=10)
        assert isinstance(report, AgentReport)
        assert report.gamma_exposure is None
        assert report.max_pain is None

    def test_no_options_flag_skips_options(self):
        report = self._make_orch().run_analysis("NVDA", include_options=False)
        assert report.gamma_exposure is None
        assert report.max_pain is None

    def test_composite_score_in_range(self):
        report = self._make_orch().run_analysis("NVDA")
        assert -1.0 <= report.forecast.composite_score <= 1.0

    def test_friday_range_is_ordered(self):
        report = self._make_orch().run_analysis("NVDA")
        f = report.forecast
        assert f.friday_range_low_2s <= f.friday_range_low
        assert f.friday_range_low <= f.target_friday_close
        assert f.target_friday_close <= f.friday_range_high
        assert f.friday_range_high <= f.friday_range_high_2s

    def test_data_sources_populated(self):
        report = self._make_orch().run_analysis("NVDA")
        assert len(report.data_sources) > 0

    def test_different_horizons_produce_same_structure(self):
        orch = self._make_orch()
        for days in [5, 10, 14]:
            report = orch.run_analysis("NVDA", horizon_days=days)
            assert isinstance(report, AgentReport)


# ---------------------------------------------------------------------------
# Orchestrator: run_weekly_close_forecast
# ---------------------------------------------------------------------------


class TestRunWeeklyCloseForecast:
    def _make_orch(self) -> AnalysisOrchestrator:
        return AnalysisOrchestrator(
            ohlcv_provider=_FakeOHLCVProvider(n_bars=90),
            options_provider=_FakeOptionsProvider(),
            rate_provider=_FakeRateProvider(),
        )

    def test_returns_forecast_result(self):
        forecast = self._make_orch().run_weekly_close_forecast("NVDA")
        assert isinstance(forecast, ForecastResult)

    def test_symbol_matches(self):
        forecast = self._make_orch().run_weekly_close_forecast("NVDA")
        assert forecast.symbol == "NVDA"

    def test_range_bands_ordered(self):
        f = self._make_orch().run_weekly_close_forecast("NVDA")
        assert f.friday_range_low_2s <= f.friday_range_low <= f.target_friday_close
        assert f.target_friday_close <= f.friday_range_high <= f.friday_range_high_2s


# ---------------------------------------------------------------------------
# Dependency injection
# ---------------------------------------------------------------------------


class TestDependencyInjection:
    def test_custom_provider_is_used(self):
        """Verify that the orchestrator uses injected providers, not defaults."""
        call_log: list[str] = []

        class TrackingOHLCVProvider:
            def fetch_bars(self, symbol, timeframe, lookback_days=252):
                call_log.append(f"fetch_bars:{symbol}")
                return make_daily_bars(n=60, start_price=130.0)

            def fetch_context(self, symbols, lookback_days=252):
                call_log.append("fetch_context")
                return {s: make_daily_bars(n=60) for s in symbols}

        orch = AnalysisOrchestrator(
            ohlcv_provider=TrackingOHLCVProvider(),
            options_provider=_FakeOptionsProvider(),
            rate_provider=_FakeRateProvider(),
        )
        orch.run_analysis("NVDA", include_options=False)
        assert any("fetch_bars:NVDA" in c for c in call_log)
