"""Tests for the backtest engine (unit level, no network calls)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from nvda_agent.backtest.engine import (
    _actual_bias,
    _bars_up_to,
    _find_close_on,
    _friday_of_week,
    _generate_mondays,
    _monday_of_week,
    _simulate_week,
)
from nvda_agent.schemas import Bias, OHLCVBar
from tests.conftest import make_bar, make_daily_bars


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_monday_of_week(self):
        # 2024-01-03 is a Wednesday → Monday = 2024-01-01
        d = date(2024, 1, 3)
        assert _monday_of_week(d) == date(2024, 1, 1)

    def test_monday_of_week_already_monday(self):
        d = date(2024, 1, 8)  # Monday
        assert _monday_of_week(d) == d

    def test_friday_of_week(self):
        monday = date(2024, 1, 8)
        assert _friday_of_week(monday) == date(2024, 1, 12)

    def test_generate_mondays(self):
        start = date(2024, 1, 1)
        end = date(2024, 1, 31)
        mondays = _generate_mondays(start, end)
        assert all(d.weekday() == 0 for d in mondays)
        assert len(mondays) > 0

    def test_bars_up_to(self):
        bars = make_daily_bars(n=30)
        cutoff = bars[14].ts.date()
        sliced = _bars_up_to(bars, cutoff)
        assert all(b.ts.date() <= cutoff for b in sliced)
        assert len(sliced) <= 15

    def test_find_close_on_exact(self):
        bars = make_daily_bars(n=10)
        target = bars[5].ts.date()
        close = _find_close_on(bars, target)
        assert close == bars[5].close

    def test_find_close_on_missing_returns_prior(self):
        bars = make_daily_bars(n=20)
        # Request a date after the last bar → should return last close
        future = bars[-1].ts.date() + timedelta(days=3)
        close = _find_close_on(bars, future)
        assert close == bars[-1].close

    def test_find_close_on_empty_returns_none(self):
        assert _find_close_on([], date.today()) is None


class TestActualBias:
    @pytest.mark.parametrize(
        "ret, expected",
        [
            (0.02, Bias.BULLISH),
            (-0.02, Bias.BEARISH),
            (0.001, Bias.NEUTRAL),
            (-0.001, Bias.NEUTRAL),
        ],
    )
    def test_classification(self, ret, expected):
        assert _actual_bias(ret) == expected


# ---------------------------------------------------------------------------
# _simulate_week (unit test with synthetic data, no network)
# ---------------------------------------------------------------------------


class TestSimulateWeek:
    def _synthetic_context(self, n: int = 252) -> dict[str, list[OHLCVBar]]:
        bars = make_daily_bars(n=n, start_price=400.0)
        return {"QQQ": bars, "SOXX": bars, "^VIX": [
            make_bar(b.ts, close=18.0) for b in bars
        ]}

    def test_simulate_week_returns_result(self):
        bars = make_daily_bars(n=252, start_price=100.0)
        context = self._synthetic_context()

        # Use a Monday well within the data range
        monday = bars[100].ts.date()
        # Make sure it's actually a Monday
        monday = monday - timedelta(days=monday.weekday())

        result = _simulate_week(monday, bars, context, min_bars=50)
        # May be None if week is at edge of data; just ensure no exception
        if result is not None:
            assert result.week_start == monday
            assert result.friday_close_error >= 0
            assert isinstance(result.bias_correct, bool)

    def test_simulate_week_returns_none_insufficient_bars(self):
        bars = make_daily_bars(n=10)
        monday = bars[5].ts.date() - timedelta(days=bars[5].ts.date().weekday())
        result = _simulate_week(monday, bars, {}, min_bars=50)
        assert result is None

    def test_backtest_week_pct_error_non_negative(self):
        bars = make_daily_bars(n=252, start_price=100.0)
        context = self._synthetic_context()

        monday = bars[120].ts.date()
        monday -= timedelta(days=monday.weekday())  # ensure Monday

        result = _simulate_week(monday, bars, context, min_bars=50)
        if result is not None:
            assert result.friday_close_pct_error >= 0
