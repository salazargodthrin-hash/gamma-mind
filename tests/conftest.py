"""Shared pytest fixtures and helpers."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from nvda_agent.schemas import (
    Bias,
    GammaExposure,
    MarketRegime,
    MaxPainResult,
    OHLCVBar,
    OptionContract,
    OptionType,
    OptionsChain,
    TechnicalSignals,
)


# ---------------------------------------------------------------------------
# OHLCV bar builders
# ---------------------------------------------------------------------------


def make_bar(
    ts: datetime,
    close: float,
    open_: float | None = None,
    high: float | None = None,
    low: float | None = None,
    volume: float = 1_000_000,
) -> OHLCVBar:
    c = close
    return OHLCVBar(
        ts=ts,
        open=open_ if open_ is not None else c * 0.999,
        high=high if high is not None else c * 1.005,
        low=low if low is not None else c * 0.995,
        close=c,
        volume=volume,
    )


def make_daily_bars(
    n: int = 252,
    start_price: float = 100.0,
    drift: float = 0.0005,
) -> list[OHLCVBar]:
    """Generate synthetic daily bars with a slight upward drift."""
    import numpy as np

    rng = np.random.default_rng(42)
    bars: list[OHLCVBar] = []
    price = start_price
    base_date = datetime(2023, 1, 2, 16, 0, tzinfo=timezone.utc)
    from datetime import timedelta

    for i in range(n):
        ret = drift + rng.normal(0, 0.015)
        price = price * (1 + ret)
        ts = base_date + timedelta(days=i)
        bars.append(make_bar(ts, round(price, 2)))

    return bars


# ---------------------------------------------------------------------------
# Options chain builder
# ---------------------------------------------------------------------------


_FUTURE_EXPIRY = date(2027, 12, 17)  # Always-future expiration for tests


def make_option(
    strike: float,
    option_type: OptionType,
    expiration: date | None = None,
    underlying: float = 100.0,
    iv: float = 0.40,
    oi: int = 1000,
    volume: int = 200,
) -> OptionContract:
    exp = expiration if expiration is not None else _FUTURE_EXPIRY
    return OptionContract(
        strike=strike,
        expiration=exp,
        option_type=option_type,
        bid=max(0.01, abs(underlying - strike) * 0.5),
        ask=max(0.02, abs(underlying - strike) * 0.5 + 0.10),
        last=max(0.01, abs(underlying - strike) * 0.5 + 0.05),
        volume=volume,
        open_interest=oi,
        iv=iv,
        underlying_price=underlying,
    )


def make_chain(
    underlying: float = 100.0,
    expiration: date | None = None,
    strikes: list[float] | None = None,
) -> OptionsChain:
    exp = expiration or _FUTURE_EXPIRY
    stk = strikes or [85, 90, 95, 100, 105, 110, 115]
    contracts: list[OptionContract] = []
    for s in stk:
        for ot in (OptionType.CALL, OptionType.PUT):
            contracts.append(make_option(s, ot, exp, underlying=underlying))
    return OptionsChain(
        symbol="NVDA",
        as_of=datetime.now(tz=timezone.utc),
        underlying_price=underlying,
        contracts=contracts,
        expirations=[exp],
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def daily_bars() -> list[OHLCVBar]:
    return make_daily_bars(n=252, start_price=100.0)


@pytest.fixture
def short_daily_bars() -> list[OHLCVBar]:
    return make_daily_bars(n=60, start_price=100.0)


@pytest.fixture
def options_chain() -> OptionsChain:
    return make_chain(underlying=100.0)


@pytest.fixture
def market_regime() -> MarketRegime:
    return MarketRegime(
        as_of=datetime.now(tz=timezone.utc),
        qqq_trend="uptrend",
        soxx_trend="uptrend",
        vix_level=18.0,
        vix_regime="normal",
        rate_regime="stable",
        regime_score=0.5,
    )


@pytest.fixture
def technical_signals(daily_bars) -> TechnicalSignals:
    from nvda_agent.technical.indicators import compute_signals

    return compute_signals(daily_bars)
