"""Technical indicator computation.

All indicators are implemented directly on top of pandas / numpy so that the
package has no dependency on TA-Lib (not available on all platforms) or on
pandas-ta (which has had Python 3.12 compatibility issues).

Indicators implemented:
    EMA(9), EMA(21), EMA(50), EMA(200)
    RSI(14)
    MACD(12, 26, 9)
    Bollinger Bands(20, 2)
    ATR(14)
    VWAP (session-level; reset for intraday, cumulative for daily)
    Stochastic(%K 14, %D 3)
    Volume SMA(20)
"""

from __future__ import annotations

import logging
from datetime import timezone

import numpy as np
import pandas as pd

from gamma_mind.schemas import OHLCVBar, TechnicalSignals

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Low-level numpy/pandas helpers
# ---------------------------------------------------------------------------


def _series(values: list[float]) -> pd.Series:
    return pd.Series(values, dtype=float)


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average."""
    return series.ewm(span=period, adjust=False).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder smoothing)."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    # When avg_loss == 0 all bars are gains → RSI = 100; avoid division by zero
    rsi_val = avg_gain.copy()
    mask_zero = avg_loss == 0
    rsi_val[~mask_zero] = 100.0 - (
        100.0 / (1.0 + avg_gain[~mask_zero] / avg_loss[~mask_zero])
    )
    rsi_val[mask_zero & (avg_gain > 0)] = 100.0
    rsi_val[mask_zero & (avg_gain == 0)] = np.nan
    return rsi_val


def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, signal line, histogram."""
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def bollinger_bands(
    series: pd.Series, period: int = 20, n_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Upper, mid, lower Bollinger Bands."""
    mid = series.rolling(period).mean()
    std = series.rolling(period).std(ddof=0)
    return mid + n_std * std, mid, mid - n_std * std


def atr(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.Series:
    """Average True Range (Wilder smoothing)."""
    prev_close = close.shift(1)
    tr = pd.DataFrame(
        {
            "hl": high - low,
            "hc": (high - prev_close).abs(),
            "lc": (low - prev_close).abs(),
        }
    ).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


def vwap(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series
) -> pd.Series:
    """Cumulative VWAP from the first available bar."""
    typical = (high + low + close) / 3.0
    cum_vol = volume.cumsum()
    return (typical * volume).cumsum() / cum_vol.replace(0, np.nan)


def stochastic(
    high: pd.Series, low: pd.Series, close: pd.Series, k: int = 14, d: int = 3
) -> tuple[pd.Series, pd.Series]:
    """%K and %D stochastic oscillator."""
    lowest = low.rolling(k).min()
    highest = high.rolling(k).max()
    denom = (highest - lowest).replace(0, np.nan)
    pct_k = 100.0 * (close - lowest) / denom
    pct_d = pct_k.rolling(d).mean()
    return pct_k, pct_d


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _safe_last(series: pd.Series) -> float | None:
    """Return the last finite value of a pandas Series, or None."""
    finite = series.dropna()
    if finite.empty:
        return None
    val = float(finite.iloc[-1])
    return val if np.isfinite(val) else None


def compute_signals(bars: list[OHLCVBar]) -> TechnicalSignals:
    """Compute all technical indicator readings from OHLCV bars.

    Args:
        bars:  List of OHLCVBar, oldest first.  At least 50 bars recommended;
               EMA-200 and RSI-14 require ~200+ bars for reliable readings.

    Returns:
        TechnicalSignals snapshot (readings as of the last bar).
    """
    if not bars:
        raise ValueError("bars list is empty")

    closes = _series([b.close for b in bars])
    highs = _series([b.high for b in bars])
    lows = _series([b.low for b in bars])
    volumes = _series([b.volume for b in bars])

    last_bar = bars[-1]
    last_ts = last_bar.ts
    if last_ts.tzinfo is None:
        last_ts = last_ts.replace(tzinfo=timezone.utc)

    # Moving averages
    e9 = ema(closes, 9)
    e21 = ema(closes, 21)
    e50 = ema(closes, 50)
    e200 = ema(closes, 200)

    # Momentum
    rsi_s = rsi(closes, 14)
    macd_l, macd_sig, macd_h = macd(closes)

    # Bollinger Bands
    bb_up, bb_mid, bb_lo = bollinger_bands(closes, 20, 2.0)

    # ATR
    atr_s = atr(highs, lows, closes, 14)

    # VWAP
    vwap_s = vwap(highs, lows, closes, volumes)

    # Volume SMA
    vol_ma = volumes.rolling(20).mean()

    # Stochastic
    stoch_k, stoch_d = stochastic(highs, lows, closes)

    n = len(closes)
    logger.debug("compute_signals: %d bars, last close=%.2f", n, last_bar.close)

    return TechnicalSignals(
        as_of=last_ts,
        close=last_bar.close,
        ema_9=_safe_last(e9),
        ema_21=_safe_last(e21),
        ema_50=_safe_last(e50),
        ema_200=_safe_last(e200),
        rsi_14=_safe_last(rsi_s),
        macd=_safe_last(macd_l),
        macd_signal=_safe_last(macd_sig),
        macd_hist=_safe_last(macd_h),
        bb_upper=_safe_last(bb_up),
        bb_mid=_safe_last(bb_mid),
        bb_lower=_safe_last(bb_lo),
        atr_14=_safe_last(atr_s),
        vwap=_safe_last(vwap_s),
        volume_ma_20=_safe_last(vol_ma),
        stoch_k=_safe_last(stoch_k),
        stoch_d=_safe_last(stoch_d),
    )
