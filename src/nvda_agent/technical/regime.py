"""Market regime classification.

Inputs:
    QQQ  bars  → broad tech / growth trend
    SOXX bars  → semiconductor sector trend (NVDA's primary sector)
    ^VIX bars  → implied volatility / fear gauge

Output: MarketRegime with regime_score in [-1, +1].
    +1 = full risk-on  (uptrend + low VIX)
    -1 = full risk-off (downtrend + high VIX)
"""

from __future__ import annotations

import logging
from datetime import timezone

from nvda_agent.schemas import MarketRegime, OHLCVBar
from nvda_agent.technical.indicators import ema, _series

logger = logging.getLogger(__name__)

# VIX regime thresholds
_VIX_LEVELS = [
    (15.0, "low"),
    (25.0, "normal"),
    (35.0, "elevated"),
    (float("inf"), "high"),
]

# Score tables
_TREND_SCORE = {"uptrend": 1.0, "sideways": 0.0, "downtrend": -1.0}
_VIX_SCORE = {"low": 1.0, "normal": 0.5, "elevated": -0.5, "high": -1.0}


def _classify_trend(bars: list[OHLCVBar]) -> str:
    """Classify trend using EMA-50 / EMA-200 alignment."""
    if len(bars) < 50:
        return "sideways"

    closes = _series([b.close for b in bars])
    e50 = ema(closes, 50)
    e200 = ema(closes, 200) if len(bars) >= 200 else ema(closes, 50)

    c = float(closes.iloc[-1])
    s50 = float(e50.iloc[-1])
    s200 = float(e200.iloc[-1])

    if c > s50 and s50 > s200:
        return "uptrend"
    if c < s50 and s50 < s200:
        return "downtrend"
    return "sideways"


def _vix_regime(vix_level: float) -> str:
    for threshold, label in _VIX_LEVELS:
        if vix_level < threshold:
            return label
    return "high"


def classify_regime(
    qqq_bars: list[OHLCVBar],
    soxx_bars: list[OHLCVBar],
    vix_bars: list[OHLCVBar],
) -> MarketRegime:
    """Classify the current market regime from context symbol bars.

    Args:
        qqq_bars:   Daily OHLCV bars for QQQ.
        soxx_bars:  Daily OHLCV bars for SOXX.
        vix_bars:   Daily OHLCV bars for ^VIX.

    Returns:
        MarketRegime with regime_score in [-1, +1].
    """
    qqq_trend = _classify_trend(qqq_bars) if qqq_bars else "sideways"
    soxx_trend = _classify_trend(soxx_bars) if soxx_bars else "sideways"

    # Current VIX level from last bar
    vix_level = float(vix_bars[-1].close) if vix_bars else 20.0
    vix_r = _vix_regime(vix_level)

    # Composite score: equal weight to QQQ trend, SOXX trend, VIX
    qqq_s = _TREND_SCORE[qqq_trend]
    soxx_s = _TREND_SCORE[soxx_trend]
    vix_s = _VIX_SCORE[vix_r]
    regime_score = round((qqq_s + soxx_s + vix_s) / 3.0, 3)

    # Approximate rate regime from VIX slope (simplified heuristic)
    rate_regime: str | None = None
    if len(vix_bars) >= 20:
        closes = _series([b.close for b in vix_bars])
        e20 = ema(closes, 20)
        if float(closes.iloc[-1]) > float(e20.iloc[-1]) * 1.05:
            rate_regime = "rising"   # VIX rising often correlates with rate stress
        elif float(closes.iloc[-1]) < float(e20.iloc[-1]) * 0.95:
            rate_regime = "falling"
        else:
            rate_regime = "stable"

    # Reference timestamp from latest bar across all inputs
    all_bars = (qqq_bars or []) + (vix_bars or [])
    as_of = max(b.ts for b in all_bars) if all_bars else __import__("datetime").datetime.now(
        tz=timezone.utc
    )
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=timezone.utc)

    logger.info(
        "Market regime: QQQ=%s  SOXX=%s  VIX=%.1f(%s)  score=%.3f",
        qqq_trend,
        soxx_trend,
        vix_level,
        vix_r,
        regime_score,
    )

    return MarketRegime(
        as_of=as_of,
        qqq_trend=qqq_trend,
        soxx_trend=soxx_trend,
        vix_level=vix_level,
        vix_regime=vix_r,
        rate_regime=rate_regime,
        regime_score=regime_score,
    )
