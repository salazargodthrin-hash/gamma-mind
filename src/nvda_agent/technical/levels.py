"""Support and resistance level detection.

Methods:
    1. Classic daily pivot points (P, R1/S1, R2/S2, R3/S3)
    2. Rolling-window local extrema (scipy.signal.find_peaks)
    3. Volume-weighted price clusters (simplified VPOC)

All methods return PriceLevel objects with a strength score in [0, 1].
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Optional

import numpy as np
from scipy.signal import find_peaks  # type: ignore[import-untyped]

from nvda_agent.schemas import OHLCVBar, PriceLevel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pivot points
# ---------------------------------------------------------------------------


def _pivot_points(bar: OHLCVBar) -> list[PriceLevel]:
    """Classic floor-trader pivot points from the previous day's bar."""
    H, L, C = bar.high, bar.low, bar.close
    P = (H + L + C) / 3.0

    levels: list[PriceLevel] = [
        PriceLevel(price=P, level_type="resistance", strength=0.6, description="Pivot (P)"),
        PriceLevel(
            price=2 * P - L, level_type="resistance", strength=0.5, description="R1"
        ),
        PriceLevel(price=P + (H - L), level_type="resistance", strength=0.4, description="R2"),
        PriceLevel(
            price=2 * P - H, level_type="support", strength=0.5, description="S1"
        ),
        PriceLevel(price=P - (H - L), level_type="support", strength=0.4, description="S2"),
    ]
    return levels


# ---------------------------------------------------------------------------
# Rolling-window local extrema
# ---------------------------------------------------------------------------


def _local_extrema(
    bars: list[OHLCVBar], window: int = 5
) -> list[PriceLevel]:
    """Identify swing highs and swing lows using scipy.signal.find_peaks."""
    closes = np.array([b.close for b in bars])
    highs = np.array([b.high for b in bars])
    lows = np.array([b.low for b in bars])
    n = len(closes)
    if n < window * 2 + 1:
        return []

    # Resistance: local maxima in highs
    peaks, _ = find_peaks(highs, distance=window)
    # Support: local minima in lows (invert to find troughs)
    troughs, _ = find_peaks(-lows, distance=window)

    current_price = closes[-1]
    levels: list[PriceLevel] = []

    for idx in peaks:
        price = float(highs[idx])
        # Higher recency → higher strength
        recency = (idx + 1) / n
        strength = 0.3 + 0.4 * recency
        levels.append(
            PriceLevel(
                price=price,
                level_type="resistance",
                strength=round(strength, 2),
                description=f"Swing high ({bars[idx].ts.date()})",
            )
        )

    for idx in troughs:
        price = float(lows[idx])
        recency = (idx + 1) / n
        strength = 0.3 + 0.4 * recency
        levels.append(
            PriceLevel(
                price=price,
                level_type="support",
                strength=round(strength, 2),
                description=f"Swing low ({bars[idx].ts.date()})",
            )
        )

    return levels


# ---------------------------------------------------------------------------
# Volume-weighted price clusters (simplified VPOC)
# ---------------------------------------------------------------------------


def _vpoc(
    bars: list[OHLCVBar],
    bins: int = 40,
) -> list[PriceLevel]:
    """Find high-volume price nodes (simplified Volume Profile)."""
    if len(bars) < 10:
        return []

    prices = np.array([b.close for b in bars])
    volumes = np.array([b.volume for b in bars])

    p_min, p_max = prices.min(), prices.max()
    if p_max <= p_min:
        return []

    bin_edges = np.linspace(p_min, p_max, bins + 1)
    bin_width = (p_max - p_min) / bins

    vol_by_bin: dict[int, float] = defaultdict(float)
    for p, v in zip(prices, volumes):
        idx = int((p - p_min) / bin_width)
        idx = min(idx, bins - 1)
        vol_by_bin[idx] += v

    total_vol = sum(vol_by_bin.values())
    if total_vol == 0:
        return []

    # Top 3 volume nodes become support/resistance levels
    top_bins = sorted(vol_by_bin.items(), key=lambda x: x[1], reverse=True)[:3]
    current = prices[-1]
    levels: list[PriceLevel] = []

    for bin_idx, vol in top_bins:
        price = p_min + (bin_idx + 0.5) * bin_width
        strength = round(vol / total_vol * 5, 2)  # scale; can exceed 1, clamp below
        strength = min(strength, 0.9)
        level_type = "support" if price <= current else "resistance"
        levels.append(
            PriceLevel(
                price=round(price, 2),
                level_type=level_type,
                strength=strength,
                description=f"High-volume node ({vol/1e6:.1f}M shares)",
            )
        )

    return levels


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------


def _merge_nearby(
    levels: list[PriceLevel], tolerance_pct: float = 0.005
) -> list[PriceLevel]:
    """Merge levels that are within tolerance_pct of each other, keeping strongest."""
    if not levels:
        return []

    sorted_levels = sorted(levels, key=lambda l: l.price)
    merged: list[PriceLevel] = [sorted_levels[0]]

    for lvl in sorted_levels[1:]:
        prev = merged[-1]
        if abs(lvl.price - prev.price) / prev.price <= tolerance_pct:
            # Keep the stronger one
            if lvl.strength > prev.strength:
                merged[-1] = lvl
        else:
            merged.append(lvl)

    return merged


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def find_levels(
    bars: list[OHLCVBar],
    pivot_bar: Optional[OHLCVBar] = None,
    swing_window: int = 5,
) -> list[PriceLevel]:
    """Identify key support and resistance levels from OHLCV bars.

    Combines three methods:
        1. Classic pivot points (from the most recent complete bar or pivot_bar)
        2. Swing-high / swing-low local extrema
        3. High-volume price nodes (simplified VPOC)

    Args:
        bars:         List of OHLCVBar, oldest first.
        pivot_bar:    Bar to use for pivot-point calculation; defaults to the
                      second-to-last bar (i.e. the last fully closed bar).
        swing_window: Minimum distance between extrema in bars.

    Returns:
        Merged, de-duplicated list of PriceLevel, sorted by price ascending.
    """
    if len(bars) < 3:
        return []

    all_levels: list[PriceLevel] = []

    # 1. Pivot points
    pb = pivot_bar or bars[-2]
    all_levels.extend(_pivot_points(pb))

    # 2. Local extrema
    all_levels.extend(_local_extrema(bars, window=swing_window))

    # 3. VPOC
    all_levels.extend(_vpoc(bars))

    merged = _merge_nearby(all_levels)
    merged.sort(key=lambda l: l.price)

    logger.debug("find_levels: %d raw → %d after merge", len(all_levels), len(merged))
    return merged
