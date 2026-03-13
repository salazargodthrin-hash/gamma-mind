"""Tool dispatch layer for specialist agents.

ToolRunner holds references to data providers and dispatches tool_name → function.
Results are returned as JSON strings for the LLM to consume.

Caches OHLCV and options chain fetches per session to avoid duplicate network calls.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, Optional

from nvda_agent.schemas import OHLCVBar, OptionsChain, Timeframe

if TYPE_CHECKING:
    from app.providers.base import OHLCVProvider, OptionsProvider, RateProvider

logger = logging.getLogger(__name__)

# Symbols used for macro context
_CONTEXT_SYMBOLS = ["QQQ", "SOXX", "^VIX"]


class ToolRunner:
    """Dispatches tool calls from specialist agents to computation modules.

    Per-session caching ensures each (symbol, lookback_days) pair is fetched
    at most once, even when multiple tools need the same underlying data.
    """

    def __init__(
        self,
        ohlcv_provider: OHLCVProvider,
        options_provider: OptionsProvider,
        rate_provider: RateProvider,
    ) -> None:
        self._ohlcv = ohlcv_provider
        self._options = options_provider
        self._rate = rate_provider

        # Caches
        self._ohlcv_cache: dict[tuple[str, int], list[OHLCVBar]] = {}
        self._chain_cache: dict[str, OptionsChain] = {}
        self._context_cache: dict[int, dict[str, list[OHLCVBar]]] = {}
        self._rate_cache: Optional[float] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, tool_name: str, tool_input: dict) -> str:
        """Execute *tool_name* with *tool_input* and return a JSON string."""
        try:
            result = self._dispatch(tool_name, tool_input)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Tool %s failed: %s", tool_name, exc)
            result = {"error": str(exc), "tool": tool_name}
        return json.dumps(result, default=str)

    def get_cached_chain(self, symbol: str) -> Optional[OptionsChain]:
        """Return the cached options chain for *symbol*, or None if not fetched."""
        return self._chain_cache.get(symbol)

    def get_cached_bars(self, symbol: str, lookback_days: int) -> Optional[list[OHLCVBar]]:
        """Return the cached OHLCV bars, or None if not fetched."""
        return self._ohlcv_cache.get((symbol, lookback_days))

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def _dispatch(self, tool_name: str, tool_input: dict) -> dict:
        _dispatch_map = {
            "fetch_ohlcv": self._fetch_ohlcv,
            "compute_technical_indicators": self._compute_technical,
            "find_price_levels": self._find_levels,
            "fetch_options_chain": self._fetch_options_chain,
            "compute_max_pain": self._compute_max_pain,
            "compute_gex": self._compute_gex,
            "compute_walls": self._compute_walls,
            "compute_oi_skew": self._compute_oi_skew,
            "get_atm_iv": self._get_atm_iv,
            "fetch_market_context": self._fetch_market_context,
            "classify_market_regime": self._classify_regime,
        }
        if tool_name not in _dispatch_map:
            return {"error": f"Unknown tool: {tool_name}"}
        return _dispatch_map[tool_name](tool_input)

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _get_ohlcv(self, symbol: str, lookback_days: int) -> list[OHLCVBar]:
        key = (symbol, lookback_days)
        if key not in self._ohlcv_cache:
            self._ohlcv_cache[key] = self._ohlcv.fetch_bars(
                symbol, Timeframe.DAILY, lookback_days
            )
        return self._ohlcv_cache[key]

    def _get_chain(self, symbol: str) -> OptionsChain:
        if symbol not in self._chain_cache:
            self._chain_cache[symbol] = self._options.fetch_chain(symbol)
        return self._chain_cache[symbol]

    def _get_context(self, lookback_days: int) -> dict[str, list[OHLCVBar]]:
        if lookback_days not in self._context_cache:
            self._context_cache[lookback_days] = self._ohlcv.fetch_context(
                _CONTEXT_SYMBOLS, lookback_days
            )
        return self._context_cache[lookback_days]

    def _get_rate(self) -> float:
        if self._rate_cache is None:
            self._rate_cache = self._rate.get_rate()
        return self._rate_cache

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    def _fetch_ohlcv(self, inp: dict) -> dict:
        symbol = inp["symbol"]
        lookback_days = int(inp.get("lookback_days", 90))
        bars = self._get_ohlcv(symbol, lookback_days)

        recent = bars[-20:] if len(bars) > 20 else bars
        return {
            "symbol": symbol,
            "bar_count": len(bars),
            "current_price": bars[-1].close if bars else None,
            "period_high": max(b.high for b in bars) if bars else None,
            "period_low": min(b.low for b in bars) if bars else None,
            "recent_bars": [
                {
                    "date": b.ts.date().isoformat(),
                    "open": b.open,
                    "high": b.high,
                    "low": b.low,
                    "close": b.close,
                    "volume": int(b.volume),
                }
                for b in recent
            ],
        }

    def _compute_technical(self, inp: dict) -> dict:
        symbol = inp["symbol"]
        lookback_days = int(inp.get("lookback_days", 90))
        bars = self._get_ohlcv(symbol, lookback_days)

        from nvda_agent.technical import compute_signals

        signals = compute_signals(bars)
        return signals.model_dump(mode="json")

    def _find_levels(self, inp: dict) -> dict:
        symbol = inp["symbol"]
        lookback_days = int(inp.get("lookback_days", 90))
        bars = self._get_ohlcv(symbol, lookback_days)

        from nvda_agent.technical import find_levels

        levels = find_levels(bars)
        return {
            "levels": [
                {
                    "price": lvl.price,
                    "type": lvl.level_type,
                    "strength": lvl.strength,
                    "description": lvl.description,
                }
                for lvl in levels
            ]
        }

    def _fetch_options_chain(self, inp: dict) -> dict:
        symbol = inp["symbol"]
        chain = self._get_chain(symbol)

        exps = [str(e) for e in chain.expirations[:4]]
        exp = chain.nearest_expiration()
        calls_near = sorted(chain.calls(exp), key=lambda c: c.strike) if exp else []
        puts_near = sorted(chain.puts(exp), key=lambda c: c.strike) if exp else []

        return {
            "symbol": symbol,
            "underlying_price": chain.underlying_price,
            "expirations": exps,
            "nearest_expiration": str(exp) if exp else None,
            "total_contracts": len(chain.contracts),
            "near_expiry_calls": [
                {
                    "strike": c.strike,
                    "volume": c.volume,
                    "open_interest": c.open_interest,
                    "iv": c.iv,
                    "bid": c.bid,
                    "ask": c.ask,
                }
                for c in calls_near[:10]
            ],
            "near_expiry_puts": [
                {
                    "strike": c.strike,
                    "volume": c.volume,
                    "open_interest": c.open_interest,
                    "iv": c.iv,
                    "bid": c.bid,
                    "ask": c.ask,
                }
                for c in puts_near[:10]
            ],
        }

    def _compute_max_pain(self, inp: dict) -> dict:
        symbol = inp["symbol"]
        chain = self._get_chain(symbol)

        from nvda_agent.options_analytics import compute_max_pain, enrich_chain

        rfr = self._get_rate()
        enriched = enrich_chain(chain, risk_free_rate=rfr)
        result = compute_max_pain(enriched)
        if result is None:
            return {"error": "Could not compute max pain — insufficient options data"}
        return {
            "max_pain_strike": result.max_pain_strike,
            "expiration": str(result.expiration),
            "distance_from_spot": round(
                result.max_pain_strike - chain.underlying_price, 2
            ),
            "interpretation": (
                "Bearish pull (spot above max pain)"
                if result.max_pain_strike < chain.underlying_price
                else "Bullish pull (spot below max pain)"
                if result.max_pain_strike > chain.underlying_price
                else "At max pain (neutral)"
            ),
        }

    def _compute_gex(self, inp: dict) -> dict:
        symbol = inp["symbol"]
        chain = self._get_chain(symbol)

        from nvda_agent.options_analytics import compute_gex, enrich_chain

        rfr = self._get_rate()
        enriched = enrich_chain(chain, risk_free_rate=rfr)
        result = compute_gex(enriched)
        if result is None:
            return {"error": "Could not compute GEX — insufficient gamma data"}
        return {
            "net_gex": result.net_gex,
            "total_call_gex": result.total_call_gex,
            "total_put_gex": result.total_put_gex,
            "is_positive_gamma": result.is_positive_gamma,
            "gamma_flip_level": result.gamma_flip_level,
            "gamma_squeeze_risk": result.gamma_squeeze_risk,
            "gamma_availability": result.gamma_availability,
            "gamma_contracts_used": result.gamma_contracts_used,
            "gamma_contracts_total": result.gamma_contracts_total,
            "interpretation": (
                "Positive GEX: dealers long gamma → price pinning / mean-reversion expected"
                if result.is_positive_gamma
                else "Negative GEX: dealers short gamma → amplified directional moves expected"
            ),
        }

    def _compute_walls(self, inp: dict) -> dict:
        symbol = inp["symbol"]
        chain = self._get_chain(symbol)

        from nvda_agent.options_analytics.walls import compute_walls

        result = compute_walls(chain)
        if result is None:
            return {"error": "Could not compute walls — insufficient OI data"}
        return {
            "call_wall_strike": result.call_wall_strike,
            "call_wall_oi": result.call_wall_oi,
            "put_wall_strike": result.put_wall_strike,
            "put_wall_oi": result.put_wall_oi,
            "total_call_oi": result.total_call_oi,
            "total_put_oi": result.total_put_oi,
            "call_put_oi_ratio": result.call_put_oi_ratio,
            "interpretation": result.interpretation,
        }

    def _compute_oi_skew(self, inp: dict) -> dict:
        symbol = inp["symbol"]
        chain = self._get_chain(symbol)

        from nvda_agent.options_analytics.walls import oi_skew

        skew = oi_skew(chain)
        return {
            "oi_skew": skew,
            "interpretation": (
                "Bullish positioning (more call OI than put OI)"
                if skew > 0.1
                else "Bearish positioning (more put OI than call OI)"
                if skew < -0.1
                else "Neutral OI balance"
            ),
        }

    def _get_atm_iv(self, inp: dict) -> dict:
        symbol = inp["symbol"]
        chain = self._get_chain(symbol)

        from nvda_agent.options_analytics.greeks import atm_iv

        iv = atm_iv(chain)
        if iv is None:
            return {"atm_iv": None, "interpretation": "IV unavailable"}
        return {
            "atm_iv": round(iv, 4),
            "atm_iv_pct": f"{iv:.1%}",
            "interpretation": (
                f"Low IV ({iv:.1%}) — debit strategies preferred"
                if iv < 0.30
                else f"High IV ({iv:.1%}) — credit strategies preferred"
                if iv > 0.50
                else f"Normal IV ({iv:.1%})"
            ),
        }

    def _fetch_market_context(self, inp: dict) -> dict:
        symbols = inp.get("symbols", _CONTEXT_SYMBOLS)
        lookback_days = int(inp.get("lookback_days", 60))
        context = self._get_context(lookback_days)

        result: dict = {}
        for sym in symbols:
            bars = context.get(sym, [])
            if bars:
                ret = (
                    (bars[-1].close - bars[0].close) / bars[0].close * 100
                    if len(bars) > 1
                    else 0.0
                )
                result[sym] = {
                    "current": round(bars[-1].close, 2),
                    "period_high": round(max(b.high for b in bars), 2),
                    "period_low": round(min(b.low for b in bars), 2),
                    "return_pct": round(ret, 2),
                }
            else:
                result[sym] = {"error": "no data available"}
        return result

    def _classify_regime(self, inp: dict) -> dict:
        lookback_days = int(inp.get("lookback_days", 60))
        context = self._get_context(lookback_days)

        from nvda_agent.technical import classify_regime

        regime = classify_regime(
            context.get("QQQ", []),
            context.get("SOXX", []),
            context.get("^VIX", []),
        )
        return regime.model_dump(mode="json")
