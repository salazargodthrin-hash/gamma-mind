"""Market data tools — wrap OHLCVProvider, OptionsProvider, RateProvider."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from gamma_mind.multi_agent.tools.base import BaseTool, ToolResult

if TYPE_CHECKING:
    from app.providers.base import OHLCVProvider, OptionsProvider, RateProvider


class FetchOHLCVTool(BaseTool):
    """Fetch OHLCV bars for a symbol."""

    _name = "fetch_ohlcv"
    _description = (
        "Fetch historical OHLCV bars for a symbol. "
        "Returns a list of {date, open, high, low, close, volume} dicts."
    )
    _allowed_agents = frozenset(
        {"MarketDataAgent", "TechnicalAnalysisAgent", "MacroAgent", "ForecastAgent"}
    )

    def __init__(self, provider: "OHLCVProvider") -> None:
        self._provider = provider
        # session-level cache: (symbol, lookback_days) → list[dict]
        self._cache: dict[tuple[str, int], list[dict]] = {}

    def run(self, symbol: str = "NVDA", lookback_days: int = 90, **_: Any) -> ToolResult:
        key = (symbol, lookback_days)
        if key in self._cache:
            return ToolResult(
                tool_name=self.name,
                success=True,
                data=self._cache[key],
                cached=True,
            )

        def _fetch():
            from gamma_mind.schemas import Timeframe

            bars = self._provider.fetch_bars(symbol, lookback_days=lookback_days, timeframe=Timeframe.DAILY)
            as_dicts = [
                {
                    "date": b.ts.date().isoformat() if hasattr(b.ts, "date") else str(b.ts)[:10],
                    "open": b.open,
                    "high": b.high,
                    "low": b.low,
                    "close": b.close,
                    "volume": b.volume,
                }
                for b in bars
            ]
            self._cache[key] = as_dicts
            return as_dicts

        return self._timed(_fetch)


class FetchContextTool(BaseTool):
    """Fetch OHLCV bars for multiple peer/index symbols (macro context)."""

    _name = "fetch_market_context"
    _description = (
        "Fetch recent OHLCV bars for a list of symbols (e.g. SPY, QQQ, SMH). "
        "Returns a dict keyed by symbol."
    )
    _allowed_agents = frozenset({"MarketDataAgent", "MacroAgent", "ForecastAgent"})

    def __init__(self, provider: "OHLCVProvider") -> None:
        self._provider = provider

    def run(
        self,
        symbols: Optional[list[str]] = None,
        lookback_days: int = 30,
        **_: Any,
    ) -> ToolResult:
        if symbols is None:
            symbols = ["SPY", "QQQ", "SMH"]

        def _fetch():
            from gamma_mind.schemas import Timeframe

            result: dict[str, list[dict]] = {}
            for sym in symbols:
                try:
                    bars = self._provider.fetch_bars(sym, lookback_days=lookback_days, timeframe=Timeframe.DAILY)
                    result[sym] = [
                        {
                            "date": b.ts.date().isoformat() if hasattr(b.ts, "date") else str(b.ts)[:10],
                            "close": b.close,
                            "volume": b.volume,
                        }
                        for b in bars
                    ]
                except Exception as exc:
                    result[sym] = {"error": str(exc)}
            return result

        return self._timed(_fetch)


class FetchChainTool(BaseTool):
    """Fetch the full options chain for a symbol."""

    _name = "fetch_options_chain"
    _description = (
        "Fetch the full options chain (calls + puts across all expirations). "
        "Returns a dict with 'expirations' list and per-expiration contract details."
    )
    _allowed_agents = frozenset(
        {"MarketDataAgent", "OptionsFlowAgent", "MarketMakerPositioningAgent", "RiskAgent"}
    )

    def __init__(self, provider: "OptionsProvider") -> None:
        self._provider = provider
        self._cache: dict[str, dict] = {}

    def run(self, symbol: str = "NVDA", max_expirations: int = 4, **_: Any) -> ToolResult:
        if symbol in self._cache:
            return ToolResult(
                tool_name=self.name,
                success=True,
                data=self._cache[symbol],
                cached=True,
            )

        def _fetch():
            chain = self._provider.fetch_chain(symbol)
            raw_expirations = list(chain.expirations)[:max_expirations]
            expirations = [e.isoformat() if hasattr(e, "isoformat") else str(e)[:10] for e in raw_expirations]
            contracts_by_exp: dict[str, list[dict]] = {}
            for exp_key in expirations:
                contracts = [
                    c
                    for c in chain.contracts
                    if (c.expiration.isoformat() if hasattr(c.expiration, "isoformat") else str(c.expiration)[:10])
                    == exp_key
                ]
                contracts_by_exp[exp_key] = [
                    {
                        "strike": c.strike,
                        "option_type": c.option_type.value if hasattr(c.option_type, "value") else str(c.option_type),
                        "open_interest": c.open_interest,
                        "volume": c.volume,
                        "iv": c.iv,
                        "last_price": c.last,
                    }
                    for c in contracts
                ]
            payload = {
                "symbol": symbol,
                "spot_price": chain.underlying_price,
                "expirations": expirations,
                "contracts_by_expiration": contracts_by_exp,
            }
            self._cache[symbol] = payload
            return payload

        return self._timed(_fetch)


class FetchRiskFreeRateTool(BaseTool):
    """Fetch the current risk-free rate."""

    _name = "fetch_risk_free_rate"
    _description = "Return the current annualised risk-free rate (3-month Treasury yield)."
    _allowed_agents = frozenset(
        {"MarketDataAgent", "OptionsFlowAgent", "MarketMakerPositioningAgent"}
    )

    def __init__(self, provider: "RateProvider") -> None:
        self._provider = provider

    def run(self, **_: Any) -> ToolResult:
        def _fetch():
            rate = self._provider.risk_free_rate()
            return {"risk_free_rate": rate}

        return self._timed(_fetch)
