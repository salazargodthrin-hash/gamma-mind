"""Polygon.io provider stub.

TODO: Implement this provider once POLYGON_API_KEY is configured.

Polygon.io references
---------------------
    OHLCV (aggregates):
        GET /v2/aggs/ticker/{stocksTicker}/range/{multiplier}/{timespan}/{from}/{to}
        Docs: https://polygon.io/docs/stocks/get_v2_aggs_ticker__stocksticker__range__multiplier___timespan___from___to

    Options snapshot (all expirations):
        GET /v3/snapshot/options/{underlyingAsset}
        Docs: https://polygon.io/docs/options/get_v3_snapshot_options__underlyingasset

    Historical options chain (time-travel, requires Starter plan or above):
        GET /v3/snapshot/options/{underlyingAsset}?as_of=YYYY-MM-DD
        NOTE: This is the key endpoint for historical options backtesting.

Setup:
    1. Create an account at https://polygon.io
    2. Copy your API key to POLYGON_API_KEY in .env
    3. Uncomment the implementation below and remove the NotImplementedError
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

from nvda_agent.schemas import OHLCVBar, OptionsChain, Timeframe

from .base import CredentialsMissingError, DataUnavailableError

logger = logging.getLogger(__name__)


class PolygonOHLCVProvider:
    """OHLCVProvider backed by Polygon.io REST API.

    TODO: Implement fetch_bars() and fetch_context():

        import httpx
        from nvda_agent.config import settings

        POLYGON_BASE = "https://api.polygon.io"

        def _timespan(tf: Timeframe) -> tuple[int, str]:
            return {
                Timeframe.DAILY:       (1, "day"),
                Timeframe.FIFTEEN_MIN: (15, "minute"),
                Timeframe.FIVE_MIN:    (5, "minute"),
            }[tf]

        def fetch_bars(self, symbol, timeframe, lookback_days=252):
            if not settings.polygon_api_key:
                raise CredentialsMissingError("POLYGON_API_KEY is not set")
            mult, span = _timespan(timeframe)
            end = datetime.now(tz=timezone.utc).date()
            start = end - timedelta(days=lookback_days)
            url = f"{POLYGON_BASE}/v2/aggs/ticker/{symbol}/range/{mult}/{span}/{start}/{end}"
            params = {"adjusted": "true", "sort": "asc", "limit": 50000,
                      "apiKey": settings.polygon_api_key}
            with httpx.Client(timeout=30) as client:
                resp = client.get(url, params=params)
                resp.raise_for_status()
            results = resp.json().get("results", [])
            if not results:
                raise DataUnavailableError(f"Polygon returned no bars for {symbol}")
            return [
                OHLCVBar(
                    ts=datetime.fromtimestamp(r["t"] / 1000, tz=timezone.utc),
                    open=r["o"], high=r["h"], low=r["l"], close=r["c"], volume=r["v"],
                )
                for r in results
            ]
    """

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        lookback_days: int = 252,
    ) -> list[OHLCVBar]:
        # TODO: Replace with real implementation (see class docstring).
        raise NotImplementedError(
            "PolygonOHLCVProvider.fetch_bars() is not implemented. "
            "Set POLYGON_API_KEY in .env and implement the method."
        )

    def fetch_context(
        self,
        symbols: list[str],
        lookback_days: int = 252,
    ) -> dict[str, list[OHLCVBar]]:
        # TODO: Reuse fetch_bars() for each symbol.
        raise NotImplementedError("PolygonOHLCVProvider.fetch_context() is not implemented.")


class PolygonOptionsProvider:
    """OptionsProvider backed by Polygon.io snapshot + time-travel API.

    TODO: Implement fetch_chain():

        def fetch_chain(self, symbol, expiration=None, max_expirations=4):
            if not settings.polygon_api_key:
                raise CredentialsMissingError("POLYGON_API_KEY is not set")
            url = f"{POLYGON_BASE}/v3/snapshot/options/{symbol}"
            params = {"apiKey": settings.polygon_api_key, "limit": 250}
            if expiration:
                params["expiration_date"] = expiration.isoformat()
            contracts = []
            with httpx.Client(timeout=30) as client:
                # Handle pagination via next_url
                while url:
                    resp = client.get(url, params=params)
                    resp.raise_for_status()
                    data = resp.json()
                    for r in data.get("results", []):
                        d = r.get("details", {})
                        g = r.get("greeks", {})
                        contracts.append(OptionContract(
                            strike=d["strike_price"],
                            expiration=date.fromisoformat(d["expiration_date"]),
                            option_type=OptionType.CALL if d["contract_type"] == "call"
                                        else OptionType.PUT,
                            bid=r.get("last_quote", {}).get("bid", 0),
                            ask=r.get("last_quote", {}).get("ask", 0),
                            last=r.get("last_trade", {}).get("price", 0),
                            volume=r.get("day", {}).get("volume", 0),
                            open_interest=r.get("open_interest", 0),
                            iv=r.get("implied_volatility", 0),
                            delta=g.get("delta"),
                            gamma=g.get("gamma"),
                            theta=g.get("theta"),
                            vega=g.get("vega"),
                            underlying_price=r.get("underlying_asset", {}).get("price", 0),
                        ))
                    url = data.get("next_url")
                    params = {}  # next_url already includes params
            # ... build OptionsChain from contracts
    """

    def fetch_chain(
        self,
        symbol: str,
        expiration: Optional[date] = None,
        max_expirations: int = 4,
    ) -> OptionsChain:
        # TODO: Replace with real implementation (see class docstring).
        raise NotImplementedError(
            "PolygonOptionsProvider.fetch_chain() is not implemented. "
            "Set POLYGON_API_KEY in .env and implement the method."
        )
