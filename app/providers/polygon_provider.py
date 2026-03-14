"""Polygon.io provider implementation.

Requires POLYGON_API_KEY in .env.

Endpoints used
--------------
OHLCV (aggregates):
    GET /v2/aggs/ticker/{stocksTicker}/range/{multiplier}/{timespan}/{from}/{to}
Options snapshot:
    GET /v3/snapshot/options/{underlyingAsset}
Historical options (time-travel, Starter plan or above):
    GET /v3/snapshot/options/{underlyingAsset}?as_of=YYYY-MM-DD
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import httpx

from gamma_mind.schemas import OHLCVBar, OptionContract, OptionType, OptionsChain, Timeframe

from .base import CredentialsMissingError, DataUnavailableError

logger = logging.getLogger(__name__)

POLYGON_BASE = "https://api.polygon.io"


def _timespan(tf: Timeframe) -> tuple[int, str]:
    mapping = {
        Timeframe.DAILY: (1, "day"),
        Timeframe.FIFTEEN_MIN: (15, "minute"),
        Timeframe.FIVE_MIN: (5, "minute"),
    }
    if tf not in mapping:
        return (1, "day")
    return mapping[tf]


class PolygonOHLCVProvider:
    """OHLCVProvider backed by Polygon.io REST API."""

    def __init__(self, api_key: str = "") -> None:
        self._api_key = api_key

    def _require_api_key(self) -> str:
        if not self._api_key:
            raise CredentialsMissingError("POLYGON_API_KEY is not set")
        return self._api_key

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        lookback_days: int = 252,
    ) -> list[OHLCVBar]:
        api_key = self._require_api_key()
        mult, span = _timespan(timeframe)
        end = datetime.now(tz=timezone.utc).date()
        start = end - timedelta(days=lookback_days)

        url = (
            f"{POLYGON_BASE}/v2/aggs/ticker/{symbol}/range"
            f"/{mult}/{span}/{start}/{end}"
        )
        params = {
            "adjusted": "true",
            "sort": "asc",
            "limit": 50000,
            "apiKey": api_key,
        }

        with httpx.Client(timeout=30) as client:
            resp = client.get(url, params=params)

        if resp.status_code == 403:
            raise CredentialsMissingError("Polygon API key rejected (403)")
        if resp.status_code != 200:
            raise DataUnavailableError(
                f"Polygon aggregates HTTP {resp.status_code}: {resp.text[:200]}"
            )

        results = resp.json().get("results", [])
        if not results:
            raise DataUnavailableError(f"Polygon returned no bars for {symbol}")

        return [
            OHLCVBar(
                ts=datetime.fromtimestamp(r["t"] / 1000, tz=timezone.utc),
                open=float(r["o"]),
                high=float(r["h"]),
                low=float(r["l"]),
                close=float(r["c"]),
                volume=int(r.get("v", 0)),
            )
            for r in results
        ]

    def fetch_context(
        self,
        symbols: list[str],
        lookback_days: int = 252,
    ) -> dict[str, list[OHLCVBar]]:
        result: dict[str, list[OHLCVBar]] = {}
        for sym in symbols:
            try:
                result[sym] = self.fetch_bars(sym, Timeframe.DAILY, lookback_days=lookback_days)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Polygon context fetch failed for %s: %s", sym, exc)
                result[sym] = []
        return result


class PolygonOptionsProvider:
    """OptionsProvider backed by Polygon.io options snapshot API.

    Supports the ``as_of`` parameter for historical chain time-travel
    (requires Polygon Starter plan or above).
    """

    def __init__(self, api_key: str = "") -> None:
        self._api_key = api_key

    def _require_api_key(self) -> str:
        if not self._api_key:
            raise CredentialsMissingError("POLYGON_API_KEY is not set")
        return self._api_key

    def fetch_chain(
        self,
        symbol: str,
        expiration: Optional[date] = None,
        max_expirations: int = 4,
        *,
        as_of: Optional[date] = None,
    ) -> OptionsChain:
        api_key = self._require_api_key()
        url = f"{POLYGON_BASE}/v3/snapshot/options/{symbol}"
        params: dict = {"apiKey": api_key, "limit": 250}
        if expiration:
            params["expiration_date"] = expiration.isoformat()
        if as_of:
            params["as_of"] = as_of.isoformat()

        contracts: list[OptionContract] = []
        underlying_price: float = 0.0

        with httpx.Client(timeout=30) as client:
            while url:
                resp = client.get(url, params=params)
                if resp.status_code == 403:
                    raise CredentialsMissingError("Polygon API key rejected (403)")
                if resp.status_code != 200:
                    raise DataUnavailableError(
                        f"Polygon options HTTP {resp.status_code}: {resp.text[:200]}"
                    )
                data = resp.json()

                for r in data.get("results", []):
                    d = r.get("details", {})
                    g = r.get("greeks", {}) or {}
                    ua = r.get("underlying_asset", {}) or {}

                    if not underlying_price and ua.get("price"):
                        underlying_price = float(ua["price"])

                    strike = d.get("strike_price")
                    exp_str = d.get("expiration_date")
                    ctype = d.get("contract_type", "")
                    if strike is None or exp_str is None:
                        continue

                    try:
                        exp_date = date.fromisoformat(exp_str)
                    except ValueError:
                        continue

                    quote = r.get("last_quote", {}) or {}
                    trade = r.get("last_trade", {}) or {}
                    day = r.get("day", {}) or {}

                    contracts.append(OptionContract(
                        strike=float(strike),
                        expiration=exp_date,
                        option_type=OptionType.CALL if ctype == "call" else OptionType.PUT,
                        bid=float(quote.get("bid") or 0),
                        ask=float(quote.get("ask") or 0),
                        last=float(trade.get("price") or 0),
                        volume=int(day.get("volume") or 0),
                        open_interest=int(r.get("open_interest") or 0),
                        iv=float(r.get("implied_volatility") or 0),
                        delta=float(g["delta"]) if g.get("delta") is not None else None,
                        gamma=float(g["gamma"]) if g.get("gamma") is not None else None,
                        theta=float(g["theta"]) if g.get("theta") is not None else None,
                        vega=float(g["vega"]) if g.get("vega") is not None else None,
                        underlying_price=float(ua.get("price") or 0),
                    ))

                # Pagination
                next_url = data.get("next_url")
                if next_url:
                    url = next_url
                    params = {}   # next_url already contains params
                else:
                    url = ""     # exit loop

        if not contracts:
            raise DataUnavailableError(
                f"Polygon returned no options contracts for {symbol}"
            )

        # Respect max_expirations limit when no specific expiry was requested
        if not expiration:
            expirations_seen = sorted({c.expiration for c in contracts})[:max_expirations]
            contracts = [c for c in contracts if c.expiration in set(expirations_seen)]

        expirations = sorted({c.expiration for c in contracts})

        # Determine underlying price from the chain if not in snapshot
        if not underlying_price and contracts:
            underlying_price = contracts[0].underlying_price

        return OptionsChain(
            symbol=symbol,
            as_of=datetime.now(tz=timezone.utc),
            underlying_price=underlying_price,
            contracts=contracts,
            expirations=expirations,
        )
