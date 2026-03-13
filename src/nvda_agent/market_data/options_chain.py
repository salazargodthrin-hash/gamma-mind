"""Options chain data fetching.

Data source priority (first available wins):
  1. Polygon.io  – requires POLYGON_API_KEY in .env
                    Free Starter tier; endpoint:
                    GET /v3/snapshot/options/{underlyingAsset}
  2. Tradier     – requires TRADIER_API_KEY in .env
                    Free sandbox or paid live;  endpoint:
                    GET /v1/markets/options/chains
  3. yfinance    – free fallback (scrapes Yahoo Finance).
                    Greeks are NOT provided; they are computed by
                    options_analytics.greeks after fetching.

TODO (Polygon): Set POLYGON_API_KEY and remove the NotImplementedError
TODO (Tradier): Set TRADIER_API_KEY and remove the NotImplementedError
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from typing import Optional

import yfinance as yf

from nvda_agent.config import settings
from nvda_agent.schemas import OptionContract, OptionType, OptionsChain

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Polygon.io
# ---------------------------------------------------------------------------

POLYGON_BASE = "https://api.polygon.io"


def _fetch_polygon(symbol: str, expiration: Optional[date] = None) -> OptionsChain:
    """Fetch options chain via Polygon.io REST API.

    TODO: Remove this TODO block and implement fully once you have a valid
    POLYGON_API_KEY.  The endpoint returns snapshot data including greeks.

    Reference:
        https://polygon.io/docs/options/get_v3_snapshot_options__underlyingasset
    """
    if not settings.polygon_api_key:
        raise ValueError("POLYGON_API_KEY is not configured")

    # TODO: Implement Polygon options chain fetch.
    #   import httpx
    #   params = {
    #       "apiKey": settings.polygon_api_key,
    #       "limit": 250,
    #   }
    #   if expiration:
    #       params["expiration_date"] = expiration.isoformat()
    #   url = f"{POLYGON_BASE}/v3/snapshot/options/{symbol}"
    #   with httpx.Client(timeout=30) as client:
    #       resp = client.get(url, params=params)
    #       resp.raise_for_status()
    #       data = resp.json()
    #   # Parse data["results"] into OptionContract objects
    #   ...
    raise NotImplementedError("Polygon options fetch not yet implemented – see TODO above")


# ---------------------------------------------------------------------------
# Tradier
# ---------------------------------------------------------------------------

TRADIER_SANDBOX_BASE = "https://sandbox.tradier.com/v1"
TRADIER_LIVE_BASE = "https://api.tradier.com/v1"


def _fetch_tradier(symbol: str, expiration: Optional[date] = None) -> OptionsChain:
    """Fetch options chain via Tradier REST API.

    TODO: Remove this TODO block and implement fully once you have a valid
    TRADIER_API_KEY.  Set TRADIER_SANDBOX=false in .env for live data.

    Reference:
        https://documentation.tradier.com/brokerage-api/markets/get-options-chains
    """
    if not settings.tradier_api_key:
        raise ValueError("TRADIER_API_KEY is not configured")

    # TODO: Implement Tradier options chain fetch.
    #   import httpx
    #   base = TRADIER_SANDBOX_BASE if settings.tradier_sandbox else TRADIER_LIVE_BASE
    #   headers = {
    #       "Authorization": f"Bearer {settings.tradier_api_key}",
    #       "Accept": "application/json",
    #   }
    #   exp_str = expiration.isoformat() if expiration else _nearest_friday()
    #   params = {"symbol": symbol, "expiration": exp_str, "greeks": "true"}
    #   url = f"{base}/markets/options/chains"
    #   with httpx.Client(timeout=30) as client:
    #       resp = client.get(url, headers=headers, params=params)
    #       resp.raise_for_status()
    #       data = resp.json()
    #   # Parse data["options"]["option"] into OptionContract objects
    #   ...
    raise NotImplementedError("Tradier options fetch not yet implemented – see TODO above")


# ---------------------------------------------------------------------------
# yfinance fallback
# ---------------------------------------------------------------------------


def _parse_yf_chain(
    symbol: str,
    underlying_price: float,
    exp_str: str,
    chain_nt: object,  # yfinance namedtuple with .calls / .puts
) -> list[OptionContract]:
    """Convert a yfinance option_chain namedtuple into OptionContract objects."""
    import pandas as pd

    contracts: list[OptionContract] = []
    exp_date = date.fromisoformat(exp_str)

    for opt_type, df in [
        (OptionType.CALL, chain_nt.calls),  # type: ignore[union-attr]
        (OptionType.PUT, chain_nt.puts),    # type: ignore[union-attr]
    ]:
        if df is None or df.empty:
            continue
        for _, row in df.iterrows():
            try:
                contracts.append(
                    OptionContract(
                        strike=float(row.get("strike", 0)),
                        expiration=exp_date,
                        option_type=opt_type,
                        bid=float(row.get("bid", 0) or 0),
                        ask=float(row.get("ask", 0) or 0),
                        last=float(row.get("lastPrice", 0) or 0),
                        volume=int(row.get("volume", 0) or 0),
                        open_interest=int(row.get("openInterest", 0) or 0),
                        iv=float(row.get("impliedVolatility", 0) or 0),
                        underlying_price=underlying_price,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug("Skipping malformed contract row: %s", exc)

    return contracts


def _fetch_yfinance(symbol: str, max_expirations: int = 4) -> OptionsChain:
    """Fetch options chain from Yahoo Finance via yfinance.

    WARNING: This data is scraped and may be delayed, incomplete, or
    unavailable during market hours.  Use Polygon/Tradier in production.

    Greeks are NOT included – call options_analytics.greeks.enrich_chain()
    after fetching to compute Black-Scholes Greeks.
    """
    ticker = yf.Ticker(symbol)

    # Current underlying price
    try:
        underlying_price = float(ticker.fast_info.get("lastPrice") or 0)
    except Exception:  # noqa: BLE001
        underlying_price = 0.0

    expirations_str: tuple[str, ...] = ticker.options or ()
    if not expirations_str:
        logger.warning("yfinance returned no expiration dates for %s", symbol)
        return OptionsChain(
            symbol=symbol,
            as_of=datetime.now(tz=timezone.utc),
            underlying_price=underlying_price,
        )

    # Limit to nearest N expirations to keep runtime manageable
    selected = list(expirations_str[:max_expirations])
    logger.info("Fetching yfinance options for %s, expirations: %s", symbol, selected)

    all_contracts: list[OptionContract] = []
    exp_dates: list[date] = []

    for exp_str in selected:
        try:
            chain_nt = ticker.option_chain(exp_str)
            contracts = _parse_yf_chain(symbol, underlying_price, exp_str, chain_nt)
            all_contracts.extend(contracts)
            exp_dates.append(date.fromisoformat(exp_str))
            logger.debug("  %s: %d contracts", exp_str, len(contracts))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not fetch yfinance chain for %s %s: %s", symbol, exp_str, exc)

    return OptionsChain(
        symbol=symbol,
        as_of=datetime.now(tz=timezone.utc),
        underlying_price=underlying_price,
        contracts=all_contracts,
        expirations=sorted(exp_dates),
    )


# ---------------------------------------------------------------------------
# Public fetcher
# ---------------------------------------------------------------------------


class OptionsChainFetcher:
    """Unified options chain fetcher with automatic source selection."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol

    def fetch(
        self,
        expiration: Optional[date] = None,
        max_expirations: int = 4,
    ) -> OptionsChain:
        """Fetch options chain from the best available source.

        Source selection:
          • Polygon.io  if POLYGON_API_KEY is set
          • Tradier     if TRADIER_API_KEY is set (and Polygon not configured)
          • yfinance    as free fallback (Greeks must be computed separately)

        Args:
            expiration:       Target expiration to focus on (optional).
            max_expirations:  For yfinance, how many near-term expirations to
                              include (default 4 ≈ ~1 month of weekly chains).
        """
        if settings.polygon_api_key:
            logger.info("Using Polygon.io for options data")
            try:
                return _fetch_polygon(self.symbol, expiration)
            except NotImplementedError:
                logger.warning(
                    "Polygon fetch not fully implemented – falling back to yfinance"
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Polygon fetch failed: %s – falling back to yfinance", exc)

        if settings.tradier_api_key:
            logger.info("Using Tradier for options data")
            try:
                return _fetch_tradier(self.symbol, expiration)
            except NotImplementedError:
                logger.warning(
                    "Tradier fetch not fully implemented – falling back to yfinance"
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Tradier fetch failed: %s – falling back to yfinance", exc)

        logger.info("Using yfinance for options data (free fallback)")
        return _fetch_yfinance(self.symbol, max_expirations=max_expirations)
