"""Tradier provider stub.

TODO: Implement this provider once TRADIER_API_KEY is configured.

Tradier references
------------------
    Options chain (with live Greeks):
        GET /v1/markets/options/chains
        Headers: Authorization: Bearer {token}, Accept: application/json
        Params:  symbol=NVDA, expiration=YYYY-MM-DD, greeks=true
        Docs: https://documentation.tradier.com/brokerage-api/markets/get-options-chains

    Available expirations:
        GET /v1/markets/options/expirations
        Params: symbol=NVDA, includeAllRoots=true

    Historical quotes (OHLCV):
        GET /v1/markets/history
        Params: symbol=NVDA, interval=daily/weekly/monthly, start=YYYY-MM-DD, end=YYYY-MM-DD

    Sandbox base URL: https://sandbox.tradier.com/v1
    Live base URL:    https://api.tradier.com/v1

Setup:
    1. Sign up at https://tradier.com/products/market-data-api (free sandbox)
    2. Copy your token to TRADIER_API_KEY in .env
    3. Set TRADIER_SANDBOX=false in .env for live data
    4. Uncomment the implementation below and remove the NotImplementedError
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

from nvda_agent.schemas import OHLCVBar, OptionsChain, Timeframe

from .base import CredentialsMissingError, DataUnavailableError

logger = logging.getLogger(__name__)


class TradierOptionsProvider:
    """OptionsProvider backed by Tradier REST API (includes live Greeks).

    Advantage over yfinance: Tradier provides server-side Greeks (delta,
    gamma, theta, vega) so we do NOT need to compute them via Black-Scholes.

    TODO: Implement fetch_chain():

        import httpx
        from nvda_agent.config import settings

        def _base_url(self):
            return ("https://sandbox.tradier.com/v1" if settings.tradier_sandbox
                    else "https://api.tradier.com/v1")

        def fetch_chain(self, symbol, expiration=None, max_expirations=4):
            if not settings.tradier_api_key:
                raise CredentialsMissingError("TRADIER_API_KEY is not set")

            # 1. Get available expirations if none specified
            if expiration is None:
                exp_url = f"{self._base_url()}/markets/options/expirations"
                headers = {"Authorization": f"Bearer {settings.tradier_api_key}",
                           "Accept": "application/json"}
                with httpx.Client(timeout=20) as client:
                    resp = client.get(exp_url, headers=headers,
                                     params={"symbol": symbol, "includeAllRoots": "true"})
                    resp.raise_for_status()
                    dates = resp.json()["expirations"]["date"]
                expirations = [date.fromisoformat(d) for d in (dates[:max_expirations]
                               if isinstance(dates, list) else [dates])]
            else:
                expirations = [expiration]

            # 2. Fetch chain for each expiration
            all_contracts = []
            for exp in expirations:
                chain_url = f"{self._base_url()}/markets/options/chains"
                params = {"symbol": symbol, "expiration": exp.isoformat(), "greeks": "true"}
                with httpx.Client(timeout=20) as client:
                    resp = client.get(chain_url, headers=headers, params=params)
                    resp.raise_for_status()
                    options = resp.json().get("options", {}).get("option", [])
                for opt in (options if isinstance(options, list) else [options]):
                    g = opt.get("greeks") or {}
                    all_contracts.append(OptionContract(
                        strike=opt["strike"],
                        expiration=exp,
                        option_type=OptionType.CALL if opt["option_type"] == "call"
                                    else OptionType.PUT,
                        bid=opt.get("bid", 0),
                        ask=opt.get("ask", 0),
                        last=opt.get("last", 0),
                        volume=opt.get("volume", 0),
                        open_interest=opt.get("open_interest", 0),
                        iv=opt.get("implied_volatility", 0),
                        # Greeks provided directly – no Black-Scholes needed
                        delta=g.get("delta"),
                        gamma=g.get("gamma"),
                        theta=g.get("theta"),
                        vega=g.get("vega"),
                    ))
            # ... build and return OptionsChain
    """

    def fetch_chain(
        self,
        symbol: str,
        expiration: Optional[date] = None,
        max_expirations: int = 4,
    ) -> OptionsChain:
        # TODO: Replace with real implementation (see class docstring).
        raise NotImplementedError(
            "TradierOptionsProvider.fetch_chain() is not implemented. "
            "Set TRADIER_API_KEY in .env and implement the method."
        )
