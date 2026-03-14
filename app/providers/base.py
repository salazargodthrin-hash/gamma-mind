"""Abstract provider interfaces (Protocols).

Using typing.Protocol instead of ABC gives structural subtyping: any class
that implements the required methods satisfies the protocol without inheriting
from it.  This makes it easy to swap in third-party adapters.

Design contract
---------------
* Providers are stateless across calls – thread-safe by default.
* Every method raises a concrete exception subclassing ProviderError on failure;
  callers should never receive bare None for required data.
* Providers MUST NOT return synthetic / mocked data in production paths.
  Raise DataUnavailableError instead so the caller can degrade gracefully.
"""

from __future__ import annotations

from datetime import date
from typing import Optional, Protocol, runtime_checkable

from gamma_mind.schemas import OHLCVBar, OptionsChain, Timeframe


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ProviderError(RuntimeError):
    """Base class for all provider errors."""


class DataUnavailableError(ProviderError):
    """Raised when the requested data cannot be fetched (e.g. market closed,
    symbol delisted, API quota exceeded)."""


class CredentialsMissingError(ProviderError):
    """Raised when a required API key / token is not configured."""


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class OHLCVProvider(Protocol):
    """Interface for fetching OHLCV bar data."""

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        lookback_days: int = 252,
    ) -> list[OHLCVBar]:
        """Fetch OHLCV bars for *symbol* at *timeframe* resolution.

        Args:
            symbol:        Ticker symbol (e.g. "NVDA").
            timeframe:     Bar resolution (daily, 15m, 5m).
            lookback_days: How many calendar days of history to request.

        Returns:
            Non-empty list of OHLCVBar, oldest-first.

        Raises:
            DataUnavailableError: If the data cannot be fetched.
        """
        ...

    def fetch_context(
        self,
        symbols: list[str],
        lookback_days: int = 252,
    ) -> dict[str, list[OHLCVBar]]:
        """Fetch daily bars for multiple context symbols (QQQ, SOXX, ^VIX).

        Returns a dict keyed by symbol; missing symbols have an empty list.
        """
        ...


@runtime_checkable
class OptionsProvider(Protocol):
    """Interface for fetching options chain data."""

    def fetch_chain(
        self,
        symbol: str,
        expiration: Optional[date] = None,
        max_expirations: int = 4,
    ) -> OptionsChain:
        """Fetch an options chain snapshot.

        Args:
            symbol:          Underlying ticker.
            expiration:      If given, focus on this specific expiration date.
            max_expirations: How many near-term expirations to include.

        Returns:
            OptionsChain with at least one contract.

        Raises:
            DataUnavailableError: If the chain cannot be fetched.
            CredentialsMissingError: If the provider requires an API key.
        """
        ...


@runtime_checkable
class RateProvider(Protocol):
    """Interface for fetching the current risk-free rate."""

    def get_rate(self) -> float:
        """Return the current annualised risk-free rate as a decimal.

        Example: 0.053 = 5.3%

        Raises:
            DataUnavailableError: If the rate cannot be fetched.
        """
        ...
