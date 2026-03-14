"""Databento options provider.

Requires DATABENTO_API_KEY in .env and the databento Python package:
    pip install databento

Dataset: OPRA.PILLAR — all US equity options via the OPRA consolidated feed.

Databento does not supply pre-calculated IV or Greeks; they are computed
downstream by the existing Black-Scholes module (options_analytics/greeks.py).

Sign up at https://databento.com/portal/keys to get an API key. New accounts
receive $125 in free historical-data credits.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Optional

from gamma_mind.schemas import OptionContract, OptionType, OptionsChain

from .base import CredentialsMissingError, DataUnavailableError

logger = logging.getLogger(__name__)

_OPRA_DATASET = "OPRA.PILLAR"
_PRICE_SCALE = 1e9   # Databento fixed-point price encoding (raw int / 1e9 = dollars)
_PRICE_THRESHOLD = 10_000  # values above this are still in raw fixed-point units


def _scale_price(val: float | int | None) -> float:
    """Convert a Databento price field to dollars (handles fixed-point encoding)."""
    if val is None:
        return 0.0
    f = float(val)
    return f / _PRICE_SCALE if f > _PRICE_THRESHOLD else f


class DatabentoOptionsProvider:
    """OptionsProvider backed by Databento OPRA.PILLAR dataset.

    Fetches:
      - ``definition`` records: strike, expiry, option type per instrument
      - ``ohlcv-1d`` records: close price, volume, open interest

    Greeks are not supplied — Black-Scholes is applied downstream once
    the risk-free rate and IV are available.

    Parameters
    ----------
    api_key:  Databento API key (from https://databento.com/portal/keys).
    """

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    def fetch_chain(
        self,
        symbol: str,
        expiration: Optional[date] = None,
        max_expirations: int = 4,
        *,
        as_of: Optional[date] = None,
    ) -> OptionsChain:
        """Fetch options chain from Databento OPRA.PILLAR.

        Args:
            symbol:          Underlying ticker (e.g. "NVDA").
            expiration:      If given, return only this expiration.
            max_expirations: Max near-term expirations to include.
            as_of:           Historical date for time-travel (backtest use).
        """
        try:
            import databento as db
        except ImportError as exc:
            raise ImportError(
                "The 'databento' package is required for DatabentoOptionsProvider. "
                "Install with: pip install databento"
            ) from exc

        client = db.Historical(self._api_key)

        # Date window: use as_of if given (backtest), else yesterday → today
        if as_of is not None:
            end = as_of + timedelta(days=1)
            start = as_of - timedelta(days=4)   # up to 4 days back to find a trading day
        else:
            end = datetime.now(tz=timezone.utc).date()
            start = end - timedelta(days=5)

        parent_sym = f"{symbol.upper()}.OPT"
        logger.info("Databento: fetching %s definitions + OHLCV [%s → %s]", parent_sym, start, end)

        # ── 1. Instrument definitions (strike, expiry, option type) ──────────
        try:
            def_store = client.timeseries.get_range(
                dataset=_OPRA_DATASET,
                symbols=[parent_sym],
                schema="definition",
                start=start.isoformat(),
                end=end.isoformat(),
                stype_in="parent",
            )
            df_def = def_store.to_df()
        except Exception as exc:
            if "auth" in str(exc).lower() or "401" in str(exc) or "403" in str(exc):
                raise CredentialsMissingError(f"Databento API key rejected: {exc}") from exc
            raise DataUnavailableError(
                f"Databento definition fetch failed for {symbol}: {exc}"
            ) from exc

        if df_def.empty:
            raise DataUnavailableError(
                f"Databento returned no option definitions for {symbol}. "
                "Verify OPRA.PILLAR access on your account."
            )

        # ── 2. Daily OHLCV + open interest ───────────────────────────────────
        try:
            ohlcv_store = client.timeseries.get_range(
                dataset=_OPRA_DATASET,
                symbols=[parent_sym],
                schema="ohlcv-1d",
                start=start.isoformat(),
                end=end.isoformat(),
                stype_in="parent",
            )
            df_ohlcv = ohlcv_store.to_df()
        except Exception as exc:
            raise DataUnavailableError(
                f"Databento OHLCV fetch failed for {symbol}: {exc}"
            ) from exc

        # Keep only the most recent bar per instrument
        if not df_ohlcv.empty and "instrument_id" in df_ohlcv.columns:
            df_ohlcv = (
                df_ohlcv.sort_index()
                .groupby("instrument_id", group_keys=False)
                .last()
                .reset_index()
            )

        # ── 3. Build instrument_id → definition dict ──────────────────────────
        def_map: dict[int, dict] = {}
        for _, row in df_def.iterrows():
            iid = row.get("instrument_id")
            if iid is not None:
                def_map[int(iid)] = row.to_dict()

        # ── 4. Join OHLCV + definitions → OptionContract list ─────────────────
        contracts: list[OptionContract] = []
        underlying_price: float = 0.0
        as_of_dt = datetime.now(tz=timezone.utc)

        for _, orow in df_ohlcv.iterrows():
            iid = orow.get("instrument_id")
            if iid is None:
                continue
            defn = def_map.get(int(iid))
            if defn is None:
                continue

            # Strike (fixed-point or float after to_df conversion)
            strike = _scale_price(defn.get("strike_price"))
            if strike <= 0:
                continue

            # Expiration date
            exp_raw = defn.get("expiration")
            if exp_raw is None:
                continue
            try:
                if isinstance(exp_raw, (int, float)):
                    exp_date = datetime.fromtimestamp(
                        float(exp_raw) / 1e9, tz=timezone.utc
                    ).date()
                else:
                    import pandas as pd
                    exp_date = pd.Timestamp(exp_raw).date()
            except Exception:
                continue

            # Skip expired contracts
            if exp_date < (as_of or datetime.now(tz=timezone.utc).date()):
                continue

            # Option type
            cls = str(defn.get("instrument_class", "")).strip().upper()
            if cls == "C":
                opt_type = OptionType.CALL
            elif cls == "P":
                opt_type = OptionType.PUT
            else:
                continue

            # Prices from OHLCV
            close = _scale_price(orow.get("close"))
            volume = int(orow.get("volume") or 0)
            oi = int(orow.get("open_interest") or 0)

            # Approximate bid/ask from close (Databento OHLCV has no quote data)
            spread_half = max(round(close * 0.01, 4), 0.01) if close > 0 else 0.01
            bid = round(max(close - spread_half, 0.0), 4)
            ask = round(close + spread_half, 4)

            # Underlying price from definition metadata when available
            upr = _scale_price(
                defn.get("underlying_price")
                or defn.get("last_underlying_price")
            )
            if upr > 0 and underlying_price == 0:
                underlying_price = upr

            contracts.append(OptionContract(
                strike=strike,
                expiration=exp_date,
                option_type=opt_type,
                bid=bid,
                ask=ask,
                last=close,
                volume=volume,
                open_interest=oi,
                iv=0.0,   # populated downstream by Black-Scholes enrichment
                underlying_price=upr,
            ))

        if not contracts:
            raise DataUnavailableError(
                f"Databento returned no option contracts for {symbol} "
                f"(window {start} → {end}). "
                "This may be outside market hours or a non-trading day."
            )

        # ── 5. Filter expirations ─────────────────────────────────────────────
        all_exps = sorted({c.expiration for c in contracts})
        if expiration is not None:
            keep = {expiration}
        else:
            keep = set(all_exps[:max_expirations])

        contracts = [c for c in contracts if c.expiration in keep]
        expirations = sorted({c.expiration for c in contracts})

        logger.info(
            "Databento: %s — %d contracts across %d expirations",
            symbol, len(contracts), len(expirations),
        )

        return OptionsChain(
            symbol=symbol,
            as_of=as_of_dt,
            underlying_price=underlying_price,
            contracts=contracts,
            expirations=expirations,
        )
