"""Analysis pipeline orchestrator.

The Orchestrator wires together every module into two high-level workflows:

    run_analysis(symbol, horizon_days)   →  AgentReport
    run_weekly_close_forecast(symbol)    →  ForecastResult (options-focused)

Agent-orchestration contract
─────────────────────────────
Each public method is self-contained and raises on failure; callers
(LLM agents, scheduled jobs, CLI commands) can call them directly.

For LLM tool-use integration, each workflow corresponds to one tool:

    Tool 1: "analyze"
        Input:  { "symbol": "NVDA", "horizon_days": 10 }
        Output: AgentReport JSON

    Tool 2: "weekly_close_forecast"
        Input:  { "symbol": "NVDA" }
        Output: ForecastResult JSON

TODO (agent integration):
    - Export JSON tool schemas:  Orchestrator.tool_schemas() → list[dict]
      (compatible with Anthropic tool_use API format)
    - Add async variants using asyncio.to_thread() for non-blocking execution.
    - Add memory integration: persist AgentReport to a vector store keyed by
      (symbol, generated_at) for retrieval in future agent turns.
    - Add streaming progress callbacks for long-running steps.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from gamma_mind.options_analytics import compute_gex, compute_max_pain, enrich_chain
from gamma_mind.options_analytics.greeks import atm_iv
from gamma_mind.options_analytics.walls import compute_walls, oi_skew, oi_weighted_expected_close
from gamma_mind.forecast.engine import run_forecast
from gamma_mind.schemas import (
    AgentReport,
    ForecastResult,
    OHLCVBar,
    Timeframe,
    WallsAnalysis,
)
from gamma_mind.strategy.engine import suggest_strategies
from gamma_mind.technical import classify_regime, compute_signals, find_levels

from app.providers.base import OHLCVProvider, OptionsProvider, RateProvider
from app.providers.registry import (
    build_ohlcv_provider,
    build_options_provider,
    build_rate_provider,
)

logger = logging.getLogger(__name__)

# Default context symbols for regime classification
_CONTEXT_SYMBOLS = ["QQQ", "SOXX", "^VIX"]


class AnalysisOrchestrator:
    """Coordinates data fetching and analytics into a complete report.

    Usage::

        orch = AnalysisOrchestrator()
        report = orch.run_analysis("NVDA", horizon_days=10)
        forecast = orch.run_weekly_close_forecast("NVDA")

    Dependency injection::

        # Override any provider for testing or to use a premium data source:
        orch = AnalysisOrchestrator(
            ohlcv_provider=MyCustomOHLCVProvider(),
            options_provider=PolygonOptionsProvider(api_key="..."),
        )
    """

    def __init__(
        self,
        ohlcv_provider: Optional[OHLCVProvider] = None,
        options_provider: Optional[OptionsProvider] = None,
        rate_provider: Optional[RateProvider] = None,
    ) -> None:
        self._ohlcv = ohlcv_provider or build_ohlcv_provider()
        self._options = options_provider or build_options_provider()
        self._rate = rate_provider or build_rate_provider()

    # ------------------------------------------------------------------
    # Primary workflow: full multi-signal analysis
    # ------------------------------------------------------------------

    def run_analysis(
        self,
        symbol: str,
        horizon_days: int = 10,
        include_options: bool = True,
        lookback_days: int = 252,
    ) -> AgentReport:
        """Run the full analysis pipeline for *symbol* over *horizon_days*.

        Pipeline steps:
            1. Fetch multi-timeframe OHLCV bars
            2. Fetch context bars (QQQ, SOXX, ^VIX)
            3. Compute technical signals + key levels
            4. Classify market regime
            5. Fetch + enrich options chain (if include_options=True)
            6. Compute max pain, GEX, walls
            7. Run forecast engine
            8. Generate strategy proposals
            9. Assemble AgentReport

        Args:
            symbol:          Ticker to analyse (e.g. "NVDA").
            horizon_days:    Forecast horizon in calendar days (5, 10, 14…).
            include_options: If False, skip options chain steps.
                             Useful when no options provider is configured.
            lookback_days:   Historical lookback for indicators (default 1 year).

        Returns:
            AgentReport containing forecast, strategies, and all signal inputs.
        """
        logger.info("Orchestrator.run_analysis: %s  horizon=%dd", symbol, horizon_days)
        data_sources: list[str] = []

        # ── Step 1: OHLCV ──────────────────────────────────────────────
        daily_bars = self._fetch_daily(symbol, lookback_days, data_sources)
        current_price = daily_bars[-1].close

        # ── Step 2: Context bars ────────────────────────────────────────
        context = self._fetch_context(lookback_days)

        # ── Step 3: Technical signals + levels ─────────────────────────
        signals = compute_signals(daily_bars)
        levels = find_levels(daily_bars)
        logger.info(
            "Technical: rsi=%.1f  ema9=%.2f  atr14=%.2f  levels=%d",
            signals.rsi_14 or 0,
            signals.ema_9 or 0,
            signals.atr_14 or 0,
            len(levels),
        )

        # ── Step 4: Market regime ───────────────────────────────────────
        regime = classify_regime(
            context.get("QQQ", []),
            context.get("SOXX", []),
            context.get("^VIX", []),
        )
        logger.info(
            "Regime: qqq=%s  soxx=%s  vix=%.1f(%s)  score=%.2f",
            regime.qqq_trend, regime.soxx_trend,
            regime.vix_level, regime.vix_regime, regime.regime_score,
        )

        # ── Step 5–6: Options ───────────────────────────────────────────
        chain = gex = max_pain = walls = None
        if include_options:
            chain, gex, max_pain, walls = self._run_options_pipeline(
                symbol, current_price, data_sources
            )

        # ── Step 7: Forecast ────────────────────────────────────────────
        forecast = run_forecast(
            symbol=symbol,
            current_price=current_price,
            signals=signals,
            regime=regime,
            levels=levels,
            chain=chain,
            gex=gex,
            max_pain=max_pain,
        )
        logger.info(
            "Forecast: bias=%s (%.0f%%)  target=%.2f  composite=%.3f",
            forecast.bias_5d.value,
            forecast.confidence_5d * 100,
            forecast.target_friday_close,
            forecast.composite_score,
        )

        # ── Step 8: Strategies ──────────────────────────────────────────
        strategies = suggest_strategies(forecast, chain=chain, gex=gex)

        # ── Step 9: Assemble report ─────────────────────────────────────
        walls_pydantic = _walls_to_pydantic(walls) if walls is not None else None
        oi_wc = oi_weighted_expected_close(chain) if chain is not None else None
        return AgentReport(
            generated_at=datetime.now(tz=timezone.utc),
            symbol=symbol,
            data_as_of=signals.as_of,
            forecast=forecast,
            strategies=strategies,
            technical_signals=signals,
            market_regime=regime,
            gamma_exposure=gex,
            max_pain=max_pain,
            walls=walls_pydantic,
            oi_weighted_close=oi_wc,
            data_sources=data_sources,
        )

    # ------------------------------------------------------------------
    # Secondary workflow: weekly close forecast (options-focused)
    # ------------------------------------------------------------------

    def run_weekly_close_forecast(self, symbol: str) -> ForecastResult:
        """Focused Friday-close forecast using options structure + technicals.

        Lighter pipeline than run_analysis():
            1. Daily OHLCV (last 60 days) for technical context
            2. Context bars for regime
            3. Options chain enrichment
            4. Max pain + walls + GEX
            5. Forecast engine → ForecastResult only (no strategies)

        Args:
            symbol:  Ticker (e.g. "NVDA").

        Returns:
            ForecastResult with Friday close range and bias.
        """
        logger.info("Orchestrator.run_weekly_close_forecast: %s", symbol)
        data_sources: list[str] = []

        daily_bars = self._fetch_daily(symbol, 90, data_sources)
        current_price = daily_bars[-1].close

        context = self._fetch_context(90)
        signals = compute_signals(daily_bars)
        levels = find_levels(daily_bars)
        regime = classify_regime(
            context.get("QQQ", []),
            context.get("SOXX", []),
            context.get("^VIX", []),
        )

        chain, gex, max_pain, walls = self._run_options_pipeline(
            symbol, current_price, data_sources
        )

        forecast = run_forecast(
            symbol=symbol,
            current_price=current_price,
            signals=signals,
            regime=regime,
            levels=levels,
            chain=chain,
            gex=gex,
            max_pain=max_pain,
        )
        return forecast

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _fetch_daily(
        self, symbol: str, lookback_days: int, data_sources: list[str]
    ) -> list[OHLCVBar]:
        bars = self._ohlcv.fetch_bars(symbol, Timeframe.DAILY, lookback_days)
        src = type(self._ohlcv).__name__
        if src not in data_sources:
            data_sources.append(src)
        logger.debug("Fetched %d daily bars for %s", len(bars), symbol)
        return bars

    def _fetch_context(self, lookback_days: int) -> dict[str, list[OHLCVBar]]:
        try:
            return self._ohlcv.fetch_context(_CONTEXT_SYMBOLS, lookback_days)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Context fetch failed: %s", exc)
            return {}

    def _run_options_pipeline(
        self, symbol: str, current_price: float, data_sources: list[str]
    ) -> tuple:
        """Fetch chain, enrich Greeks, compute GEX / max pain / walls.

        Returns:
            (chain, gex, max_pain, walls) – any element may be None on failure.
        """
        chain = gex = max_pain = walls = None
        try:
            rfr = self._rate.get_rate()
            chain = self._options.fetch_chain(symbol)
            src = type(self._options).__name__
            if src not in data_sources:
                data_sources.append(src)

            chain = enrich_chain(chain, risk_free_rate=rfr)
            max_pain = compute_max_pain(chain)
            gex = compute_gex(chain)
            walls = compute_walls(chain)

            if max_pain:
                logger.info("Max pain: $%.2f", max_pain.max_pain_strike)
            if gex:
                logger.info(
                    "GEX: net=%.1fM  %s",
                    gex.net_gex,
                    "positive" if gex.is_positive_gamma else "NEGATIVE",
                )
            if walls:
                logger.info(
                    "Walls: call=$%.0f (OI=%d)  put=$%.0f (OI=%d)",
                    walls.call_wall_strike, walls.call_wall_oi,
                    walls.put_wall_strike, walls.put_wall_oi,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Options pipeline failed: %s – continuing with technical-only forecast", exc
            )
        return chain, gex, max_pain, walls


# ---------------------------------------------------------------------------
# Module-level helper: convert WallsResult dataclass → WallsAnalysis Pydantic
# ---------------------------------------------------------------------------


def _walls_to_pydantic(walls: object) -> WallsAnalysis:
    """Convert a WallsResult dataclass to the WallsAnalysis Pydantic model."""
    return WallsAnalysis(
        expiration=walls.expiration,  # type: ignore[attr-defined]
        underlying_price=walls.underlying_price,  # type: ignore[attr-defined]
        call_wall_strike=walls.call_wall_strike,  # type: ignore[attr-defined]
        call_wall_oi=walls.call_wall_oi,  # type: ignore[attr-defined]
        put_wall_strike=walls.put_wall_strike,  # type: ignore[attr-defined]
        put_wall_oi=walls.put_wall_oi,  # type: ignore[attr-defined]
        top_call_strikes=walls.top_call_strikes,  # type: ignore[attr-defined]
        top_put_strikes=walls.top_put_strikes,  # type: ignore[attr-defined]
        total_call_oi=walls.total_call_oi,  # type: ignore[attr-defined]
        total_put_oi=walls.total_put_oi,  # type: ignore[attr-defined]
        call_put_oi_ratio=walls.call_put_oi_ratio,  # type: ignore[attr-defined]
        interpretation=walls.interpretation,  # type: ignore[attr-defined]
    )
