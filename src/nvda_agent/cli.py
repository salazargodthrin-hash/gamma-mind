"""CLI entrypoint for the NVDA trading research agent.

Usage:
    nvda-agent run           # fetch live data, run forecast, save report
    nvda-agent backtest      # run walk-forward backtest
    nvda-agent report        # regenerate report from a saved JSON snapshot

    nvda-agent --help        # full option reference
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from nvda_agent import __version__
from nvda_agent.config import settings

app = typer.Typer(
    name="nvda-agent",
    help=(
        "NVDA short-term trading research agent "
        "(educational/research use only – not financial advice)"
    ),
    add_completion=False,
    rich_markup_mode="rich",
)

console = Console()
err_console = Console(stderr=True, style="bold red")

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _status(msg: str) -> None:
    console.print(f"[cyan]▶[/cyan]  {msg}")


def _ok(msg: str) -> None:
    console.print(f"[green]✓[/green]  {msg}")


def _warn(msg: str) -> None:
    console.print(f"[yellow]⚠[/yellow]  {msg}")


def _print_forecast_summary(report: "AgentReport") -> None:  # type: ignore[name-defined]
    from nvda_agent.schemas import Bias

    f = report.forecast
    bias_color = {
        Bias.BULLISH: "green",
        Bias.BEARISH: "red",
        Bias.NEUTRAL: "yellow",
    }.get(f.bias_5d, "white")

    table = Table(title=f"{report.symbol} Forecast Summary", show_header=True)
    table.add_column("Metric", style="bold")
    table.add_column("Value")

    table.add_row("Current Price", f"${f.current_price:.2f}")
    table.add_row(
        "5-Day Bias",
        f"[{bias_color}]{f.bias_5d.value.upper()}[/{bias_color}] ({f.confidence_5d:.0%})",
    )
    table.add_row(
        "10-Day Bias",
        f"{f.bias_10d.value.upper()} ({f.confidence_10d:.0%})",
    )
    table.add_row("Target Friday Close", f"${f.target_friday_close:.2f}")
    table.add_row(
        "1σ Range", f"${f.friday_range_low:.2f} – ${f.friday_range_high:.2f}"
    )
    table.add_row(
        "Composite Score", f"{f.composite_score:+.3f}"
    )
    table.add_row("Bull Invalidation", f"${f.bull_invalidation:.2f}")
    table.add_row("Bear Invalidation", f"${f.bear_invalidation:.2f}")

    console.print()
    console.print(table)


def _print_backtest_summary(result: "BacktestResult") -> None:  # type: ignore[name-defined]
    table = Table(title="Backtest Results", show_header=True)
    table.add_column("Metric", style="bold")
    table.add_column("Value")

    table.add_row("Period", f"{result.start_date} → {result.end_date}")
    table.add_row("Weeks Tested", str(result.weeks_tested))
    table.add_row(
        "Directional Hit Rate (5d)",
        f"[{'green' if result.directional_hit_rate_5d > 0.5 else 'red'}]"
        f"{result.directional_hit_rate_5d:.1%}[/]",
    )
    table.add_row(
        "Mean Friday Close Error",
        f"${result.mean_close_error:.2f} ({result.mean_close_pct_error:.1%})",
    )
    table.add_row("Median Friday Close Error", f"${result.median_close_error:.2f}")

    console.print()
    console.print(table)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@app.command()
def run(
    symbol: str = typer.Option(settings.symbol, "--symbol", "-s", help="Ticker symbol"),
    output_dir: str = typer.Option(
        settings.report_dir, "--output", "-o", help="Directory for report output"
    ),
    backtest: bool = typer.Option(
        False, "--backtest", "-b", help="Include backtest in report"
    ),
    backtest_months: int = typer.Option(
        settings.backtest_months,
        "--backtest-months",
        "-m",
        help="Months of history for backtest (if --backtest)",
    ),
    save_json: bool = typer.Option(
        False, "--save-json", help="Also save report as JSON snapshot"
    ),
) -> None:
    """Fetch live market data, run the forecast engine, and save a Markdown report."""
    console.print(
        Panel.fit(
            f"[bold]nvda-agent v{__version__}[/bold]  –  {symbol}",
            subtitle="[dim]Educational/research use only[/dim]",
        )
    )

    from nvda_agent.market_data import OHLCVFetcher, OptionsChainFetcher, get_risk_free_rate
    from nvda_agent.market_data.ohlcv import fetch_context_bars
    from nvda_agent.options_analytics import enrich_chain, compute_max_pain, compute_gex
    from nvda_agent.technical import compute_signals, find_levels, classify_regime
    from nvda_agent.forecast import run_forecast
    from nvda_agent.strategy import suggest_strategies
    from nvda_agent.report import save_report
    from nvda_agent.schemas import AgentReport

    data_sources: list[str] = []

    # --- 1. OHLCV ---
    _status("Fetching OHLCV data…")
    try:
        daily_bars = OHLCVFetcher(symbol).fetch_multi_timeframe(lookback_days=252)
        daily = daily_bars.get(__import__("nvda_agent.schemas", fromlist=["Timeframe"]).Timeframe.DAILY, [])
        _ok(f"Daily bars: {len(daily)}")
        data_sources.append("yfinance (OHLCV)")
    except Exception as exc:
        err_console.print(f"OHLCV fetch failed: {exc}")
        raise typer.Exit(code=1) from exc

    if not daily:
        err_console.print("No daily bars returned – check symbol and network.")
        raise typer.Exit(code=1)

    current_price = daily[-1].close

    # --- 2. Context bars ---
    _status("Fetching context symbols (QQQ, SOXX, ^VIX)…")
    try:
        context = fetch_context_bars(lookback_days=252)
        _ok(f"Context bars: {', '.join(f'{k}={len(v)}' for k, v in context.items())}")
    except Exception as exc:  # noqa: BLE001
        _warn(f"Context fetch partial or failed: {exc}")
        context = {}

    # --- 3. Technical signals ---
    _status("Computing technical indicators…")
    from nvda_agent.schemas import Timeframe
    signals = compute_signals(daily)
    levels = find_levels(daily)
    _ok(f"Signals computed  |  {len(levels)} price levels identified")

    # --- 4. Market regime ---
    _status("Classifying market regime…")
    regime = classify_regime(
        context.get("QQQ", []),
        context.get("SOXX", []),
        context.get("^VIX", []),
    )
    _ok(
        f"Regime: QQQ={regime.qqq_trend}  SOXX={regime.soxx_trend}  "
        f"VIX={regime.vix_level:.1f}({regime.vix_regime})  "
        f"score={regime.regime_score:.2f}"
    )

    # --- 5. Options chain ---
    _status("Fetching options chain…")
    chain = None
    gex = None
    max_pain_result = None
    try:
        rfr = get_risk_free_rate()
        chain = OptionsChainFetcher(symbol).fetch()
        chain = enrich_chain(chain, risk_free_rate=rfr)
        _ok(
            f"Options: {len(chain.contracts)} contracts "
            f"across {len(chain.expirations)} expirations  "
            f"(IV enriched, rfr={rfr:.2%})"
        )
        data_sources.append("yfinance (options, free fallback)")

        max_pain_result = compute_max_pain(chain)
        if max_pain_result:
            _ok(f"Max pain: ${max_pain_result.max_pain_strike:.2f}")

        gex = compute_gex(chain)
        if gex:
            _ok(
                f"GEX: net=${gex.net_gex:.1f}M  "
                f"{'positive' if gex.is_positive_gamma else 'NEGATIVE'} gamma"
            )
    except Exception as exc:  # noqa: BLE001
        _warn(f"Options chain unavailable: {exc}  (forecast will use technical-only signals)")

    # --- 6. Forecast ---
    _status("Running forecast engine…")
    forecast = run_forecast(
        symbol=symbol,
        current_price=current_price,
        signals=signals,
        regime=regime,
        levels=levels,
        chain=chain,
        gex=gex,
        max_pain=max_pain_result,
    )
    _ok("Forecast complete")

    # --- 7. Strategy suggestions ---
    _status("Generating strategy proposals…")
    strategies = suggest_strategies(forecast, chain=chain, gex=gex)
    _ok(f"{len(strategies)} strategy proposals generated")

    # --- 8. Backtest (optional) ---
    backtest_result = None
    if backtest:
        _status(f"Running {backtest_months}-month backtest (technical-only)…")
        from nvda_agent.backtest import run_backtest

        try:
            backtest_result = run_backtest(symbol=symbol, months=backtest_months)
            _ok(
                f"Backtest: {backtest_result.weeks_tested} weeks  "
                f"hit_rate={backtest_result.directional_hit_rate_5d:.1%}  "
                f"mean_err=${backtest_result.mean_close_error:.2f}"
            )
            _print_backtest_summary(backtest_result)
        except Exception as exc:  # noqa: BLE001
            _warn(f"Backtest failed: {exc}")

    # --- 9. Assemble report ---
    now = datetime.now(tz=timezone.utc)
    report = AgentReport(
        generated_at=now,
        symbol=symbol,
        data_as_of=signals.as_of,
        forecast=forecast,
        strategies=strategies,
        backtest_summary=backtest_result,
        technical_signals=signals,
        market_regime=regime,
        gamma_exposure=gex,
        max_pain=max_pain_result,
        data_sources=data_sources,
    )

    # --- 10. Save report ---
    _status("Saving Markdown report…")
    report_path = save_report(report, output_dir=output_dir)
    _ok(f"Report saved → [bold]{report_path}[/bold]")

    if save_json:
        json_path = report_path.with_suffix(".json")
        json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        _ok(f"JSON snapshot → [bold]{json_path}[/bold]")

    _print_forecast_summary(report)


@app.command()
def backtest_cmd(
    symbol: str = typer.Option(settings.symbol, "--symbol", "-s"),
    months: int = typer.Option(
        settings.backtest_months, "--months", "-m", help="Months of history"
    ),
    output_dir: str = typer.Option(settings.report_dir, "--output", "-o"),
) -> None:
    """Run walk-forward backtest and save a backtest Markdown report."""
    console.print(Panel.fit(f"[bold]Backtest[/bold]  {symbol}  {months}m"))

    from nvda_agent.backtest import run_backtest
    from nvda_agent.schemas import (
        AgentReport,
        MarketRegime,
        TechnicalSignals,
    )
    from nvda_agent.market_data import OHLCVFetcher
    from nvda_agent.technical import compute_signals
    from nvda_agent.report import save_report
    from nvda_agent.schemas import Timeframe as TF

    _status(f"Fetching {months} months of daily data for {symbol}…")
    daily = OHLCVFetcher(symbol).fetch(TF.DAILY, lookback_days=months * 31 + 60)

    _status("Running walk-forward backtest…")
    try:
        result = run_backtest(symbol=symbol, months=months)
    except Exception as exc:
        err_console.print(f"Backtest failed: {exc}")
        raise typer.Exit(code=1) from exc

    _print_backtest_summary(result)

    # Minimal report for backtest-only output
    signals = compute_signals(daily)
    now = datetime.now(tz=timezone.utc)
    # Build a bare-minimum MarketRegime for the report shell
    from nvda_agent.technical import classify_regime
    from nvda_agent.market_data.ohlcv import fetch_context_bars
    context = fetch_context_bars(lookback_days=252)
    regime = classify_regime(
        context.get("QQQ", []), context.get("SOXX", []), context.get("^VIX", [])
    )

    from nvda_agent.forecast import run_forecast
    from nvda_agent.technical import find_levels
    levels = find_levels(daily)
    forecast = run_forecast(
        symbol=symbol,
        current_price=daily[-1].close,
        signals=signals,
        regime=regime,
        levels=levels,
    )
    from nvda_agent.strategy import suggest_strategies
    strategies = suggest_strategies(forecast)

    report = AgentReport(
        generated_at=now,
        symbol=symbol,
        data_as_of=signals.as_of,
        forecast=forecast,
        strategies=strategies,
        backtest_summary=result,
        technical_signals=signals,
        market_regime=regime,
        data_sources=["yfinance (OHLCV, free)"],
    )
    path = save_report(report, output_dir=output_dir)
    _ok(f"Backtest report saved → [bold]{path}[/bold]")


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(None, "--version", "-V", is_eager=True, help="Show version"),
) -> None:
    if version:
        console.print(f"nvda-agent {__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        console.print(ctx.get_help())


# Alias for pyproject.toml script entry
if __name__ == "__main__":
    app()
