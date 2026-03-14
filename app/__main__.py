"""python -m app  –  GammaMind CLI.

Commands:
    analyze       Full multi-signal analysis for a given horizon.
    weekly-close  Friday close range forecast (options-focused).
    research      Multi-agent LLM research pipeline (requires ANTHROPIC_API_KEY).
                  Falls back to deterministic pipeline if no API key is set.

Examples:
    python -m app analyze --ticker NVDA --horizon 10d
    python -m app analyze --ticker NVDA --horizon 5d --output reports/
    python -m app weekly-close --ticker NVDA
    python -m app weekly-close --ticker NVDA --json
    python -m app research --ticker NVDA --horizon 10d
    python -m app research --ticker NVDA --no-options --quiet
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from app import __version__
from app.orchestrator import AnalysisOrchestrator
from gamma_mind.agent import ResearchOrchestrator
from gamma_mind.agent.views import ResearchNote
from gamma_mind.compliance import RESEARCH_DISCLAIMER, STRATEGY_DISCLAIMER
from gamma_mind.config import settings
from gamma_mind.report.generator import save_report
from gamma_mind.schemas import ForecastResult, StrategyProposal

app = typer.Typer(
    name="app",
    help=(
        "GammaMind — options-aware equity research agent  |  "
        "python -m app <command> [options]  |  "
        "Educational/research use only — not financial advice."
    ),
    add_completion=False,
    rich_markup_mode="rich",
)

console = Console()
err_console = Console(stderr=True, style="bold red")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Horizon parsing
# ---------------------------------------------------------------------------


def _parse_horizon(horizon: str) -> int:
    """Parse a horizon string like '10d', '2w', '5' into calendar days.

    Supported formats:
        "5"   → 5 days
        "5d"  → 5 days
        "2w"  → 14 days
    """
    h = horizon.strip().lower()
    try:
        if h.endswith("w"):
            return int(h[:-1]) * 7
        if h.endswith("d"):
            return int(h[:-1])
        return int(h)
    except ValueError as exc:
        raise typer.BadParameter(
            f"Cannot parse horizon '{horizon}'. Use '5d', '10d', '2w', etc."
        ) from exc


# ---------------------------------------------------------------------------
# Rich output helpers
# ---------------------------------------------------------------------------


def _bias_style(bias: str) -> str:
    return {"bullish": "green", "bearish": "red", "neutral": "yellow"}.get(bias, "white")


def _print_banner(symbol: str, command: str) -> None:
    console.print(
        Panel.fit(
            f"[bold white]{symbol}[/bold white]  [dim]·[/dim]  "
            f"[cyan]{command}[/cyan]  [dim]·[/dim]  "
            f"[dim]GammaMind v{__version__}[/dim]",
            subtitle="[dim]Educational/research use only — not financial advice[/dim]",
        )
    )


def _print_disclaimer(text: str, *, title: str = "Disclaimer") -> None:
    console.print()
    console.print(
        Panel.fit(
            text,
            title=title,
            border_style="yellow",
        )
    )


def _print_forecast_table(forecast: ForecastResult, symbol: str) -> None:
    t = Table(
        title=f"[bold]{symbol} Forecast[/bold]",
        show_header=True,
        header_style="bold cyan",
    )
    t.add_column("Metric")
    t.add_column("Value", justify="right")
    t.add_column("Details")

    bc = _bias_style(forecast.bias_5d.value)
    t.add_row("Current Price", f"[white]${forecast.current_price:.2f}[/white]", "")
    t.add_row(
        "5-Day Bias",
        f"[{bc}]{forecast.bias_5d.value.upper()}[/{bc}]",
        f"confidence {forecast.confidence_5d:.0%}",
    )
    t.add_row(
        "10-Day Bias",
        f"{forecast.bias_10d.value.upper()}",
        f"confidence {forecast.confidence_10d:.0%}",
    )
    t.add_row("Target Friday Close", f"[bold]${forecast.target_friday_close:.2f}[/bold]", "")
    t.add_row(
        "1σ Range (~68%)",
        f"${forecast.friday_range_low:.2f} – ${forecast.friday_range_high:.2f}",
        "",
    )
    t.add_row(
        "2σ Range (~95%)",
        f"${forecast.friday_range_low_2s:.2f} – ${forecast.friday_range_high_2s:.2f}",
        "",
    )
    t.add_row("", "", "")
    t.add_row(
        "Composite Score",
        f"{forecast.composite_score:+.3f}",
        "−1 bearish ↔ +1 bullish",
    )
    t.add_row(
        "  Technical",
        f"{forecast.technical_score:+.3f}",
        f"weight {forecast.technical_weight:.0%}",
    )
    t.add_row(
        "  Options",
        f"{forecast.options_score:+.3f}",
        f"weight {forecast.options_weight:.0%}",
    )
    t.add_row(
        "  Regime",
        f"{forecast.regime_score:+.3f}",
        f"weight {forecast.regime_weight:.0%}",
    )
    t.add_row("", "", "")
    t.add_row(
        "Bull Invalidation",
        f"${forecast.bull_invalidation:.2f}",
        "close below → thesis broken",
    )
    t.add_row(
        "Bear Invalidation",
        f"${forecast.bear_invalidation:.2f}",
        "close above → thesis broken",
    )
    console.print()
    console.print(t)


def _print_key_levels(forecast: ForecastResult) -> None:
    if not forecast.key_levels:
        return
    t = Table(title="Key Levels", show_header=True, header_style="bold magenta")
    t.add_column("Price", justify="right")
    t.add_column("Type")
    t.add_column("Strength", justify="right")
    t.add_column("Description")
    for lvl in sorted(forecast.key_levels, key=lambda level: level.price):
        t.add_row(
            f"${lvl.price:.2f}",
            lvl.level_type.replace("_", " ").title(),
            f"{lvl.strength:.0%}",
            lvl.description,
        )
    console.print()
    console.print(t)


def _print_strategies(strategies: list[StrategyProposal]) -> None:
    if not strategies:
        return
    console.print()
    console.rule("[bold]Illustrative Strategy Setups[/bold]")
    _print_disclaimer(STRATEGY_DISCLAIMER, title="Strategy Disclaimer")
    for i, s in enumerate(strategies, 1):
        if s.avoid:
            console.print(
                f"  [yellow]{i}. AVOID {s.strategy_type.value.replace('_', ' ').upper()}[/yellow]"
            )
            if s.avoid_reason:
                console.print(f"     [dim]{s.avoid_reason}[/dim]")
        else:
            console.print(
                f"  [green]{i}. {s.strategy_type.value.replace('_', ' ').upper()}[/green]"
                f"  [dim]conviction {s.conviction:.0%}[/dim]"
            )
            console.print(f"     {s.rationale}")
    console.print()


def _print_bull_bear(forecast: ForecastResult) -> None:
    console.print()
    console.rule("[bold]Bull / Bear Case[/bold]")
    console.print(f"[green]Bull:[/green] {forecast.bull_case}")
    console.print(f"[red]Bear:[/red]  {forecast.bear_case}")
    if forecast.key_risks:
        console.print()
        console.print("[yellow]Key Risks:[/yellow]")
        for r in forecast.key_risks:
            console.print(f"  • {r}")
    console.print()


# ---------------------------------------------------------------------------
# Command: analyze
# ---------------------------------------------------------------------------


@app.command()
def analyze(
    ticker: str = typer.Option(..., "--ticker", "-t", help="Ticker symbol (e.g. NVDA)"),
    horizon: str = typer.Option(
        "10d", "--horizon", "-h", help="Forecast horizon: '5d', '10d', '2w'"
    ),
    output: str = typer.Option(
        settings.report_dir,
        "--output", "-o",
        help="Directory for Markdown report output",
    ),
    no_options: bool = typer.Option(
        False, "--no-options", help="Skip options chain (faster, technical-only)"
    ),
    save_json: bool = typer.Option(False, "--json", help="Also save JSON snapshot"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress table output"),
) -> None:
    """Full multi-signal analysis: technical + options + regime + forecast.

    Produces a Markdown report and prints a summary to the terminal.

    Examples:
        python -m app analyze --ticker NVDA --horizon 10d
        python -m app analyze --ticker NVDA --horizon 5d --no-options
        python -m app analyze --ticker NVDA --output ./reports --json
    """
    horizon_days = _parse_horizon(horizon)
    _print_banner(ticker, f"analyze  horizon={horizon}")

    console.print(
        f"[dim]Horizon: {horizon_days} calendar days  |  "
        f"Options: {'off' if no_options else 'on'}[/dim]\n"
    )

    try:
        orch = AnalysisOrchestrator()

        with console.status("[cyan]Running analysis pipeline…[/cyan]"):
            report = orch.run_analysis(
                symbol=ticker,
                horizon_days=horizon_days,
                include_options=not no_options,
            )

    except Exception as exc:
        err_console.print(f"\nAnalysis failed: {exc}")
        logger.exception("analyze command failed")
        raise typer.Exit(code=1) from exc

    if not quiet:
        _print_forecast_table(report.forecast, ticker)
        _print_key_levels(report.forecast)
        _print_strategies(report.strategies)
        _print_bull_bear(report.forecast)

    # Save Markdown report
    try:
        report_path = save_report(report, output_dir=output)
        console.print(f"[green]✓[/green] Report saved → [bold]{report_path}[/bold]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[yellow]⚠[/yellow] Could not save report: {exc}")

    if save_json:
        try:
            p = (
                Path(output)
                / f"{ticker}_{datetime.now(tz=UTC).strftime('%Y%m%d_%H%M')}.json"
            )
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            console.print(f"[green]✓[/green] JSON snapshot → [bold]{p}[/bold]")
        except Exception as exc:  # noqa: BLE001
            console.print(f"[yellow]⚠[/yellow] Could not save JSON: {exc}")


# ---------------------------------------------------------------------------
# Command: research (agent-based multi-specialist pipeline)
# ---------------------------------------------------------------------------


def _print_research_note(note: ResearchNote, symbol: str) -> None:
    """Print a ResearchNote as a Rich summary table."""
    _print_disclaimer(note.disclaimer, title="Research Disclaimer")

    # Executive summary
    if note.executive_summary:
        console.print()
        console.rule("[bold]Executive Summary[/bold]")
        for bullet in note.executive_summary:
            console.print(f"  [cyan]•[/cyan] {bullet}")

    # Consensus view table
    t = Table(
        title=f"[bold]{symbol} Research Note[/bold]",
        show_header=True,
        header_style="bold cyan",
    )
    t.add_column("Metric")
    t.add_column("Value", justify="right")
    t.add_column("Details")

    bc = _bias_style(note.consensus_bias)
    t.add_row(
        "Consensus Bias",
        f"[{bc}]{note.consensus_bias.upper()}[/{bc}]",
        f"confidence {note.confidence:.0%}",
    )
    t.add_row("Uncertainty", note.uncertainty_level.value, "")
    if note.friday_close_target:
        t.add_row("Friday Close Target", f"${note.friday_close_target:.2f}", "")
    if note.friday_close_range_low and note.friday_close_range_high:
        t.add_row(
            "Friday Range",
            f"${note.friday_close_range_low:.2f} – ${note.friday_close_range_high:.2f}",
            "~1σ",
        )
    t.add_row("", "", "")

    # Per-specialist views
    for view_attr, label in [
        ("technical_view", "Technical"),
        ("options_view", "Options"),
        ("macro_view", "Macro"),
    ]:
        view = getattr(note, view_attr, None)
        if view is not None:
            vc = _bias_style(view.bias)
            t.add_row(
                f"  {label} Analyst",
                f"[{vc}]{view.bias.upper()}[/{vc}]",
                f"{view.confidence:.0%} — {view.headline[:60]}",
            )
    t.add_row("", "", "")
    t.add_row("Total Tool Calls", str(note.total_tool_calls), "across all specialists")
    t.add_row("Model", note.model_used or "—", "")

    console.print()
    console.print(t)

    # Debate record if present
    if note.debate:
        console.print()
        console.rule("[bold yellow]Debate Resolution[/bold yellow]")
        console.print(f"[yellow]Resolution:[/yellow] {note.debate.resolution}")
        console.print(
            f"[dim]Confidence adjustment: {note.debate.confidence_adjustment:+.0%}[/dim]"
        )

    # Synthesis narrative
    if note.synthesis_narrative:
        console.print()
        console.rule("[bold]Synthesis[/bold]")
        console.print(note.synthesis_narrative)

    # Key uncertainties
    if note.key_uncertainties:
        console.print()
        console.rule("[bold]Key Uncertainties[/bold]")
        for u in note.key_uncertainties:
            console.print(f"  [yellow]•[/yellow] {u}")

    # Invalidation triggers
    if note.invalidation_triggers:
        console.print()
        console.rule("[bold]Invalidation Triggers[/bold]")
        for trigger in note.invalidation_triggers:
            console.print(f"  [red]•[/red] {trigger}")

    # Strategy suggestions
    if note.strategy_suggestions:
        console.print()
        console.rule("[bold]Illustrative Strategy Setups[/bold]")
        _print_disclaimer(note.strategy_disclaimer, title="Strategy Disclaimer")
        for i, s in enumerate(note.strategy_suggestions, 1):
            avoid = s.get("avoid", False)
            stype = s.get("strategy_type", "").replace("_", " ").upper()
            if avoid:
                console.print(f"  [yellow]{i}. AVOID {stype}[/yellow]")
                if s.get("avoid_reason"):
                    console.print(f"     [dim]{s['avoid_reason']}[/dim]")
            else:
                conviction = s.get("conviction", 0.5)
                console.print(
                    f"  [green]{i}. {stype}[/green]  [dim]conviction {conviction:.0%}[/dim]"
                )
                if s.get("rationale"):
                    console.print(f"     {s['rationale']}")


def _save_research_note_md(note: ResearchNote, output_dir: str, symbol: str) -> Path:
    """Save a ResearchNote as a Markdown file."""
    lines = [
        f"# {symbol} Research Note",
        f"*Generated: {datetime.now(tz=UTC).strftime('%Y-%m-%d %H:%M UTC')}*",
        f"*Model: {note.model_used}*",
        "",
        f"> **DISCLAIMER**: {note.disclaimer}",
        "",
        "## Executive Summary",
        *(f"- {b}" for b in note.executive_summary),
        "",
        f"**Consensus Bias:** {note.consensus_bias.upper()}  "
        f"**Confidence:** {note.confidence:.0%}  "
        f"**Uncertainty:** {note.uncertainty_level.value}",
        "",
    ]

    if note.friday_close_target:
        lines += [
            "## Forecast",
            f"- Friday Close Target: ${note.friday_close_target:.2f}",
        ]
        if note.friday_close_range_low and note.friday_close_range_high:
            lines.append(
                f"- Range (~1σ): ${note.friday_close_range_low:.2f} – "
                f"${note.friday_close_range_high:.2f}"
            )
        lines.append("")

    if note.synthesis_narrative:
        lines += ["## Synthesis", note.synthesis_narrative, ""]

    if note.debate:
        lines += [
            "## Debate Resolution",
            note.debate.resolution,
            f"*Confidence adjustment: {note.debate.confidence_adjustment:+.0%}*",
            "",
        ]

    if note.key_uncertainties:
        lines += ["## Key Uncertainties", *(f"- {u}" for u in note.key_uncertainties), ""]

    if note.invalidation_triggers:
        lines += [
            "## Invalidation Triggers",
            *(f"- {t}" for t in note.invalidation_triggers),
            "",
        ]

    if note.strategy_suggestions:
        lines += [
            "## Illustrative Strategy Setups",
            f"> **DISCLAIMER**: {note.strategy_disclaimer}",
            "",
        ]
        for idx, s in enumerate(note.strategy_suggestions, 1):
            stype = s.get("strategy_type", "strategy").replace("_", " ").upper()
            lines.append(f"### {idx}. {stype}")
            if s.get("avoid"):
                lines.append(f"- Status: Avoid")
                if s.get("avoid_reason"):
                    lines.append(f"- Reason: {s['avoid_reason']}")
            else:
                if s.get("rationale"):
                    lines.append(f"- Rationale: {s['rationale']}")
                if "conviction" in s:
                    lines.append(f"- Conviction: {s['conviction']:.0%}")
            lines.append("")

    lines += [
        "---",
        f"*{note.disclaimer or RESEARCH_DISCLAIMER}*",
    ]

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M")
    report_path = output / f"{symbol}_research_{ts}.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


@app.command()
def research(
    ticker: str = typer.Option(..., "--ticker", "-t", help="Ticker symbol (e.g. NVDA)"),
    horizon: str = typer.Option(
        "10d", "--horizon", "-h", help="Forecast horizon: '5d', '10d', '2w'"
    ),
    output: str = typer.Option(
        settings.report_dir,
        "--output", "-o",
        help="Directory for Markdown report output",
    ),
    no_options: bool = typer.Option(
        False, "--no-options", help="Skip options analysis (faster)"
    ),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress table output"),
) -> None:
    """Multi-agent research pipeline: specialist LLM analysts + synthesis.

    Requires ANTHROPIC_API_KEY in environment or .env file.
    Falls back to the deterministic pipeline (same as 'analyze') if no key is set.

    Examples:
        python -m app research --ticker NVDA --horizon 10d
        python -m app research --ticker NVDA --no-options --quiet
        python -m app research --ticker NVDA --output ./reports
    """
    horizon_days = _parse_horizon(horizon)
    mode = "agent" if settings.anthropic_api_key else "pipeline (no ANTHROPIC_API_KEY)"
    _print_banner(ticker, f"research  horizon={horizon}  mode={mode}")

    if not settings.anthropic_api_key:
        console.print(
            "[yellow]⚠[/yellow]  No ANTHROPIC_API_KEY found — "
            "running deterministic pipeline fallback.\n"
            "[dim]Set ANTHROPIC_API_KEY in your .env to enable agent mode.[/dim]\n"
        )

    try:
        orch = ResearchOrchestrator.from_env()
        with console.status("[cyan]Running research pipeline…[/cyan]"):
            note = orch.research(
                symbol=ticker,
                horizon_days=horizon_days,
                include_options=not no_options,
            )
    except Exception as exc:
        err_console.print(f"\nResearch failed: {exc}")
        logger.exception("research command failed")
        raise typer.Exit(code=1) from exc

    if not quiet:
        _print_research_note(note, ticker)

    # Save Markdown report
    try:
        report_path = _save_research_note_md(note, output, ticker)
        console.print(f"\n[green]✓[/green] Report saved → [bold]{report_path}[/bold]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[yellow]⚠[/yellow] Could not save report: {exc}")


# ---------------------------------------------------------------------------
# Command: weekly-close
# ---------------------------------------------------------------------------


@app.command(name="weekly-close")
def weekly_close(
    ticker: str = typer.Option(..., "--ticker", "-t", help="Ticker symbol (e.g. NVDA)"),
    output: str = typer.Option(
        settings.report_dir, "--output", "-o", help="Directory for report output"
    ),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress table output"),
) -> None:
    """Friday close range forecast using options structure + technicals.

    Focused, fast analysis specifically targeting this week's Friday expiration:
        • Max pain pull
        • Call wall ceiling / put wall floor
        • GEX regime (positive = pin, negative = amplify)
        • 1σ and 2σ expected-move bands
        • Key invalidation levels

    Examples:
        python -m app weekly-close --ticker NVDA
        python -m app weekly-close --ticker NVDA --output ./reports
    """
    _print_banner(ticker, "weekly-close")

    try:
        orch = AnalysisOrchestrator()
        with console.status("[cyan]Running weekly close forecast…[/cyan]"):
            forecast = orch.run_weekly_close_forecast(ticker)
    except Exception as exc:
        err_console.print(f"\nWeekly-close forecast failed: {exc}")
        logger.exception("weekly-close command failed")
        raise typer.Exit(code=1) from exc

    if not quiet:
        _print_forecast_table(forecast, ticker)

        # Extra: options structure summary if available
        console.print()
        console.rule("[bold]Options Structure Notes[/bold]")
        for risk in forecast.key_risks:
            console.print(f"  [yellow]•[/yellow] {risk}")
        _print_bull_bear(forecast)

    console.print(
        f"\n[dim]Run [bold]python -m app analyze --ticker {ticker}[/bold] for the full report "
        f"including strategy proposals and backtest summary.[/dim]"
    )


# ---------------------------------------------------------------------------
# Command group: doctor
# ---------------------------------------------------------------------------

doctor = typer.Typer(
    name="doctor",
    help="Diagnose system configuration and connectivity.",
    add_completion=False,
)
app.add_typer(doctor, name="doctor")


@doctor.command(name="llm")
def doctor_llm(
    model: str = typer.Option(
        "",
        "--model", "-m",
        help="Model name to use for capability check (default: reads AGENT_SPECIALIST_MODEL).",
    ),
    skip_capabilities: bool = typer.Option(
        False,
        "--skip-capabilities",
        help="Skip the tool-use capability probe (faster, no token cost).",
    ),
) -> None:
    """Verify LLM provider configuration, authentication, and tool-use capabilities.

    Reads provider settings from your .env file and runs two checks:

    \\b
    1. Auth check   — sends a minimal request to confirm the API key is valid.
    2. Capabilities — sends a tiny tool-use probe to confirm the model supports
                      function/tool calling (required for agent mode).

    Examples:
        python -m app doctor llm
        python -m app doctor llm --model gpt-4o
        python -m app doctor llm --skip-capabilities
    """
    from gamma_mind.agent.llm_provider import (
        AnthropicLLMProvider,
        OpenAICompatibleLLMProvider,
        build_llm_provider_from_settings,
    )

    console.print()
    console.rule("[bold cyan]LLM Provider Diagnostics[/bold cyan]")

    # ── 1. Configuration summary ──────────────────────────────────────
    t = Table(title="Configuration", show_header=True, header_style="bold cyan")
    t.add_column("Setting")
    t.add_column("Value")

    provider_type = settings.llm_provider or "(auto-detect)"
    base_url = settings.llm_base_url or "(none)"
    api_key_generic = settings.llm_api_key
    api_key_anthropic = settings.anthropic_api_key
    api_key_openai = settings.openai_api_key
    openai_base_url = settings.openai_base_url or "(none)"

    def _mask(key: str) -> str:
        if not key:
            return "[dim](not set)[/dim]"
        return f"[green]{'*' * 8}{key[-4:]}[/green]"

    active_key = api_key_generic or api_key_openai or api_key_anthropic
    active_key_source = (
        "LLM_API_KEY" if api_key_generic else
        "OPENAI_API_KEY" if api_key_openai else
        "ANTHROPIC_API_KEY" if api_key_anthropic else
        "(none)"
    )

    t.add_row("LLM_PROVIDER", provider_type)
    t.add_row("LLM_BASE_URL", base_url)
    t.add_row("OPENAI_BASE_URL", openai_base_url)
    t.add_row("API key source", active_key_source)
    t.add_row("API key", _mask(active_key))
    t.add_row("LLM_TIMEOUT", f"{settings.llm_timeout}s")
    t.add_row("LLM_MAX_RETRIES", str(settings.llm_max_retries))
    t.add_row("Orchestrator model", settings.agent_orchestrator_model)
    t.add_row("Specialist model", settings.agent_specialist_model)
    console.print(t)

    # ── 2. Build provider ─────────────────────────────────────────────
    console.print()
    provider = build_llm_provider_from_settings(settings)

    if provider is None:
        console.print(
            "[yellow]⚠[/yellow]  No LLM credentials configured — "
            "agent mode will fall back to the deterministic pipeline.\n\n"
            "[dim]To enable agent mode, set one of:\n"
            "  ANTHROPIC_API_KEY=sk-ant-...            (Anthropic Claude)\n"
            "  OPENAI_API_KEY=sk-...                   (OpenAI)\n"
            "  LLM_PROVIDER=openai_compatible LLM_BASE_URL=http://localhost:11434/v1 LLM_API_KEY=ollama  (local)\n"
            "in your .env file.[/dim]"
        )
        raise typer.Exit(code=0)

    ptype = (
        "Anthropic" if isinstance(provider, AnthropicLLMProvider) else
        "OpenAI-compatible" if isinstance(provider, OpenAICompatibleLLMProvider) else
        type(provider).__name__
    )
    console.print(f"[green]✓[/green]  Provider built: [bold]{ptype}[/bold]")

    # ── 3. Auth check ─────────────────────────────────────────────────
    console.print()
    console.print("[cyan]Checking authentication…[/cyan]")
    with console.status("[cyan]Sending auth probe…[/cyan]"):
        ok, msg = provider.verify_auth()  # type: ignore[attr-defined]

    if ok:
        console.print(f"[green]✓[/green]  Auth: {msg}")
    else:
        console.print(f"[red]✗[/red]  Auth failed: {msg}")
        console.print(
            "\n[dim]Check that your API key is correct and the endpoint is reachable.[/dim]"
        )
        raise typer.Exit(code=1)

    # ── 4. Capabilities check ─────────────────────────────────────────
    if not skip_capabilities:
        check_model = model or settings.agent_specialist_model
        console.print()
        console.print(f"[cyan]Checking tool-use capabilities for model [bold]{check_model}[/bold]…[/cyan]")
        with console.status("[cyan]Sending capability probe…[/cyan]"):
            cap_ok, cap_msg = provider.verify_capabilities(check_model)  # type: ignore[attr-defined]

        if cap_ok:
            console.print(f"[green]✓[/green]  Capabilities: {cap_msg}")
        else:
            console.print(f"[red]✗[/red]  Capabilities: {cap_msg}")
            console.print(
                "\n[dim]The model may not support tool/function calling. "
                "Agent mode requires tool-use support. "
                "Try a different model with --model.[/dim]"
            )
            raise typer.Exit(code=1)

    console.print()
    console.print("[bold green]✓  All checks passed — agent mode is ready.[/bold green]")
    console.print(
        f"\n[dim]Run [bold]python -m app research --ticker NVDA[/bold] to start an LLM research session.[/dim]"
    )


# ---------------------------------------------------------------------------
# Version flag
# ---------------------------------------------------------------------------


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool | None = typer.Option(
        None, "--version", "-V", is_eager=True, help="Show version and exit."
    ),
) -> None:
    if version:
        console.print(f"GammaMind v{__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        console.print(ctx.get_help())


# ---------------------------------------------------------------------------
# python -m app entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app()
