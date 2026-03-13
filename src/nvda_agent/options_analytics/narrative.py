"""Markdown narrative generator for the options analysis surface.

generate_options_narrative(surface) → Markdown string

The narrative is structured for human readability and LLM consumption:
  - Executive summary (gamma regime, wall structure, max pain)
  - Per-expiration breakdown (max pain, walls, top OI strikes)
  - Gamma exposure detail (when available)
  - Data quality caveats (when gamma is partial or unavailable)
"""

from __future__ import annotations

from typing import Optional

from .surface import OptionsAnalysisSurface


def generate_options_narrative(surface: OptionsAnalysisSurface) -> str:
    """Generate a Markdown narrative summarising the options analysis surface.

    Args:
        surface: Output of ``build_surface()``.

    Returns:
        Multi-section Markdown string ready for a report or LLM context window.
    """
    lines: list[str] = []

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    lines.append(f"## Options Analysis: {surface.symbol}")
    lines.append(f"*Snapshot: {surface.as_of.strftime('%Y-%m-%d %H:%M UTC')}  "
                 f"· Underlying: ${surface.underlying_price:.2f}*")
    lines.append("")

    if not surface.expirations_analysed:
        lines.append("*No options data available after normalization.*")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Executive summary
    # ------------------------------------------------------------------
    lines.append("### Executive Summary")
    lines.append("")

    # Nearest expiry walls → frame the range
    nearest_key = str(surface.nearest_expiry) if surface.nearest_expiry else None
    if nearest_key and nearest_key in surface.walls_by_expiry:
        walls = surface.walls_by_expiry[nearest_key]
        call_pct = (walls.call_wall_strike - surface.underlying_price) / surface.underlying_price * 100
        put_pct = (surface.underlying_price - walls.put_wall_strike) / surface.underlying_price * 100
        lines.append(
            f"**Near-term range** (exp {nearest_key}): "
            f"call wall ${walls.call_wall_strike:.0f} ({call_pct:+.1f}%) / "
            f"put wall ${walls.put_wall_strike:.0f} ({put_pct:+.1f}%)"
        )

    # Max pain for nearest expiry
    if nearest_key and nearest_key in surface.max_pain_by_expiry:
        mp = surface.max_pain_by_expiry[nearest_key]
        mp_pct = (mp.max_pain_strike - surface.underlying_price) / surface.underlying_price * 100
        lines.append(
            f"**Max pain** ({nearest_key}): ${mp.max_pain_strike:.0f} "
            f"({mp_pct:+.1f}% from spot)"
        )

    # GEX regime
    gex = surface.gamma_exposure
    if gex is not None:
        regime = "positive-gamma (pinning / mean-reversion)" if gex.is_positive_gamma else "negative-gamma (trend amplification)"
        lines.append(
            f"**GEX regime**: {regime}  ·  "
            f"Net GEX ${gex.net_gex:.1f}M  ·  "
            f"Squeeze risk {gex.gamma_squeeze_risk:.0%}"
        )
        if gex.gamma_flip_level:
            flip_pct = (gex.gamma_flip_level - surface.underlying_price) / surface.underlying_price * 100
            lines.append(
                f"**Gamma flip level**: ${gex.gamma_flip_level:.2f} ({flip_pct:+.1f}% from spot)"
            )
    else:
        lines.append(f"**GEX regime**: *{surface.gamma_availability_note}*")

    lines.append("")

    # ------------------------------------------------------------------
    # Data quality callout (when not full gamma coverage)
    # ------------------------------------------------------------------
    if surface.gamma_availability != "full":
        lines.append("> **Data quality note**")
        lines.append(f"> {surface.gamma_availability_note}")
        lines.append("")

    # ------------------------------------------------------------------
    # Per-expiration breakdown
    # ------------------------------------------------------------------
    lines.append("### Per-Expiration Breakdown")
    lines.append("")

    for exp in surface.expirations_analysed:
        exp_key = str(exp)
        lines.append(f"#### Expiry {exp_key}")

        # Max pain
        if exp_key in surface.max_pain_by_expiry:
            mp = surface.max_pain_by_expiry[exp_key]
            mp_pct = (mp.max_pain_strike - surface.underlying_price) / surface.underlying_price * 100
            lines.append(f"- **Max pain**: ${mp.max_pain_strike:.0f} ({mp_pct:+.1f}% from spot)")
        else:
            lines.append("- **Max pain**: insufficient data")

        # Walls
        if exp_key in surface.walls_by_expiry:
            w = surface.walls_by_expiry[exp_key]
            lines.append(
                f"- **Call wall**: ${w.call_wall_strike:.0f} (OI {w.call_wall_oi:,})  "
                f"**Put wall**: ${w.put_wall_strike:.0f} (OI {w.put_wall_oi:,})"
            )
            lines.append(f"- **C/P OI ratio**: {w.call_put_oi_ratio:.2f}  —  {w.interpretation}")
        else:
            lines.append("- **Walls**: insufficient data")

        # Concentration top-5
        if exp_key in surface.concentration_by_expiry:
            conc = surface.concentration_by_expiry[exp_key]
            if conc.top_oi_strikes:
                top_str = "  ".join(
                    f"${s:.0f} ({oi:,})" for s, oi in conc.top_oi_strikes[:5]
                )
                lines.append(f"- **Top OI strikes**: {top_str}")
            if conc.top_volume_strikes:
                vol_str = "  ".join(
                    f"${s:.0f} ({v:,})" for s, v in conc.top_volume_strikes[:5]
                )
                lines.append(f"- **Top volume strikes**: {vol_str}")

        lines.append("")

    # ------------------------------------------------------------------
    # Gamma exposure detail
    # ------------------------------------------------------------------
    if gex is not None:
        lines.append("### Gamma Exposure Detail")
        lines.append("")
        lines.append(f"| Metric | Value |")
        lines.append(f"|--------|-------|")
        lines.append(f"| Net GEX | ${gex.net_gex:.1f}M |")
        lines.append(f"| Call GEX | ${gex.total_call_gex:.1f}M |")
        lines.append(f"| Put GEX | ${gex.total_put_gex:.1f}M |")
        lines.append(f"| Gamma flip | {'${:.2f}'.format(gex.gamma_flip_level) if gex.gamma_flip_level else 'N/A'} |")
        lines.append(f"| Largest +γ strike | {'${:.0f}'.format(gex.largest_positive_gamma_strike) if gex.largest_positive_gamma_strike else 'N/A'} |")
        lines.append(f"| Largest −γ strike | {'${:.0f}'.format(gex.largest_negative_gamma_strike) if gex.largest_negative_gamma_strike else 'N/A'} |")
        lines.append(f"| Squeeze risk | {gex.gamma_squeeze_risk:.0%} |")
        lines.append(f"| Data coverage | {gex.gamma_availability} ({gex.gamma_contracts_used}/{gex.gamma_contracts_total} contracts) |")
        lines.append("")

    # ------------------------------------------------------------------
    # Normalization summary
    # ------------------------------------------------------------------
    if surface.normalization_report is not None:
        rpt = surface.normalization_report
        if rpt.contracts_removed > 0 or rpt.contracts_merged > 0 or rpt.zero_iv_count > 0:
            lines.append("### Chain Normalization Notes")
            lines.append("")
            if rpt.contracts_removed > 0:
                lines.append(f"- {rpt.contracts_removed} contract(s) dropped (invalid bid/ask).")
            if rpt.contracts_merged > 0:
                lines.append(f"- {rpt.contracts_merged} duplicate contract(s) merged.")
            if rpt.zero_iv_count > 0:
                lines.append(
                    f"- {rpt.zero_iv_count} contract(s) have IV=0.0 and cannot be BS-enriched."
                )
            lines.append("")

    return "\n".join(lines)
