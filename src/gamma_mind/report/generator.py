"""Enhanced GammaMind research report generator.

Every section is labeled with its epistemic status so readers can tell
exactly what type of claim they are reading:

    [FACT]      – directly observed market data; values reported by the provider
    [INFERENCE] – derived analysis, signal interpretations, or model outputs
    [STRATEGY]  – illustrative strategy setup; NOT FINANCIAL ADVICE

Usage
─────
    from gamma_mind.report.generator import generate_report, save_report
    md = generate_report(report)
    path = save_report(report, output_dir="reports/")
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from gamma_mind.compliance import RESEARCH_DISCLAIMER, STRATEGY_DISCLAIMER
from gamma_mind.schemas import (
    AgentReport,
    Bias,
    GammaExposure,
    MarketRegime,
    MaxPainResult,
    StrategyProposal,
    StrategyType,
    TechnicalSignals,
    WallsAnalysis,
)

logger = __import__("logging").getLogger(__name__)

# ============================================================
# Formatting helpers
# ============================================================


def _f2(v: Optional[float], prefix: str = "") -> str:
    return f"{prefix}{v:.2f}" if v is not None else "—"


def _f1(v: Optional[float]) -> str:
    return f"{v:.1f}" if v is not None else "—"


def _f3(v: Optional[float]) -> str:
    return f"{v:+.3f}" if v is not None else "—"


def _pct(v: Optional[float]) -> str:
    return f"{v:.0%}" if v is not None else "—"


def _dollar(v: Optional[float]) -> str:
    return f"${v:.2f}" if v is not None else "—"


def _dt(dt: Optional[datetime]) -> str:
    if dt is None:
        return "—"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.strftime("%Y-%m-%d %H:%M UTC")


def _div() -> str:
    return "\n---"


def _sec(n: str | int, title: str, tag: str) -> str:
    return f"\n## {n}. {title.upper()}  ·  `[{tag}]`"


def _subsec(title: str, tag: str) -> str:
    return f"\n### {title}  ·  `[{tag}]`"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    sep = "|" + "---|" * len(headers)
    lines = ["| " + " | ".join(headers) + " |", sep]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _bullet(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def _blockquote(text: str) -> str:
    return "\n".join(f"> {line}" for line in text.splitlines())


# ============================================================
# Interpretive helpers (INFERENCE logic)
# ============================================================


def _ema_stack(sig: TechnicalSignals) -> str:
    e9, e21, e50, e200 = sig.ema_9, sig.ema_21, sig.ema_50, sig.ema_200
    if any(v is None for v in [e9, e21, e50]):
        return "Insufficient EMA data."
    if e9 > e21 > e50:  # type: ignore[operator]
        tail = " Above EMA 200 — long-term trend intact." if (e200 and e50 > e200) else ""  # type: ignore[operator]
        return f"EMA stack **bullishly ordered** (9 > 21 > 50) — short-term uptrend intact.{tail}"
    if e9 < e21 < e50:  # type: ignore[operator]
        tail = " Below EMA 200 — confirmed downtrend." if (e200 and e50 < e200) else ""  # type: ignore[operator]
        return f"EMA stack **bearishly ordered** (9 < 21 < 50) — downtrend in control.{tail}"
    return "EMA stack is **mixed** — trend transition or consolidation phase."


def _rsi_reading(sig: TechnicalSignals) -> str:
    rsi = sig.rsi_14
    if rsi is None:
        return "RSI not available."
    if rsi >= 75:
        return f"RSI {rsi:.1f} — **strongly overbought**; elevated mean-reversion risk."
    if rsi >= 60:
        return f"RSI {rsi:.1f} — elevated but not overbought; bullish momentum."
    if rsi <= 25:
        return f"RSI {rsi:.1f} — **strongly oversold**; elevated bounce risk."
    if rsi <= 40:
        return f"RSI {rsi:.1f} — bearish momentum but not deeply oversold."
    return f"RSI {rsi:.1f} — neutral zone; no extreme reading."


def _macd_reading(sig: TechnicalSignals) -> str:
    if sig.macd is None or sig.macd_signal is None:
        return "MACD data not available."
    macd_line = sig.macd
    hist = sig.macd_hist or 0.0
    cross = "above signal line" if macd_line > sig.macd_signal else "below signal line"
    hist_dir = "expanding" if abs(hist) > 0.05 else "contracting"
    sentiment = "bullish" if macd_line > sig.macd_signal else "bearish"
    return (
        f"MACD ({macd_line:.3f}) is {cross} — {sentiment} momentum. "
        f"Histogram {hist:+.3f} ({hist_dir})."
    )


def _bb_position(sig: TechnicalSignals) -> str:
    if sig.bb_upper is None or sig.bb_lower is None or sig.bb_mid is None:
        return "Bollinger Band data not available."
    price = sig.close
    width_pct = (sig.bb_upper - sig.bb_lower) / sig.bb_mid * 100
    if price > sig.bb_upper:
        return (
            f"Price (${price:.2f}) **above upper BB** (${sig.bb_upper:.2f}) — "
            f"extended; mean-reversion risk. Band width: {width_pct:.1f}%."
        )
    if price < sig.bb_lower:
        return (
            f"Price (${price:.2f}) **below lower BB** (${sig.bb_lower:.2f}) — "
            f"oversold; potential snap-back. Band width: {width_pct:.1f}%."
        )
    pct_from_mid = (price - sig.bb_mid) / sig.bb_mid * 100
    side = "above" if pct_from_mid > 0 else "below"
    return (
        f"Price (${price:.2f}) is {abs(pct_from_mid):.1f}% {side} BB midline "
        f"(${sig.bb_mid:.2f}). Band width: {width_pct:.1f}%."
    )


def _stoch_reading(sig: TechnicalSignals) -> str:
    k = sig.stoch_k
    if k is None:
        return "Stochastic data not available."
    if k >= 80:
        return f"Stochastic %K {k:.1f} — **overbought** territory."
    if k <= 20:
        return f"Stochastic %K {k:.1f} — **oversold** territory."
    return f"Stochastic %K {k:.1f} — neutral range."


def _regime_interpretation(regime: MarketRegime) -> str:
    parts: list[str] = []
    trends = {regime.qqq_trend, regime.soxx_trend}
    if trends == {"uptrend"}:
        parts.append("Both QQQ and SOXX are in uptrends — broad tech and semi risk-on.")
    elif trends == {"downtrend"}:
        parts.append("Both QQQ and SOXX are in downtrends — broad tech risk-off.")
    elif "uptrend" in trends and "downtrend" in trends:
        parts.append("QQQ and SOXX are diverging — sector rotation in progress.")
    else:
        parts.append("Tech and semi benchmarks are in a mixed/sideways regime.")

    vix = regime.vix_level
    if vix < 15:
        parts.append(f"VIX {vix:.1f} is low — complacency; options pricing is cheap.")
    elif vix < 25:
        parts.append(f"VIX {vix:.1f} is normal — balanced risk environment.")
    elif vix < 35:
        parts.append(f"VIX {vix:.1f} is elevated — market stress; prefer defined-risk trades.")
    else:
        parts.append(f"VIX {vix:.1f} is high — crisis-level volatility; extreme caution warranted.")

    score = regime.regime_score
    if score > 0.4:
        parts.append(f"Composite regime score {score:+.2f} — strong risk-on backdrop.")
    elif score > 0.1:
        parts.append(f"Composite regime score {score:+.2f} — mild risk-on backdrop.")
    elif score < -0.4:
        parts.append(f"Composite regime score {score:+.2f} — strong risk-off backdrop.")
    elif score < -0.1:
        parts.append(f"Composite regime score {score:+.2f} — mild risk-off backdrop.")
    else:
        parts.append(f"Composite regime score {score:+.2f} — regime is neutral.")
    return "  ".join(parts)


def _gex_interpretation(gex: GammaExposure) -> str:
    if gex.is_positive_gamma:
        base = (
            f"Net GEX ${gex.net_gex:+.1f}M — dealers are **long gamma** (positive regime). "
            "Market-makers sell into strength and buy weakness → **pinning / mean-reversion** dynamic."
        )
    else:
        base = (
            f"Net GEX ${gex.net_gex:+.1f}M — dealers are **short gamma** (negative regime). "
            "Dealers must chase directional moves → **trend amplification** dynamic."
        )
    risk = gex.gamma_squeeze_risk
    if risk >= 0.7:
        squeeze = f"  Squeeze risk **{risk:.0%}** — HIGH; a sustained rally could force rapid dealer covering."
    elif risk >= 0.4:
        squeeze = f"  Squeeze risk **{risk:.0%}** — MODERATE; watch for accelerating moves above key strikes."
    else:
        squeeze = f"  Squeeze risk {risk:.0%} — LOW."
    return base + squeeze


def _walls_interpretation(walls: WallsAnalysis, spot: float) -> str:
    call_dist_pct = (walls.call_wall_strike - spot) / spot * 100
    put_dist_pct = (spot - walls.put_wall_strike) / spot * 100
    cp = walls.call_put_oi_ratio
    parts = [
        f"Call wall ${walls.call_wall_strike:.0f} ({call_dist_pct:+.1f}% from spot) "
        "acts as dealer ceiling — hedging activity caps upside near this level.",
        f"Put wall ${walls.put_wall_strike:.0f} ({put_dist_pct:+.1f}% from spot) "
        "acts as a dealer floor — hedging pressure supports price near this level.",
    ]
    if cp > 1.5:
        parts.append(f"C/P OI ratio {cp:.2f} — call-heavy positioning; mild bullish lean in dealer book.")
    elif cp < 0.7:
        parts.append(f"C/P OI ratio {cp:.2f} — put-heavy positioning; defensive/bearish dealer positioning.")
    else:
        parts.append(f"C/P OI ratio {cp:.2f} — balanced open interest; no strong directional tilt.")
    return "  ".join(parts)


def _pinning_zone_text(
    mp: Optional[MaxPainResult],
    walls: Optional[WallsAnalysis],
    oi_wc: Optional[float],
    spot: float,
) -> str:
    signals: list[tuple[str, float]] = []
    if mp:
        signals.append(("Max pain", mp.max_pain_strike))
    if walls:
        mid = (walls.call_wall_strike + walls.put_wall_strike) / 2
        signals.append(("OI midpoint (walls)", mid))
    if oi_wc:
        signals.append(("OI-weighted close", oi_wc))

    if not signals:
        return "Insufficient options data to estimate a pinning zone."

    values = [v for _, v in signals]
    centre = sum(values) / len(values)
    spread = max(values) - min(values)

    # Convergence: tight spread → high confidence pin
    spot_dist_pct = abs(centre - spot) / spot * 100
    if spread < spot * 0.02:
        confidence = "**HIGH** — signals converge tightly"
    elif spread < spot * 0.05:
        confidence = "**MODERATE** — signals broadly aligned"
    else:
        confidence = "**LOW** — signals diverge; wide uncertainty range"

    rows = [[name, f"${val:.2f}"] for name, val in signals]
    rows.append(["**Estimated centre**", f"**${centre:.2f}**"])
    rows.append(["Convergence confidence", confidence])

    table = _table(["Signal", "Price"], rows)

    if walls:
        zone_str = f"${walls.put_wall_strike:.0f} – ${walls.call_wall_strike:.0f}"
        zone_note = (
            f"\n**Structural zone** (put wall → call wall): **{zone_str}**  "
            f"({(walls.call_wall_strike - walls.put_wall_strike) / spot * 100:.1f}% wide)"
        )
    else:
        zone_note = ""

    dist_note = f"\nEstimated centre is {spot_dist_pct:.1f}% {'above' if centre > spot else 'below'} current spot."
    return table + zone_note + dist_note


def _bias_sub_scores(report: AgentReport) -> str:
    f = report.forecast
    rows = [
        ["Technical", _f3(f.technical_score), _pct(f.technical_weight), _tech_score_label(f.technical_score)],
        ["Options",   _f3(f.options_score),   _pct(f.options_weight),   _options_score_label(f.options_score)],
        ["Regime",    _f3(f.regime_score),     _pct(f.regime_weight),    _regime_score_label(f.regime_score)],
        ["**Composite**", f"**{_f3(f.composite_score)}**", "100%", _composite_label(f.composite_score)],
    ]
    return _table(["Component", "Score (−1→+1)", "Weight", "Reading"], rows)


def _tech_score_label(v: Optional[float]) -> str:
    if v is None:
        return "—"
    if v > 0.4:
        return "Strong bullish momentum"
    if v > 0.1:
        return "Mild bullish lean"
    if v < -0.4:
        return "Strong bearish momentum"
    if v < -0.1:
        return "Mild bearish lean"
    return "Neutral"


def _options_score_label(v: Optional[float]) -> str:
    if v is None:
        return "—"
    if v > 0.3:
        return "Options structure bullish"
    if v > 0.1:
        return "Mild bullish OI structure"
    if v < -0.3:
        return "Options structure bearish"
    if v < -0.1:
        return "Mild bearish OI structure"
    return "Neutral"


def _regime_score_label(v: Optional[float]) -> str:
    if v is None:
        return "—"
    if v > 0.5:
        return "Risk-on macro backdrop"
    if v > 0.1:
        return "Mildly risk-on"
    if v < -0.5:
        return "Risk-off macro backdrop"
    if v < -0.1:
        return "Mildly risk-off"
    return "Neutral macro"


def _composite_label(v: Optional[float]) -> str:
    if v is None:
        return "—"
    if v > 0.4:
        return "**BULLISH — high conviction**"
    if v > 0.15:
        return "**BULLISH — moderate conviction**"
    if v < -0.4:
        return "**BEARISH — high conviction**"
    if v < -0.15:
        return "**BEARISH — moderate conviction**"
    return "**NEUTRAL**"


def _confidence_bar(confidence: float, width: int = 10) -> str:
    filled = round(confidence * width)
    return "█" * filled + "░" * (width - filled) + f"  {confidence:.0%}"


def _friday_range_basis(report: AgentReport) -> str:
    f = report.forecast
    sig = report.technical_signals
    chain = None  # chain not in AgentReport, use ATR as indicator
    atr = sig.atr_14
    spot = f.current_price
    half_range = (f.friday_range_high - f.friday_range_low) / 2
    if spot > 0:
        expected_move_pct = half_range / spot * 100
    else:
        expected_move_pct = 0.0
    basis = f"Expected 1σ half-move: ${half_range:.2f} ({expected_move_pct:.1f}% of spot)."
    if atr:
        basis += f"  ATR-14: ${atr:.2f} ({atr / spot * 100:.1f}% of spot)."
    return basis


# ============================================================
# Section builders
# ============================================================


def _header(report: AgentReport) -> str:
    from gamma_mind import __version__
    return (
        f"# {report.symbol} — Research Report  ·  {_dt(report.generated_at)}\n\n"
        f"> **DISCLAIMER**: {report.disclaimer}\n\n"
        f"> *Report generated by gamma-mind v{__version__}. "
        "Section tags: `[FACT]` = observed data · `[INFERENCE]` = model/analysis · "
        "`[STRATEGY]` = illustrative setup (NOT FINANCIAL ADVICE)*"
    )


def _snapshot(report: AgentReport) -> str:
    f = report.forecast
    sig = report.technical_signals
    lines = ["\n## SNAPSHOT\n"]
    lines.append(
        _table(
            ["Field", "Value"],
            [
                ["Symbol", report.symbol],
                ["Current Price", f"**{_dollar(f.current_price)}**"],
                ["Data as of", _dt(report.data_as_of)],
                ["Generated at", _dt(report.generated_at)],
                ["5-Day Bias", f"**{f.bias_5d.value.upper()}** ({_pct(f.confidence_5d)} confidence)"],
                ["10-Day Bias", f"**{f.bias_10d.value.upper()}** ({_pct(f.confidence_10d)} confidence)"],
                ["Friday Target", f"**{_dollar(f.target_friday_close)}**"],
                ["1σ Range", f"{_dollar(f.friday_range_low)} – {_dollar(f.friday_range_high)}"],
                ["Data Sources", ", ".join(report.data_sources) if report.data_sources else "—"],
            ],
        )
    )
    return "\n".join(lines)


def _section_market_regime(report: AgentReport) -> str:
    regime = report.market_regime
    lines = [_sec(1, "Market Regime", "FACT")]
    lines.append(
        _table(
            ["Factor", "Reading"],
            [
                ["QQQ Trend (EMA 50/200 alignment)", regime.qqq_trend.title()],
                ["SOXX Trend (EMA 50/200 alignment)", regime.soxx_trend.title()],
                ["VIX", f"{_f1(regime.vix_level)} → {regime.vix_regime.title()} volatility regime"],
                ["Rate Regime", regime.rate_regime.title() if regime.rate_regime else "—"],
                ["Regime Score (−1 = risk-off, +1 = risk-on)", _f3(regime.regime_score)],
            ],
        )
    )
    lines.append(_subsec("Regime Interpretation", "INFERENCE"))
    lines.append(_regime_interpretation(regime))
    return "\n".join(lines)


def _section_technical_trend(report: AgentReport) -> str:
    sig = report.technical_signals
    lines = [_sec(2, "Technical Trend", "FACT · INFERENCE")]

    # 2a — raw data
    lines.append(_subsec("Indicator Readings", "FACT"))
    lines.append(
        _table(
            ["Indicator", "Value"],
            [
                ["Close", _dollar(sig.close)],
                ["EMA 9", _dollar(sig.ema_9)],
                ["EMA 21", _dollar(sig.ema_21)],
                ["EMA 50", _dollar(sig.ema_50)],
                ["EMA 200", _dollar(sig.ema_200)],
                ["RSI 14", _f1(sig.rsi_14)],
                ["MACD", _f2(sig.macd)],
                ["MACD Signal", _f2(sig.macd_signal)],
                ["MACD Histogram", _f2(sig.macd_hist)],
                ["BB Upper", _dollar(sig.bb_upper)],
                ["BB Mid", _dollar(sig.bb_mid)],
                ["BB Lower", _dollar(sig.bb_lower)],
                ["ATR 14", _dollar(sig.atr_14)],
                ["VWAP", _dollar(sig.vwap)],
                ["Stochastic %K", _f1(sig.stoch_k)],
                ["Stochastic %D", _f1(sig.stoch_d)],
            ],
        )
    )

    # 2b — signal interpretation
    lines.append(_subsec("Signal Analysis", "INFERENCE"))
    readings = [
        f"**EMA Stack**: {_ema_stack(sig)}",
        f"**RSI**: {_rsi_reading(sig)}",
        f"**MACD**: {_macd_reading(sig)}",
        f"**Bollinger Bands**: {_bb_position(sig)}",
        f"**Stochastic**: {_stoch_reading(sig)}",
    ]
    if sig.vwap and sig.close:
        vwap_side = "above" if sig.close > sig.vwap else "below"
        readings.append(
            f"**VWAP**: Price is {vwap_side} VWAP (${sig.vwap:.2f}) — "
            + ("bullish intraday positioning." if vwap_side == "above" else "bearish intraday positioning.")
        )
    lines.append(_bullet(readings))
    return "\n".join(lines)


def _section_options_positioning(report: AgentReport) -> str:
    mp = report.max_pain
    gex = report.gamma_exposure
    walls = report.walls
    spot = report.forecast.current_price

    lines = [_sec(3, "Options Positioning", "FACT · INFERENCE")]

    if mp is None and gex is None and walls is None:
        lines.append("\n*Options data unavailable — pipeline ran without options chain.*")
        return "\n".join(lines)

    # 3a — raw structure
    lines.append(_subsec("Market Structure", "FACT"))
    rows: list[list[str]] = []
    if mp:
        mp_pct = (mp.max_pain_strike - spot) / spot * 100
        rows.append(["Max Pain Strike", f"${mp.max_pain_strike:.2f} ({mp_pct:+.1f}% from spot)", str(mp.expiration)])
    if walls:
        call_pct = (walls.call_wall_strike - spot) / spot * 100
        put_pct = (walls.put_wall_strike - spot) / spot * 100
        rows.append([
            "Call Wall", f"${walls.call_wall_strike:.0f} ({call_pct:+.1f}%)", f"OI {walls.call_wall_oi:,}"
        ])
        rows.append([
            "Put Wall", f"${walls.put_wall_strike:.0f} ({put_pct:+.1f}%)", f"OI {walls.put_wall_oi:,}"
        ])
        rows.append(["Total Call OI", f"{walls.total_call_oi:,}", ""])
        rows.append(["Total Put OI", f"{walls.total_put_oi:,}", ""])
        rows.append(["Call/Put OI Ratio", f"{walls.call_put_oi_ratio:.2f}", ""])
    if gex:
        rows.append(["Net Dealer GEX", f"${gex.net_gex:+.1f}M", "negative = short gamma"])
        rows.append(["Gamma Flip Level",
                      _dollar(gex.gamma_flip_level) if gex.gamma_flip_level else "—",
                      ""])
        rows.append(["GEX Data Coverage", gex.gamma_availability,
                      f"{gex.gamma_contracts_used}/{gex.gamma_contracts_total} contracts"])
    lines.append(_table(["Metric", "Value", "Note"], rows))

    # Top OI strikes
    if walls and walls.top_call_strikes:
        call_top = "  ".join(f"${s:.0f}({oi:,})" for s, oi in walls.top_call_strikes)
        put_top = "  ".join(f"${s:.0f}({oi:,})" for s, oi in walls.top_put_strikes)
        lines.append(f"\n**Top Call OI strikes**: {call_top}")
        lines.append(f"**Top Put OI strikes**: {put_top}")

    # 3b — interpretation
    lines.append(_subsec("Positioning Interpretation", "INFERENCE"))
    interp_parts: list[str] = []
    if gex:
        interp_parts.append(_gex_interpretation(gex))
    if walls:
        interp_parts.append(_walls_interpretation(walls, spot))
    if mp and walls:
        mp_in_zone = walls.put_wall_strike <= mp.max_pain_strike <= walls.call_wall_strike
        if mp_in_zone:
            interp_parts.append(
                f"Max pain (${mp.max_pain_strike:.2f}) falls within the put-wall/call-wall corridor — "
                "OI structure is internally consistent; pinning toward max pain is plausible."
            )
        else:
            interp_parts.append(
                f"Max pain (${mp.max_pain_strike:.2f}) is **outside** the wall corridor — "
                "structural tension; expect more volatile price action near expiry."
            )
    lines.append("\n\n".join(interp_parts) if interp_parts else "*Insufficient data for interpretation.*")
    return "\n".join(lines)


def _section_pinning_zone(report: AgentReport) -> str:
    lines = [_sec(4, "Weekly Pinning Zone", "INFERENCE")]
    lines.append(
        "\n*The pinning zone synthesises three options-structure signals: max pain, "
        "the put-wall/call-wall corridor, and the OI-weighted centre-of-mass. "
        "Convergence of these signals strengthens the pin estimate.*\n"
    )
    spot = report.forecast.current_price
    lines.append(
        _pinning_zone_text(report.max_pain, report.walls, report.oi_weighted_close, spot)
    )
    if report.max_pain is None and report.walls is None:
        lines.append(
            "\n> No options data available. Pinning zone cannot be estimated. "
            "Run with an options provider to enable this analysis."
        )
    return "\n".join(lines)


def _section_gamma_squeeze(report: AgentReport) -> str:
    gex = report.gamma_exposure
    lines = [_sec(5, "Gamma Squeeze Risk", "INFERENCE")]

    if gex is None:
        lines.append(
            "\n*Gamma exposure data not available. "
            "Enable options enrichment to compute dealer GEX.*"
        )
        return "\n".join(lines)

    spot = report.forecast.current_price
    risk_label = (
        "🔴 HIGH" if gex.gamma_squeeze_risk >= 0.7
        else "🟡 MODERATE" if gex.gamma_squeeze_risk >= 0.4
        else "🟢 LOW"
    )
    regime_label = "Positive (pinning/mean-reversion)" if gex.is_positive_gamma else "Negative (trend-amplifying)"

    lines.append(
        _table(
            ["Metric", "Value", "Implication"],
            [
                ["Net GEX", f"${gex.net_gex:+.1f}M", regime_label],
                ["Call GEX", f"${gex.total_call_gex:+.1f}M", "dealers long gamma via calls"],
                ["Put GEX", f"${gex.total_put_gex:+.1f}M", "dealers short gamma via puts"],
                [
                    "Gamma Flip Level",
                    _dollar(gex.gamma_flip_level) if gex.gamma_flip_level else "—",
                    "spot crossing this triggers regime change",
                ],
                ["Largest +γ Strike", _dollar(gex.largest_positive_gamma_strike), "pinning magnet above"],
                ["Largest −γ Strike", _dollar(gex.largest_negative_gamma_strike), "amplifying trigger below"],
                ["Squeeze Risk Score", f"**{gex.gamma_squeeze_risk:.0%}** → {risk_label}", ""],
            ],
        )
    )

    lines.append("\n**Squeeze conditions:**")
    conditions: list[str] = []
    if not gex.is_positive_gamma:
        conditions.append(
            f"Net GEX is negative (${gex.net_gex:.1f}M) → dealers must chase directional moves."
        )
    if gex.gamma_flip_level and spot > gex.gamma_flip_level:
        flip_dist = (spot - gex.gamma_flip_level) / spot * 100
        conditions.append(
            f"Spot (${spot:.2f}) is **{flip_dist:.1f}% above gamma flip** (${gex.gamma_flip_level:.2f}) — "
            "worst-case dealer positioning for a squeeze."
        )
    elif gex.gamma_flip_level:
        flip_dist = (gex.gamma_flip_level - spot) / spot * 100
        conditions.append(
            f"Spot (${spot:.2f}) is {flip_dist:.1f}% **below gamma flip** (${gex.gamma_flip_level:.2f}) — "
            "flip not yet triggered; squeeze conditions require a rally through this level."
        )
    if gex.gamma_squeeze_risk < 0.4:
        conditions.append("Current setup does not exhibit elevated squeeze risk.")
    if not conditions:
        conditions.append("No squeeze conditions currently flagged.")
    lines.append(_bullet(conditions))
    return "\n".join(lines)


def _section_directional_bias(report: AgentReport) -> str:
    f = report.forecast
    lines = [_sec(6, "Directional Bias  1–2 Week", "INFERENCE")]

    lines.append(
        _table(
            ["Horizon", "Bias", "Confidence", "Bar"],
            [
                [
                    "5-Day",
                    f"**{f.bias_5d.value.upper()}**",
                    _pct(f.confidence_5d),
                    _confidence_bar(f.confidence_5d),
                ],
                [
                    "10-Day",
                    f"**{f.bias_10d.value.upper()}**",
                    _pct(f.confidence_10d),
                    _confidence_bar(f.confidence_10d),
                ],
            ],
        )
    )

    lines.append("\n**Score breakdown:**\n")
    lines.append(_bias_sub_scores(report))

    # Narratives
    lines.append("\n**Bull case:**")
    lines.append(_blockquote(f.bull_case or "No bull case narrative generated."))
    lines.append("\n**Bear case:**")
    lines.append(_blockquote(f.bear_case or "No bear case narrative generated."))
    return "\n".join(lines)


def _section_friday_range(report: AgentReport) -> str:
    f = report.forecast
    lines = [_sec(7, "Friday Close Expected Range", "INFERENCE")]

    lines.append(
        _table(
            ["Band", "Low", "Target", "High", "Width"],
            [
                [
                    "1σ  (~68%)",
                    f"**{_dollar(f.friday_range_low)}**",
                    f"**{_dollar(f.target_friday_close)}**",
                    f"**{_dollar(f.friday_range_high)}**",
                    f"${f.friday_range_high - f.friday_range_low:.2f}",
                ],
                [
                    "2σ  (~95%)",
                    f"{_dollar(f.friday_range_low_2s)}",
                    f"**{_dollar(f.target_friday_close)}**",
                    f"{_dollar(f.friday_range_high_2s)}",
                    f"${f.friday_range_high_2s - f.friday_range_low_2s:.2f}",
                ],
            ],
        )
    )
    lines.append(f"\n*{_friday_range_basis(report)}*")

    # Anchor key options levels into the range display
    anchors: list[str] = []
    if report.max_pain:
        mp = report.max_pain.max_pain_strike
        in_range = f.friday_range_low <= mp <= f.friday_range_high
        anchors.append(
            f"Max pain ${mp:.2f} → {'within' if in_range else 'outside'} the 1σ range."
        )
    if report.walls:
        cw = report.walls.call_wall_strike
        pw = report.walls.put_wall_strike
        anchors.append(
            f"Call wall ${cw:.0f} / put wall ${pw:.0f} — structural ceiling/floor."
        )
    if anchors:
        lines.append("\n**Options anchors:**")
        lines.append(_bullet(anchors))
    return "\n".join(lines)


def _section_stock_strategies(report: AgentReport) -> str:
    stock_types = {StrategyType.LONG_STOCK, StrategyType.SHORT_STOCK}
    stock_strats = [s for s in report.strategies if s.strategy_type in stock_types]

    lines = [
        _sec(8, "Illustrative Stock Setups", "STRATEGY"),
        f"\n> **DISCLAIMER**: {STRATEGY_DISCLAIMER}",
    ]

    if not stock_strats:
        lines.append("\n*No stock strategy proposals generated for this configuration.*")
        return "\n".join(lines)

    for i, strat in enumerate(stock_strats, 1):
        lines.append(f"\n#### {i}. {strat.strategy_type.value.replace('_', ' ').title()}")
        if strat.avoid:
            lines.append(f"\n> ⛔ **Avoid**: {strat.avoid_reason}")
            continue
        lines.append(f"\n**Conviction**: {_pct(strat.conviction)}  {_confidence_bar(strat.conviction)}")
        lines.append(f"\n{strat.rationale}")
        if strat.legs:
            lines.append("\n**Legs:**")
            for leg in strat.legs:
                price_str = f" @ {_dollar(leg.entry_price)}" if leg.entry_price else ""
                direction = "LONG" if leg.action.lower() == "buy" else "SHORT"
                lines.append(f"- {direction} {leg.instrument}{price_str}")
        detail_rows: list[list[str]] = []
        if strat.max_loss is not None:
            detail_rows.append(["Max Loss", _dollar(strat.max_loss)])
        if strat.max_profit is not None:
            detail_rows.append(["Max Profit", _dollar(strat.max_profit)])
        if strat.breakeven_prices:
            detail_rows.append(["Breakeven(s)", "  ".join(_dollar(p) for p in strat.breakeven_prices)])
        if detail_rows:
            lines.append("\n" + _table(["Field", "Value"], detail_rows))

    return "\n".join(lines)


def _section_options_strategies(report: AgentReport) -> str:
    stock_types = {StrategyType.LONG_STOCK, StrategyType.SHORT_STOCK}
    opts_strats = [s for s in report.strategies if s.strategy_type not in stock_types]

    lines = [
        _sec(9, "Illustrative Options Setups", "STRATEGY"),
        f"\n> **DISCLAIMER**: {STRATEGY_DISCLAIMER}",
    ]

    if not opts_strats:
        lines.append("\n*No options strategy proposals generated.*")
        return "\n".join(lines)

    for i, strat in enumerate(opts_strats, 1):
        name = strat.strategy_type.value.replace("_", " ").title()
        lines.append(f"\n#### {i}. {name}")

        if strat.avoid:
            lines.append(f"\n> ⛔ **Avoid**: {strat.avoid_reason}")
            continue

        lines.append(f"\n**Conviction**: {_pct(strat.conviction)}  {_confidence_bar(strat.conviction)}")
        lines.append(f"\n{strat.rationale}")

        if strat.legs:
            lines.append("\n**Legs:**")
            for leg in strat.legs:
                price_str = f" @ {_dollar(leg.entry_price)}" if leg.entry_price else ""
                exp_str = f" exp {leg.expiration}" if leg.expiration else ""
                strike_str = f" ${leg.strike:.0f}" if leg.strike is not None else ""
                type_str = f" {leg.option_type.value.upper()}" if leg.option_type else ""
                direction = "LONG" if leg.action.lower() == "buy" else "SHORT"
                lines.append(
                    f"- {direction}{type_str}{strike_str}{exp_str}{price_str}"
                    + (f" — {leg.instrument}" if leg.instrument else "")
                )

        detail_rows: list[list[str]] = []
        if strat.max_loss is not None:
            detail_rows.append(["Max Loss", _dollar(strat.max_loss)])
        if strat.max_profit is not None:
            detail_rows.append(["Max Profit", _dollar(strat.max_profit)])
        if strat.breakeven_prices:
            detail_rows.append(["Breakeven(s)", "  ".join(_dollar(p) for p in strat.breakeven_prices)])
        if detail_rows:
            lines.append("\n" + _table(["Field", "Value"], detail_rows))

    return "\n".join(lines)


def _section_risk_and_invalidation(report: AgentReport) -> str:
    f = report.forecast
    lines = [_sec(10, "Risk Warnings & Invalidation Levels", "INFERENCE")]

    # Invalidation table
    lines.append(
        "\n**Directional invalidation levels** — price crosses that flip the thesis:\n"
    )
    lines.append(
        _table(
            ["Direction", "Invalidation Level", "Meaning"],
            [
                [
                    "🟢 Bull thesis",
                    f"**{_dollar(f.bull_invalidation)}**",
                    "Close below → bullish thesis fails; reassess",
                ],
                [
                    "🔴 Bear thesis",
                    f"**{_dollar(f.bear_invalidation)}**",
                    "Close above → bearish thesis fails; reassess",
                ],
            ],
        )
    )

    # Key risks
    if f.key_risks:
        lines.append("\n**Key risks:**\n")
        lines.append(_bullet(f.key_risks))

    # Key levels
    if f.key_levels:
        lines.append("\n**Key price levels:**\n")
        sorted_levels = sorted(f.key_levels, key=lambda lv: lv.price)
        lv_rows = [
            [
                _dollar(lv.price),
                lv.level_type.replace("_", " ").title(),
                f"{lv.strength:.0%}",
                lv.description,
            ]
            for lv in sorted_levels
        ]
        lines.append(_table(["Price", "Type", "Strength", "Description"], lv_rows))

    # Upcoming events
    if report.upcoming_events:
        lines.append("\n**Upcoming catalysts (next 14 days):**\n")
        ev_rows = [
            [ev.get("date", "—"), ev.get("event", "—")]
            for ev in report.upcoming_events
        ]
        lines.append(_table(["Date", "Event"], ev_rows))

    return "\n".join(lines)


def _footer(report: AgentReport) -> str:
    sources = ", ".join(report.data_sources) if report.data_sources else "none recorded"
    return (
        f"\n---\n\n"
        f"**Data sources**: {sources}\n\n"
        f"*{report.disclaimer or RESEARCH_DISCLAIMER}*"
    )


# ============================================================
# Public API
# ============================================================


def generate_report(report: AgentReport) -> str:
    """Generate a full structured Markdown research report from an AgentReport.

    The report has ten sections, each labeled with its epistemic status:
      [FACT]      — observed market data
      [INFERENCE] — model outputs, derived analysis, signal interpretations
      [STRATEGY]  — illustrative setups (explicitly not financial advice)

    Args:
        report: Completed AgentReport from AnalysisOrchestrator.run_analysis().

    Returns:
        Markdown string ready to save or display.
    """
    sections = [
        _header(report),
        _div(),
        _snapshot(report),
        _div(),
        _section_market_regime(report),
        _div(),
        _section_technical_trend(report),
        _div(),
        _section_options_positioning(report),
        _div(),
        _section_pinning_zone(report),
        _div(),
        _section_gamma_squeeze(report),
        _div(),
        _section_directional_bias(report),
        _div(),
        _section_friday_range(report),
        _div(),
        _section_stock_strategies(report),
        _div(),
        _section_options_strategies(report),
        _div(),
        _section_risk_and_invalidation(report),
        _footer(report),
    ]
    return "\n".join(sections)


def save_report(
    report: AgentReport,
    output_dir: str = "reports",
    filename: Optional[str] = None,
) -> Path:
    """Generate and write the Markdown report to disk.

    Args:
        report:     Completed AgentReport.
        output_dir: Directory to write the file (created if it does not exist).
        filename:   Override filename (default: SYMBOL_YYYYMMDD_HHMM.md).

    Returns:
        Path to the written file.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if filename is None:
        ts = report.generated_at.strftime("%Y%m%d_%H%M")
        filename = f"{report.symbol}_{ts}.md"

    path = Path(output_dir) / filename
    md = generate_report(report)
    path.write_text(md, encoding="utf-8")

    logger.info("Report saved → %s  (%d chars, %d lines)", path, len(md), md.count("\n"))
    return path
