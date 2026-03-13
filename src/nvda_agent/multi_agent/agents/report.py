"""ReportAgent — compiles a professional analyst decision memo."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from nvda_agent.multi_agent.agents.base import BaseAgent
from nvda_agent.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel
from nvda_agent.multi_agent.schemas.forecast import ForecastReport
from nvda_agent.multi_agent.schemas.market_data import MarketDataReport
from nvda_agent.multi_agent.schemas.options import OptionsFlowReport
from nvda_agent.multi_agent.schemas.positioning import MMPositioningReport
from nvda_agent.multi_agent.schemas.report import FinalReport, ReportSection
from nvda_agent.multi_agent.schemas.plan import EvidenceItem, NextStepType
from nvda_agent.multi_agent.schemas.risk import RiskReport
from nvda_agent.multi_agent.schemas.session import AnalysisSession
from nvda_agent.multi_agent.schemas.strategy import StrategyReport
from nvda_agent.multi_agent.schemas.technical import TechnicalReport, TechnicalSignalSet


class ReportAgent(BaseAgent):
    """Phase 4 agent — compiles all specialist outputs into a structured analyst decision memo.

    Inputs: all specialist reports.
    Output: ``FinalReport`` (no new epistemic layer — compilation only).

    Decision boundaries:
    - Does NOT produce new analysis or signals.
    - Does NOT override other agents' epistemic labels.
    - Enforces disclaimer on all RECOMMENDATION sections.
    """

    agent_name = "ReportAgent"

    def run(
        self,
        symbol: str,
        session: AnalysisSession,
        market_data: Optional[MarketDataReport] = None,
        technical: Optional[TechnicalReport] = None,
        options: Optional[OptionsFlowReport] = None,
        positioning: Optional[MMPositioningReport] = None,
        forecast: Optional[ForecastReport] = None,
        strategy: Optional[StrategyReport] = None,
        risk: Optional[RiskReport] = None,
        **kwargs,
    ) -> FinalReport:
        required = [
            EvidenceItem(description="TechnicalReport", source="TechnicalAnalysisAgent"),
            EvidenceItem(description="OptionsFlowReport", source="OptionsFlowAgent"),
            EvidenceItem(description="ForecastReport", source="ForecastAgent"),
            EvidenceItem(description="RiskReport", source="RiskAgent"),
        ]
        obtained: list[EvidenceItem] = []
        trace: list[str] = []
        if technical is not None:
            required[0].obtained = True
            obtained.append(required[0])
            trace.append("TechnicalReport provided")
        if options is not None:
            required[1].obtained = True
            obtained.append(required[1])
            trace.append("OptionsFlowReport provided")
        if forecast is not None:
            required[2].obtained = True
            required[2].value_summary = f"{forecast.bias_5d.value} @ {forecast.confidence_5d:.2f}"
            obtained.append(required[2])
            trace.append(f"ForecastReport: {forecast.bias_5d.value}")
        if risk is not None:
            required[3].obtained = True
            obtained.append(required[3])
            trace.append("RiskReport provided")

        # Determine consensus
        consensus = AgentSignal.INCONCLUSIVE
        consensus_conf = 0.0
        friday_target = None
        friday_low = None
        friday_high = None
        if forecast:
            consensus = forecast.bias_5d
            consensus_conf = forecast.confidence_5d
            if forecast.price_targets:
                friday_target = forecast.price_targets.point_estimate
                friday_low = forecast.price_targets.range_1sigma_low
                friday_high = forecast.price_targets.range_1sigma_high

        # Build the 13 sections
        sections: list[ReportSection] = [
            self._section_objective(symbol, session, forecast),
            self._section_market_facts(symbol, market_data, forecast),
            self._section_technical_findings(technical),
            self._section_options_structure(options),
            self._section_mm_gamma(positioning),
            self._section_competing_scenarios(risk),
            self._section_base_alt_case(forecast),
            self._section_friday_range(forecast),
            self._section_directional_forecast(forecast),
            self._section_trade_ideas(strategy),
            self._section_risk_controls(risk),
            self._section_invalidation(forecast),
            self._section_uncertainty_notes(session, forecast),
        ]

        memo_header = self._memo_header(symbol, session, consensus, consensus_conf)
        full_md = memo_header + "\n\n".join(s.to_markdown() for s in sections)

        confidence = ConfidenceScore(
            value=consensus_conf,
            evidence_weight=0.9,
            signal_alignment=0.9,
            data_quality=(market_data.data_quality.overall if market_data else 0.7),
        )

        plan = self._make_plan(
            symbol=symbol,
            current_hypothesis="Compile all agent outputs into a structured analyst decision memo",
            required_evidence=required,
            evidence_obtained=obtained,
            reasoning_trace=trace,
        )
        plan.next_step_type = NextStepType.CONCLUDE
        plan.next_step = "Report compilation complete"

        return FinalReport(
            symbol=symbol,
            epistemic_layer=EpistemicLabel.FACT,
            agent_name=self.agent_name,
            confidence=confidence,
            signal=consensus,
            sections=sections,
            full_markdown=full_md,
            consensus_signal=consensus,
            consensus_confidence=consensus_conf,
            friday_close_target=friday_target,
            friday_range_low=friday_low,
            friday_range_high=friday_high,
            plan=plan,
        )

    # ------------------------------------------------------------------
    # Memo header
    # ------------------------------------------------------------------

    def _memo_header(
        self,
        symbol: str,
        session: AnalysisSession,
        consensus: AgentSignal,
        conf: float,
    ) -> str:
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        horizon = session.horizon_days
        signal_str = consensus.value.upper()
        conf_pct = f"{conf:.0%}"
        lines = [
            f"# ANALYST DECISION MEMO — {symbol}",
            "",
            f"**Date:** {date_str}  |  **Horizon:** {horizon} trading days  |  "
            f"**Consensus:** {signal_str} ({conf_pct})",
            "",
            "> This memo is generated by an automated multi-agent research system for educational",
            "> and research purposes only. It does not constitute financial advice.",
            "",
            "---",
            "",
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Section builders (private)
    # ------------------------------------------------------------------

    def _section_objective(
        self,
        symbol: str,
        session: AnalysisSession,
        fc: Optional[ForecastReport],
    ) -> ReportSection:
        horizon = session.horizon_days
        purpose = (
            f"Assess the directional outlook for **{symbol}** over the next "
            f"**{horizon} trading days** using technical, options flow, and market-maker positioning data."
        )
        agents_done = sum(1 for e in session.execution_log if e.status.value == "complete")
        agents_failed = sum(1 for e in session.execution_log if e.status.value == "failed")
        disagree_count = len(session.disagreements)
        conf_pct = f"{fc.confidence_5d:.0%}" if fc else "N/A"
        stats = (
            f"Agents run: {agents_done} | Failures: {agents_failed} | "
            f"Disagreements: {disagree_count} | Overall confidence: {conf_pct}"
        )
        content = f"{purpose}\n\n{stats}"
        return ReportSection(
            title="I. Objective",
            content=content,
            epistemic_label=EpistemicLabel.META,
            source_agents=[self.agent_name],
        )

    def _section_market_facts(
        self,
        symbol: str,
        md: Optional[MarketDataReport],
        fc: Optional[ForecastReport],
    ) -> ReportSection:
        rows: list[str] = []
        spot = md.spot_price if md and md.spot_price else None
        if spot is not None:
            rows.append(f"| Last close | {spot:.2f} |")
        if fc and fc.price_targets:
            pt = fc.price_targets
            rows.append(
                f"| Expected weekly range (1σ) | {pt.range_1sigma_low:.2f} – {pt.range_1sigma_high:.2f} |"
            )
        if md and md.data_quality:
            dq = md.data_quality
            rows.append(
                f"| Data quality | {dq.overall:.0%} ({dq.ohlcv_bars_count} bars, "
                f"{dq.options_expirations} expirations) |"
            )
        if md:
            rows.append(f"| Risk-free rate | {md.risk_free_rate:.2%} |")

        if rows:
            header_row = "| Metric | Value |\n|--------|-------|"
            content = header_row + "\n" + "\n".join(rows)
        else:
            content = "_Market data unavailable._"

        conf = md.confidence.value if md else None
        return ReportSection(
            title="II. Market Facts",
            content=content,
            epistemic_label=EpistemicLabel.FACT,
            confidence=conf,
            source_agents=[self.agent_name, "MarketDataAgent"],
        )

    def _section_technical_findings(self, ta: Optional[TechnicalReport]) -> ReportSection:
        if not ta or not ta.signals:
            content = "_Technical data unavailable._"
            return ReportSection(
                title="III. Technical Findings",
                content=content,
                epistemic_label=EpistemicLabel.FACT,
                source_agents=["TechnicalAnalysisAgent"],
            )

        s = ta.signals
        i = ta.interpretation

        bias_str = i.bias.value if i else "N/A"
        agreement_str = f"{i.signal_agreement:.0%}" if i else "N/A"
        score_str = f"{i.raw_score:.2f}" if i else "N/A"
        subheader = f"**Bias:** {bias_str} | **Signal agreement:** {agreement_str} | **Score:** {score_str}"

        # Indicator table with "Read" column
        table_rows: list[str] = []
        close = s.close or 1.0  # avoid div-by-zero

        if any(v is not None for v in [s.ema9, s.ema21, s.ema50, s.ema200]):
            ema_val = ", ".join(
                f"EMA{n}={v:.2f}"
                for n, v in [("9", s.ema9), ("21", s.ema21), ("50", s.ema50), ("200", s.ema200)]
                if v is not None
            )
            table_rows.append(f"| EMA stack | {ema_val} | {self._ema_read(s)} |")

        if s.rsi14 is not None:
            table_rows.append(f"| RSI14 | {s.rsi14:.1f} | {self._rsi_read(s.rsi14)} |")

        if s.macd_hist is not None:
            table_rows.append(
                f"| MACD hist | {s.macd_hist:.4f} | {self._macd_read(s.macd_hist)} |"
            )
        elif s.macd is not None:
            table_rows.append(f"| MACD | {s.macd:.4f} | — |")

        if s.atr14 is not None:
            atr_pct = s.atr14 / close if close else 0.0
            table_rows.append(f"| ATR14 | {s.atr14:.2f} | ~{atr_pct:.1%} daily |")

        if s.vwap is not None:
            vwap_read = "Above VWAP" if close >= s.vwap else "Below VWAP"
            table_rows.append(f"| VWAP | {s.vwap:.2f} | {vwap_read} |")

        parts = [subheader, ""]
        if table_rows:
            parts.append("| Indicator | Value | Read |")
            parts.append("|-----------|-------|------|")
            parts.extend(table_rows)

        if i:
            if i.key_findings:
                parts.append("")
                parts.append("**Key findings:**")
                parts.extend(f"- {f}" for f in i.key_findings)
            if i.contradicting_signals:
                parts.append("")
                parts.append("**Contradicting signals:**")
                parts.extend(f"- {c}" for c in i.contradicting_signals)
            if i.confidence_capped:
                parts.append("")
                parts.append("_Confidence capped at 0.55 due to EMA/MACD disagreement._")

        content = "\n".join(parts)
        return ReportSection(
            title="III. Technical Findings",
            content=content,
            epistemic_label=EpistemicLabel.FACT,
            confidence=ta.confidence.value if ta else None,
            source_agents=["TechnicalAnalysisAgent"],
        )

    def _section_options_structure(self, op: Optional[OptionsFlowReport]) -> ReportSection:
        if not op or not op.snapshot:
            content = "_Options data unavailable._"
            return ReportSection(
                title="IV. Options Structure",
                content=content,
                epistemic_label=EpistemicLabel.FACT,
                source_agents=["OptionsFlowAgent"],
            )

        s = op.snapshot
        rows: list[str] = []

        def _row(label: str, val) -> str:
            return f"| {label} | {val} |"

        if s.max_pain is not None:
            rows.append(_row("Max pain", f"{s.max_pain:.2f}"))
        if s.call_wall is not None:
            rows.append(_row("Call wall", f"{s.call_wall:.2f}"))
        if s.put_wall is not None:
            rows.append(_row("Put wall", f"{s.put_wall:.2f}"))
        if s.atm_iv is not None:
            rows.append(_row("ATM IV", f"{s.atm_iv:.1%}"))
        if s.total_gex is not None:
            rows.append(_row("Total GEX", f"{s.total_gex:+.2e}"))
        if s.gamma_flip is not None:
            rows.append(_row("Gamma flip", f"{s.gamma_flip:.2f}"))
        if s.oi_skew_interpretation:
            rows.append(_row("OI skew", s.oi_skew_interpretation))

        if rows:
            content = "| Metric | Value |\n|--------|-------|\n" + "\n".join(rows)
        else:
            content = "_No options metrics available._"

        return ReportSection(
            title="IV. Options Structure",
            content=content,
            epistemic_label=EpistemicLabel.FACT,
            confidence=op.confidence.value if op else None,
            source_agents=["OptionsFlowAgent"],
        )

    def _section_mm_gamma(self, mm: Optional[MMPositioningReport]) -> ReportSection:
        if not mm or not mm.positioning:
            content = "_Market maker positioning data unavailable._"
            return ReportSection(
                title="V. Market Maker / Gamma Interpretation",
                content=content,
                epistemic_label=EpistemicLabel.INFERENCE,
                source_agents=["MarketMakerPositioningAgent"],
            )

        p = mm.positioning
        summary = (
            f"**Gamma regime:** {p.gamma_regime} | "
            f"**Dealer hedge bias:** {p.dealer_spot_hedge_bias.value} | "
            f"**Squeeze risk:** {p.squeeze_risk:.0%} | "
            f"**Pinning probability:** {p.pinning_probability:.0%} | "
            f"**Move amplification:** {p.expected_move_amplification:.2f}×"
        )

        regime_prose = self._regime_prose(p.gamma_regime, p.expected_move_amplification)

        parts = [summary, "", regime_prose]
        if p.reasoning:
            parts.append("")
            parts.append("**Evidence:**")
            parts.extend(f"- {r}" for r in p.reasoning)

        return ReportSection(
            title="V. Market Maker / Gamma Interpretation",
            content="\n".join(parts),
            epistemic_label=EpistemicLabel.INFERENCE,
            confidence=mm.confidence.adjusted if mm else None,
            source_agents=["MarketMakerPositioningAgent"],
        )

    def _section_competing_scenarios(self, rk: Optional[RiskReport]) -> ReportSection:
        if not rk or not rk.scenarios:
            content = "_Scenario analysis unavailable._"
            return ReportSection(
                title="VI. Competing Scenarios",
                content=content,
                epistemic_label=EpistemicLabel.INFERENCE,
                source_agents=["RiskAgent"],
            )

        rows = ["| Scenario | Probability | Price Target | Thesis |", "|----------|------------|-------------|--------|"]
        for sc in rk.scenarios:
            rows.append(
                f"| {sc.scenario.upper()} | {sc.probability:.0%} | {sc.price_target:.2f} | {sc.description} |"
            )

        return ReportSection(
            title="VI. Competing Scenarios",
            content="\n".join(rows),
            epistemic_label=EpistemicLabel.INFERENCE,
            confidence=rk.confidence.adjusted if rk else None,
            source_agents=["RiskAgent"],
        )

    def _section_base_alt_case(self, fc: Optional[ForecastReport]) -> ReportSection:
        if not fc:
            content = "_Forecast unavailable._"
            return ReportSection(
                title="VII. Base Case & Alternative Case",
                content=content,
                epistemic_label=EpistemicLabel.INFERENCE,
                source_agents=["ForecastAgent"],
            )

        is_bull = fc.bias_5d.value.lower() in ("bullish", "mildly_bullish")
        if is_bull:
            base_label = "BULLISH"
            base_text = fc.bull_case or "_No bull case narrative provided._"
            alt_label = "BEARISH"
            alt_text = fc.bear_case or "_No bear case narrative provided._"
        else:
            base_label = "BEARISH"
            base_text = fc.bear_case or "_No bear case narrative provided._"
            alt_label = "BULLISH"
            alt_text = fc.bull_case or "_No bull case narrative provided._"

        content = (
            f"**Base case ({base_label}):** {base_text}\n\n"
            f"**Alternative case ({alt_label}):** {alt_text}"
        )
        return ReportSection(
            title="VII. Base Case & Alternative Case",
            content=content,
            epistemic_label=EpistemicLabel.INFERENCE,
            confidence=fc.confidence_5d if fc else None,
            source_agents=["ForecastAgent"],
        )

    def _section_friday_range(self, fc: Optional[ForecastReport]) -> ReportSection:
        if not fc or not fc.price_targets:
            content = "_Friday close range forecast unavailable._"
            return ReportSection(
                title="VIII. Friday Close Range Forecast",
                content=content,
                epistemic_label=EpistemicLabel.INFERENCE,
                source_agents=["ForecastAgent"],
            )

        pt = fc.price_targets
        lines = [
            f"**Point estimate:** {pt.point_estimate:.2f}",
            f"**1σ range (68% CI):** {pt.range_1sigma_low:.2f} – {pt.range_1sigma_high:.2f}",
            f"**2σ range (95% CI):** {pt.range_2sigma_low:.2f} – {pt.range_2sigma_high:.2f}",
        ]
        if pt.iv_based and fc.options_flow_report_used if hasattr(fc, "options_flow_report_used") else pt.iv_based:
            # Try to get ATM IV from session context via ForecastReport if available
            lines.append("")
            lines.append("_Range derived from: ATM IV (implied volatility)_")
        else:
            lines.append("")
            lines.append("_Range derived from: ATR(14) fallback_")

        return ReportSection(
            title="VIII. Friday Close Range Forecast",
            content="\n".join(lines),
            epistemic_label=EpistemicLabel.INFERENCE,
            confidence=fc.confidence_5d if fc else None,
            source_agents=["ForecastAgent"],
        )

    def _section_directional_forecast(self, fc: Optional[ForecastReport]) -> ReportSection:
        if not fc:
            content = "_Directional forecast unavailable._"
            return ReportSection(
                title="IX. 1–2 Week Directional Forecast",
                content=content,
                epistemic_label=EpistemicLabel.INFERENCE,
                source_agents=["ForecastAgent"],
            )

        rows = [
            "| Horizon | Bias | Confidence |",
            "|---------|------|------------|",
            f"| 5 days | {fc.bias_5d.value} | {fc.confidence_5d:.0%} |",
            f"| 10 days | {fc.bias_10d.value} | {fc.confidence_10d:.0%} |",
        ]
        parts = ["\n".join(rows)]

        penalty = getattr(fc, "confidence_reduced_by", 0.0)
        if penalty and penalty > 0:
            parts.append(
                f"\n_Confidence reduced by {penalty:.0%} due to cross-agent disagreements._"
            )

        return ReportSection(
            title="IX. 1–2 Week Directional Forecast",
            content="\n".join(parts),
            epistemic_label=EpistemicLabel.INFERENCE,
            confidence=fc.confidence_5d if fc else None,
            source_agents=["ForecastAgent"],
        )

    def _section_trade_ideas(self, st: Optional[StrategyReport]) -> ReportSection:
        if not st or not st.candidates:
            content = (
                "> **NOT FINANCIAL ADVICE.** For educational and research purposes only.\n\n"
                "_No strategy proposals available. See Risk Controls above._"
            )
            return ReportSection(
                title="X. Trade Ideas",
                content=content,
                epistemic_label=EpistemicLabel.RECOMMENDATION,
                source_agents=["StrategyAgent"],
            )

        parts = [
            "> **NOT FINANCIAL ADVICE.** These strategy illustrations are for educational "
            "and research purposes only. Trading options involves substantial risk of loss.",
            "",
            f"**IV environment:** {st.iv_environment}",
            "",
        ]

        recommended = st.recommended_candidates
        for idx, c in enumerate(recommended):
            primary_tag = " ★ Primary" if c.is_primary_recommendation else ""
            parts.append(f"### {c.label}{primary_tag}")
            parts.append(c.rationale)
            if c.legs:
                parts.append("")
                parts.append("**Legs:**")
                parts.extend(f"- {leg.label}" for leg in c.legs)
            m = c.metrics
            metrics_parts: list[str] = []
            if m.max_loss is not None:
                metrics_parts.append(f"Max loss: {m.max_loss:.2f}")
            if m.max_profit is not None:
                metrics_parts.append(f"Max profit: {m.max_profit:.2f}")
            if m.net_debit_credit is not None:
                sign = "credit" if m.net_debit_credit >= 0 else "debit"
                metrics_parts.append(f"Net {sign}: {abs(m.net_debit_credit):.2f}")
            if metrics_parts:
                parts.append("")
                parts.append("**Metrics:** " + " | ".join(metrics_parts))
            parts.append("")
            parts.append(f"*IV match: {c.iv_environment_match}*  |  *Conviction: {c.conviction:.0%}*")
            if idx < len(recommended) - 1:
                parts.append("")
                parts.append("---")
            parts.append("")

        if st.avoided_candidates:
            parts.append("**Avoided strategies:**")
            for a in st.avoided_candidates:
                parts.append(f"- {a.label}: {a.avoid_reason or 'N/A'}")

        return ReportSection(
            title="X. Trade Ideas",
            content="\n".join(parts),
            epistemic_label=EpistemicLabel.RECOMMENDATION,
            confidence=st.confidence.adjusted if st else None,
            source_agents=["StrategyAgent"],
        )

    def _section_risk_controls(self, rk: Optional[RiskReport]) -> ReportSection:
        if not rk:
            content = "_Risk assessment unavailable._"
            return ReportSection(
                title="XI. Risk Controls",
                content=content,
                epistemic_label=EpistemicLabel.INFERENCE,
                source_agents=["RiskAgent"],
            )

        header_line = (
            f"**Overall risk level:** {rk.overall_risk_level.value} | "
            f"**Recommended position size:** {rk.position_size_recommendation}"
        )

        parts = [header_line]
        if rk.risk_flags:
            parts.append("")
            rows = [
                "| Risk Flag | Severity | Mitigation |",
                "|-----------|----------|------------|",
            ]
            for f in rk.risk_flags:
                rows.append(
                    f"| {f.flag_type.value} | {f.severity.value} | {f.mitigation} |"
                )
            parts.append("\n".join(rows))

        return ReportSection(
            title="XI. Risk Controls",
            content="\n".join(parts),
            epistemic_label=EpistemicLabel.INFERENCE,
            confidence=rk.confidence.adjusted if rk else None,
            source_agents=["RiskAgent"],
        )

    def _section_invalidation(self, fc: Optional[ForecastReport]) -> ReportSection:
        if not fc or not fc.invalidation_triggers:
            if fc and fc.price_targets:
                pt = fc.price_targets
                content = (
                    f"- Bull thesis invalidated below **{pt.bull_invalidation:.2f}**\n"
                    f"- Bear thesis invalidated above **{pt.bear_invalidation:.2f}**"
                )
            else:
                content = "- _No invalidation conditions available._"
            return ReportSection(
                title="XII. Invalidation Conditions",
                content=content,
                epistemic_label=EpistemicLabel.INFERENCE,
                source_agents=["ForecastAgent"],
            )

        lines: list[str] = []
        for trigger in fc.invalidation_triggers:
            # Bold any price levels (numbers with decimal points) inline
            import re
            bolded = re.sub(r"\b(\d+\.\d+)\b", r"**\1**", trigger)
            lines.append(f"- {bolded}")

        # Also add bull/bear invalidation prices if available
        if fc.price_targets:
            pt = fc.price_targets
            lines.append(f"- Bull thesis invalidated below **{pt.bull_invalidation:.2f}**")
            lines.append(f"- Bear thesis invalidated above **{pt.bear_invalidation:.2f}**")

        return ReportSection(
            title="XII. Invalidation Conditions",
            content="\n".join(lines),
            epistemic_label=EpistemicLabel.INFERENCE,
            confidence=fc.confidence_5d if fc else None,
            source_agents=["ForecastAgent"],
        )

    def _section_uncertainty_notes(
        self,
        session: AnalysisSession,
        fc: Optional[ForecastReport],
    ) -> ReportSection:
        parts: list[str] = []

        # Overall confidence
        conf_pct = f"{fc.confidence_5d:.0%}" if fc else "N/A"
        penalty = getattr(fc, "confidence_reduced_by", 0.0) if fc else 0.0
        disagree_count = len(session.disagreements)

        parts.append(
            f"**Overall consensus confidence:** {conf_pct} | "
            f"**Disagreements:** {disagree_count} | "
            f"**Confidence penalty applied:** {penalty:.0%}"
        )

        if session.disagreements:
            parts.append("")
            parts.append("**Cross-agent disagreements:**")
            for d in session.disagreements:
                resolution = f" → {d.resolution_narrative}" if d.resolution_narrative else ""
                parts.append(
                    f"- [{d.disagreement_type.value}] {d.agent_a} vs {d.agent_b}: "
                    f"{d.description} (penalty: {d.confidence_penalty:.0%}){resolution}"
                )

        if fc and fc.key_uncertainties:
            parts.append("")
            parts.append("**Key uncertainties:**")
            parts.extend(f"- {u}" for u in fc.key_uncertainties)

        # ValidationReport summary if present
        vr = session.validation_report
        if vr is not None:
            agreements = getattr(vr, "agreements", [])
            conflicts = getattr(vr, "conflicts", [])
            if agreements or conflicts:
                parts.append("")
                parts.append(
                    f"**Validation:** {len(agreements)} agreement(s), {len(conflicts)} conflict(s)"
                )

        parts.append("")
        parts.append(f"**Session summary:** {session.summary()}")

        return ReportSection(
            title="XIII. Confidence & Uncertainty Notes",
            content="\n".join(parts),
            epistemic_label=EpistemicLabel.META,
            source_agents=[self.agent_name],
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ema_read(s: TechnicalSignalSet) -> str:
        """'Stacked bullish' if ema9 > ema21 > ema50 > ema200, else 'Mixed / unclear'."""
        vals = [s.ema9, s.ema21, s.ema50, s.ema200]
        available = [v for v in vals if v is not None]
        if len(available) < 2:
            return "Insufficient data"
        # Check descending (bullish stack)
        stacked = all(available[i] > available[i + 1] for i in range(len(available) - 1))
        return "Stacked bullish" if stacked else "Mixed / unclear"

    @staticmethod
    def _rsi_read(rsi: float) -> str:
        if rsi > 70:
            return "Overbought (>70)"
        if rsi < 30:
            return "Oversold (<30)"
        return "Neutral"

    @staticmethod
    def _macd_read(hist: float) -> str:
        return "Positive momentum" if hist > 0 else "Negative momentum"

    @staticmethod
    def _regime_prose(regime: str, amplification: float) -> str:
        if regime == "positive_gamma":
            return (
                "In a positive gamma regime, dealers act as a stabilising force — "
                "selling into rallies and buying dips to maintain delta neutrality, "
                f"dampening directional moves (amplification: {amplification:.2f}×)."
            )
        if regime == "negative_gamma":
            return (
                "In a negative gamma regime, dealer hedging amplifies directional moves — "
                "buying into rallies and selling into dips, increasing volatility risk "
                f"(amplification: {amplification:.2f}×)."
            )
        if regime == "near_flip":
            return (
                "Price is near the gamma flip level. "
                "The regime may transition between stabilising and amplifying behaviour "
                f"with a small directional move (amplification: {amplification:.2f}×)."
            )
        return (
            "Gamma exposure data is unavailable or inconclusive. "
            "Standard market dynamics assumed."
        )
