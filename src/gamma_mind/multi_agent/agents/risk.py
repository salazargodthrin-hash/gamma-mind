"""RiskAgent — identifies and flags risks; holds strategy veto authority."""

from __future__ import annotations

from typing import Optional

from gamma_mind.multi_agent.agents.base import BaseAgent
from gamma_mind.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel
from gamma_mind.multi_agent.schemas.forecast import ForecastReport
from gamma_mind.multi_agent.schemas.market_data import MarketDataReport
from gamma_mind.multi_agent.schemas.options import OptionsFlowReport
from gamma_mind.multi_agent.schemas.plan import EvidenceItem, NextStepType
from gamma_mind.multi_agent.schemas.positioning import MMPositioningReport
from gamma_mind.multi_agent.schemas.risk import (
    RiskFlag,
    RiskFlagType,
    RiskReport,
    RiskSeverity,
    ScenarioAnalysis,
)
from gamma_mind.multi_agent.schemas.session import AnalysisSession
from gamma_mind.multi_agent.schemas.strategy import StrategyReport
from gamma_mind.multi_agent.schemas.technical import TechnicalReport


class RiskAgent(BaseAgent):
    """Phase 3 agent — risk assessment with veto authority over strategies.

    Inputs: all upstream reports.
    Output: ``RiskReport`` (INFERENCE).

    Decision boundaries:
    - Only CRITICAL flags trigger a strategy veto.
    - Does NOT recommend alternative strategies (that is StrategyAgent's job).
    - Position sizing is a recommendation, not a mandate.
    """

    agent_name = "RiskAgent"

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
        **kwargs,
    ) -> RiskReport:
        hypothesis = (
            "Identified risks are bounded and consistent with proposed trade structures"
        )
        required = [
            EvidenceItem(description="Technical signals", source="TechnicalAnalysisAgent"),
            EvidenceItem(description="Options data", source="OptionsFlowAgent"),
            EvidenceItem(description="Forecast data", source="ForecastAgent"),
            EvidenceItem(description="Strategy candidates", source="StrategyAgent"),
        ]
        obtained: list[EvidenceItem] = []
        trace: list[str] = []

        if technical is not None:
            required[0].obtained = True
            obtained.append(required[0])
            trace.append("Technical signals available")
        if options is not None:
            required[1].obtained = True
            obtained.append(required[1])
            trace.append("Options data available")
        if forecast is not None:
            required[2].obtained = True
            required[2].value_summary = f"confidence_5d={forecast.confidence_5d:.2f}"
            obtained.append(required[2])
            trace.append(f"Forecast available: conf={forecast.confidence_5d:.2f}")
        if strategy is not None:
            required[3].obtained = True
            required[3].value_summary = f"{len(strategy.candidates)} candidates"
            obtained.append(required[3])
            trace.append(f"Strategy candidates: {len(strategy.candidates)}")

        flags: list[RiskFlag] = []

        # --- Check each risk category ---
        flags.extend(self._check_iv_risk(options))
        flags.extend(self._check_gamma_squeeze(positioning))
        flags.extend(self._check_regime_uncertainty(session, forecast))
        flags.extend(self._check_directional_conflict(session, technical, options))
        flags.extend(self._check_data_quality(market_data))
        flags.extend(self._check_overconfidence(forecast))

        # Overall risk level: driven by highest-severity flag
        overall = RiskSeverity.LOW
        for f in flags:
            if list(RiskSeverity).index(f.severity) > list(RiskSeverity).index(overall):
                overall = f.severity

        # Position sizing
        size_map = {
            RiskSeverity.LOW: "full",
            RiskSeverity.MEDIUM: "full",
            RiskSeverity.HIGH: "half",
            RiskSeverity.CRITICAL: "quarter",
        }
        sizing = size_map[overall]

        # Strategy veto: apply CRITICAL flags
        vetoed: list[str] = []
        approved: list[str] = []
        if strategy:
            for c in strategy.candidates:
                crit_flags = [f for f in flags if f.severity == RiskSeverity.CRITICAL]
                if crit_flags:
                    vetoed.append(c.strategy_type.value)
                    for cf in crit_flags:
                        report_stub = RiskReport.__new__(RiskReport)
                        report_stub.strategies_vetoed = vetoed
                        report_stub.risk_flags = flags
                else:
                    approved.append(c.strategy_type.value)

        has_critical = any(f.severity == RiskSeverity.CRITICAL for f in flags)
        if has_critical:
            trace.append("CRITICAL flags present; strategy vetoed")
        trace.append(f"Overall risk level: {overall.value}")

        # Risk agent is always terminal — always CONCLUDE
        plan = self._make_plan(
            symbol=symbol,
            current_hypothesis=hypothesis,
            required_evidence=required,
            evidence_obtained=obtained,
            reasoning_trace=trace,
        )
        plan.next_step_type = NextStepType.CONCLUDE
        plan.next_step = (
            "CRITICAL flags present; strategy vetoed"
            if has_critical
            else f"Risk assessment complete; overall risk: {overall.value}"
        )

        # Scenarios
        pt = forecast.price_targets if forecast else None
        scenarios = self._build_scenarios(pt)

        narrative = self._build_narrative(flags, overall)

        confidence = ConfidenceScore(
            value=0.75,
            evidence_weight=0.9,
            signal_alignment=1.0,  # risk assessment is self-consistent
            data_quality=(market_data.data_quality.overall if market_data else 0.7),
        )

        report = RiskReport(
            symbol=symbol,
            epistemic_layer=EpistemicLabel.INFERENCE,
            agent_name=self.agent_name,
            confidence=confidence,
            signal=AgentSignal.INCONCLUSIVE,  # risk agent doesn't produce directional signal
            risk_flags=flags,
            overall_risk_level=overall,
            position_size_recommendation=sizing,
            strategies_vetoed=vetoed,
            strategies_approved=approved,
            scenarios=scenarios,
            risk_narrative=narrative,
            plan=plan,
        )

        return report

    # ------------------------------------------------------------------

    def _check_iv_risk(self, options: Optional[OptionsFlowReport]) -> list[RiskFlag]:
        if not options or not options.snapshot or not options.snapshot.atm_iv:
            return []
        iv = options.snapshot.atm_iv
        if iv > 0.65:
            return [RiskFlag(
                flag_type=RiskFlagType.HIGH_IV_ENVIRONMENT,
                severity=RiskSeverity.HIGH,
                description=f"ATM IV = {iv:.1%} — unusually high; premium is expensive.",
                mitigation="Use spreads to reduce premium outlay; avoid naked long options.",
            )]
        if iv > 0.45:
            return [RiskFlag(
                flag_type=RiskFlagType.HIGH_IV_ENVIRONMENT,
                severity=RiskSeverity.MEDIUM,
                description=f"ATM IV = {iv:.1%} — elevated; theta decay risk is higher.",
                mitigation="Consider credit spreads or defined-risk structures.",
            )]
        return []

    def _check_gamma_squeeze(self, positioning: Optional[MMPositioningReport]) -> list[RiskFlag]:
        if not positioning or not positioning.positioning:
            return []
        sq = positioning.positioning.squeeze_risk
        if sq > 0.65:
            return [RiskFlag(
                flag_type=RiskFlagType.GAMMA_SQUEEZE_RISK,
                severity=RiskSeverity.HIGH,
                description=f"Gamma squeeze probability = {sq:.0%}. Short-squeeze dynamics possible.",
                mitigation="Avoid short-gamma positions; reduce position size.",
            )]
        if sq > 0.40:
            return [RiskFlag(
                flag_type=RiskFlagType.GAMMA_SQUEEZE_RISK,
                severity=RiskSeverity.MEDIUM,
                description=f"Elevated gamma squeeze risk ({sq:.0%}).",
                mitigation="Monitor call wall levels; set alerts at key strikes.",
            )]
        return []

    def _check_regime_uncertainty(
        self, session: AnalysisSession, forecast: Optional[ForecastReport]
    ) -> list[RiskFlag]:
        if len(session.disagreements) >= 2:
            return [RiskFlag(
                flag_type=RiskFlagType.REGIME_UNCERTAINTY,
                severity=RiskSeverity.MEDIUM,
                description=f"{len(session.disagreements)} cross-agent disagreements detected.",
                mitigation="Reduce position size; use defined-risk structures only.",
            )]
        if forecast and forecast.confidence_5d < 0.40:
            return [RiskFlag(
                flag_type=RiskFlagType.REGIME_UNCERTAINTY,
                severity=RiskSeverity.MEDIUM,
                description=f"Low forecast confidence ({forecast.confidence_5d:.0%}).",
                mitigation="Wait for clearer signal before entering.",
            )]
        return []

    def _check_directional_conflict(
        self,
        session: AnalysisSession,
        technical: Optional[TechnicalReport],
        options: Optional[OptionsFlowReport],
    ) -> list[RiskFlag]:
        if not technical or not options:
            return []
        ta_sig = technical.signal
        op_sig = options.signal
        if ta_sig and op_sig and ta_sig.is_opposite(op_sig):
            ta_conf = technical.confidence.adjusted
            op_conf = options.confidence.adjusted
            if ta_conf > 0.55 and op_conf > 0.55:
                return [RiskFlag(
                    flag_type=RiskFlagType.DIRECTIONAL_CONFLICT,
                    severity=RiskSeverity.HIGH,
                    description=(
                        f"Technical signal ({ta_sig.value}) conflicts with "
                        f"options signal ({op_sig.value}), both high confidence."
                    ),
                    mitigation="Use market-neutral structure; reduce directional exposure.",
                )]
        return []

    def _check_data_quality(self, market_data: Optional[MarketDataReport]) -> list[RiskFlag]:
        if not market_data:
            return [RiskFlag(
                flag_type=RiskFlagType.DATA_QUALITY_LOW,
                severity=RiskSeverity.HIGH,
                description="Market data unavailable — analysis based on incomplete information.",
                mitigation="Verify data source and retry before acting.",
            )]
        dq = market_data.data_quality.overall
        if dq < 0.4:
            return [RiskFlag(
                flag_type=RiskFlagType.DATA_QUALITY_LOW,
                severity=RiskSeverity.MEDIUM,
                description=f"Data quality score {dq:.0%} — sparse OHLCV or options data.",
                mitigation="Treat all signals as tentative; prefer small size.",
            )]
        return []

    def _check_overconfidence(self, forecast: Optional[ForecastReport]) -> list[RiskFlag]:
        if forecast and forecast.confidence_5d > 0.85:
            return [RiskFlag(
                flag_type=RiskFlagType.OVERCONFIDENCE,
                severity=RiskSeverity.MEDIUM,
                description=f"Forecast confidence = {forecast.confidence_5d:.0%} — unusually high.",
                mitigation="Verify signal alignment; overconfidence is a known bias.",
            )]
        return []

    def _build_scenarios(self, pt) -> list[ScenarioAnalysis]:
        if not pt:
            return []
        spot = pt.point_estimate
        return [
            ScenarioAnalysis(
                scenario="base",
                probability=0.50,
                price_target=pt.point_estimate,
                description="Central case — price closes near point estimate.",
            ),
            ScenarioAnalysis(
                scenario="bull",
                probability=0.25,
                price_target=pt.range_1sigma_high,
                description="Bullish case — price closes near upper 1σ band.",
            ),
            ScenarioAnalysis(
                scenario="bear",
                probability=0.20,
                price_target=pt.range_1sigma_low,
                description="Bearish case — price closes near lower 1σ band.",
            ),
            ScenarioAnalysis(
                scenario="tail_risk",
                probability=0.05,
                price_target=pt.range_2sigma_low,
                description="Tail risk — price closes outside 2σ lower band.",
            ),
        ]

    @staticmethod
    def _build_narrative(flags: list[RiskFlag], overall: RiskSeverity) -> str:
        if not flags:
            return f"Overall risk level: {overall.value}. No significant risk flags identified."
        parts = [f"Overall risk level: {overall.value}."]
        for f in flags[:3]:
            parts.append(f"[{f.severity.value}] {f.flag_type.value}: {f.description}")
        return " ".join(parts)
