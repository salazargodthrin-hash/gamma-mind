"""ForecastAgent — synthesises directional bias and price targets (INFERENCE)."""

from __future__ import annotations

from typing import Optional

from gamma_mind.multi_agent.agents.base import BaseAgent
from gamma_mind.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel
from gamma_mind.multi_agent.schemas.forecast import ForecastReport, PriceTargets, SignalContributions
from gamma_mind.multi_agent.schemas.market_data import MarketDataReport
from gamma_mind.multi_agent.schemas.options import OptionsFlowReport
from gamma_mind.multi_agent.schemas.plan import EvidenceItem
from gamma_mind.multi_agent.schemas.positioning import MMPositioningReport
from gamma_mind.multi_agent.schemas.session import AnalysisSession, DisagreementType
from gamma_mind.multi_agent.schemas.technical import TechnicalReport


class ForecastAgent(BaseAgent):
    """Phase 2 agent — weighted directional synthesis.

    Inputs:
    - ``TechnicalReport`` (40% weight)
    - ``OptionsFlowReport`` (40% weight)
    - ``MMPositioningReport`` (10% weight)
    - macro context from ``MarketDataReport`` (10% weight)

    Output: ``ForecastReport`` (INFERENCE).

    Decision boundaries:
    - Does NOT recommend trade structures.
    - Reduces confidence by 0.10 per disagreement (min 0.30).
    - Price targets use ATM IV formula when IV is available, else ATR fallback.
    """

    agent_name = "ForecastAgent"

    def run(
        self,
        symbol: str,
        session: AnalysisSession,
        market_data: Optional[MarketDataReport] = None,
        technical: Optional[TechnicalReport] = None,
        options: Optional[OptionsFlowReport] = None,
        positioning: Optional[MMPositioningReport] = None,
        **kwargs,
    ) -> ForecastReport:
        hypothesis = (
            "Weighted synthesis of technical (40%), options (40%), and dealer positioning (10%) "
            "signals yields a directional forecast"
        )
        required = [
            EvidenceItem(
                description="TechnicalReport (40% weight)", source="TechnicalAnalysisAgent"
            ),
            EvidenceItem(
                description="OptionsFlowReport (40% weight)", source="OptionsFlowAgent"
            ),
            EvidenceItem(
                description="MMPositioningReport (10% weight)",
                source="MarketMakerPositioningAgent",
            ),
        ]
        obtained: list[EvidenceItem] = []
        trace: list[str] = []

        if technical is not None:
            required[0].obtained = True
            ta_sig = technical.signal.value if technical.signal else "inconclusive"
            ta_conf = technical.confidence.adjusted
            required[0].value_summary = f"{ta_sig} @ {ta_conf:.2f}"
            obtained.append(required[0])
            trace.append(f"Technical: {ta_sig} @ {ta_conf:.2f}")
        if options is not None:
            required[1].obtained = True
            op_sig = options.signal.value if options.signal else "inconclusive"
            op_conf = options.confidence.adjusted
            required[1].value_summary = f"{op_sig} @ {op_conf:.2f}"
            obtained.append(required[1])
            trace.append(f"Options: {op_sig} @ {op_conf:.2f}")
        if positioning is not None:
            required[2].obtained = True
            mm_sig = positioning.signal.value if positioning.signal else "inconclusive"
            mm_conf = positioning.confidence.adjusted
            required[2].value_summary = f"{mm_sig} @ {mm_conf:.2f}"
            obtained.append(required[2])
            trace.append(f"Positioning: {mm_sig} @ {mm_conf:.2f}")

        spot = (market_data.spot_price if market_data else None) or self._get_spot(symbol)

        # --- Build contributions ---
        contribs = self._build_contributions(technical, options, positioning)

        # --- Apply disagreement penalties from session ---
        penalty = session.total_confidence_penalty
        contribs.disagreement_penalty = penalty

        # --- Derive composite bias and confidence ---
        conf_values = [v for v in [
            technical.confidence.adjusted if technical else None,
            options.confidence.adjusted if options else None,
            positioning.confidence.adjusted if positioning else None,
        ] if v is not None]
        raw_conf_avg = sum(conf_values) / len(conf_values) if conf_values else 0.40

        validation = getattr(session, "validation_report", None)
        if validation is not None:
            # Use ConsensusEngine result for validated composite and confidence
            composite = validation.weighted_composite_score
            bias_5d = AgentSignal(validation.consensus_signal)
            confidence_5d = max(0.30, min(0.90, validation.consensus_confidence))
        else:
            composite = contribs.composite_score
            bias_5d = AgentSignal.from_magnitude(composite)
            confidence_5d = max(0.30, min(0.90, raw_conf_avg - penalty))

        bias_10d = self._decay_signal(bias_5d)  # slight reversion toward neutral for 10d
        confidence_10d = max(0.20, confidence_5d - 0.05)  # longer horizon = less certain

        # --- Price targets ---
        atm_iv = (options.snapshot.atm_iv if options and options.snapshot else None)
        atr14 = (technical.signals.atr14 if technical and technical.signals else None)
        price_targets = self._build_price_targets(spot, composite, atm_iv=atm_iv, atr14=atr14)

        # --- Narrative components ---
        bull_case, bear_case = self._build_narratives(technical, options, positioning)
        risks = self._extract_risks(technical, options, positioning)
        uncertainties = session.disagreement_summaries() if hasattr(session, "disagreement_summaries") else []
        invalidations = self._build_invalidations(price_targets, technical)

        # Determine next step: high penalty → request RiskAgent; no inputs → insufficient
        next_agent_request = None
        next_agent_reason = None
        if len(obtained) == 0:
            trace.append("No contributing agent reports available")
        elif penalty > 0.20:
            next_agent_request = "RiskAgent"
            next_agent_reason = (
                f"Forecast confidence reduced by {penalty:.0%} due to disagreements; "
                "risk validation recommended"
            )
            trace.append(f"High penalty ({penalty:.0%}) detected; requesting RiskAgent")

        plan = self._make_plan(
            symbol=symbol,
            current_hypothesis=hypothesis,
            required_evidence=required,
            evidence_obtained=obtained,
            reasoning_trace=trace,
            next_agent_request=next_agent_request,
            next_agent_reason=next_agent_reason,
        )

        confidence = ConfidenceScore(
            value=confidence_5d,
            evidence_weight=min(len(conf_values) / 3, 1.0),
            signal_alignment=max(0.0, 1.0 - abs(composite) * 0.5),
            data_quality=(market_data.data_quality.overall if market_data else 0.7),
        )

        return ForecastReport(
            symbol=symbol,
            epistemic_layer=EpistemicLabel.INFERENCE,
            agent_name=self.agent_name,
            confidence=confidence,
            signal=bias_5d,
            bias_5d=bias_5d,
            bias_10d=bias_10d,
            confidence_5d=confidence_5d,
            confidence_10d=confidence_10d,
            price_targets=price_targets,
            contributions=contribs,
            bull_case=bull_case,
            bear_case=bear_case,
            key_risks=risks,
            key_uncertainties=uncertainties,
            invalidation_triggers=invalidations,
            disagreements_considered=len(session.disagreements),
            confidence_reduced_by=penalty,
            plan=plan,
        )

    # ------------------------------------------------------------------

    def _build_contributions(
        self,
        technical: Optional[TechnicalReport],
        options: Optional[OptionsFlowReport],
        positioning: Optional[MMPositioningReport],
    ) -> SignalContributions:
        ta_sig = technical.signal if technical else None
        op_sig = options.signal if options else None
        mm_sig = positioning.signal if positioning else None

        ta_conf = technical.confidence.adjusted if technical else 0.0
        op_conf = options.confidence.adjusted if options else 0.0
        mm_conf = positioning.confidence.adjusted if positioning else 0.0

        result = self._tool_data(
            "aggregate_forecast_signals",
            technical_signal=ta_sig.value if ta_sig else None,
            options_signal=op_sig.value if op_sig else None,
            mm_signal=mm_sig.value if mm_sig else None,
            technical_confidence=ta_conf,
            options_confidence=op_conf,
            mm_confidence=mm_conf,
        ) or {}

        return SignalContributions(
            technical_signal=ta_sig,
            options_signal=op_sig,
            mm_signal=mm_sig,
            technical_confidence=ta_conf,
            options_confidence=op_conf,
            mm_confidence=mm_conf,
            composite_score=result.get("composite_score", 0.0),
        )

    def _build_price_targets(
        self,
        spot: float,
        composite: float,
        atm_iv: Optional[float],
        atr14: Optional[float],
    ) -> PriceTargets:
        result = self._tool_data(
            "estimate_weekly_move",
            spot=spot,
            atm_iv=atm_iv,
            atr14=atr14,
            composite=composite,
        ) or {}

        return PriceTargets(
            point_estimate=result.get("point_estimate", spot or 100.0),
            range_1sigma_low=result.get("range_1sigma_low", spot or 100.0),
            range_1sigma_high=result.get("range_1sigma_high", spot or 100.0),
            range_2sigma_low=result.get("range_2sigma_low", spot or 100.0),
            range_2sigma_high=result.get("range_2sigma_high", spot or 100.0),
            bull_invalidation=result.get("bull_invalidation", spot or 100.0),
            bear_invalidation=result.get("bear_invalidation", spot or 100.0),
            iv_based=result.get("iv_based", False),
        )

    def _build_narratives(self, ta, op, mm) -> tuple[str, str]:
        bull_parts = []
        bear_parts = []
        if ta:
            findings = ta.interpretation.key_findings if ta.interpretation else []
            if ta.signal in {AgentSignal.BULLISH, AgentSignal.STRONGLY_BULLISH}:
                bull_parts.extend(findings[:2])
            else:
                bear_parts.extend(findings[:2])
        if op:
            findings = op.interpretation.key_findings if op.interpretation else []
            if op.signal in {AgentSignal.BULLISH, AgentSignal.STRONGLY_BULLISH}:
                bull_parts.extend(findings[:2])
            else:
                bear_parts.extend(findings[:2])

        bull_case = " | ".join(bull_parts) if bull_parts else "No clear bullish signals identified."
        bear_case = " | ".join(bear_parts) if bear_parts else "No clear bearish signals identified."
        return bull_case, bear_case

    def _extract_risks(self, ta, op, mm) -> list[str]:
        risks = []
        if ta and ta.interpretation and ta.interpretation.contradicting_signals:
            risks.extend(ta.interpretation.contradicting_signals[:2])
        if op and op.interpretation and op.interpretation.contradicting_signals:
            risks.extend(op.interpretation.contradicting_signals[:2])
        if mm and mm.positioning and mm.positioning.regime_transition_risk > 0.4:
            risks.append(f"Gamma flip proximity (transition risk {mm.positioning.regime_transition_risk:.1%})")
        return risks

    def _build_invalidations(self, pt: PriceTargets, ta: Optional[TechnicalReport]) -> list[str]:
        inv = [
            f"Bullish thesis invalidated if close below {pt.bull_invalidation:.2f}",
            f"Bearish thesis invalidated if close above {pt.bear_invalidation:.2f}",
        ]
        if ta and ta.signals and ta.signals.ema200:
            inv.append(f"200-EMA at {ta.signals.ema200:.2f} is a critical structural level")
        return inv

    @staticmethod
    def _decay_signal(sig: AgentSignal) -> AgentSignal:
        """10d signal is one step toward neutral vs 5d."""
        return sig.step_toward_neutral()

    def _get_spot(self, symbol: str) -> float:
        bars_data = self._tool_data("fetch_ohlcv", symbol=symbol, lookback_days=5)
        if bars_data:
            return bars_data[-1].get("close", 0.0)
        return 0.0
