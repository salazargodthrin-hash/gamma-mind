"""DisagreementDetector — identifies cross-agent conflicts."""

from __future__ import annotations

from typing import Optional

from gamma_mind.multi_agent.schemas.base import AgentSignal, BaseAgentOutput
from gamma_mind.multi_agent.schemas.forecast import ForecastReport
from gamma_mind.multi_agent.schemas.options import OptionsFlowReport
from gamma_mind.multi_agent.schemas.positioning import MMPositioningReport
from gamma_mind.multi_agent.schemas.risk import RiskReport, RiskSeverity
from gamma_mind.multi_agent.schemas.session import (
    AnalysisSession,
    DisagreementRecord,
    DisagreementType,
)
from gamma_mind.multi_agent.schemas.strategy import StrategyReport
from gamma_mind.multi_agent.schemas.technical import TechnicalReport

# Minimum confidence for a signal to be considered "high confidence"
_HIGH_CONF_THRESHOLD = 0.55
# Penalty applied to forecast confidence per directional disagreement
_DIRECTIONAL_PENALTY = 0.10
_MAGNITUDE_PENALTY = 0.05
_PRICE_TARGET_PENALTY = 0.05
_RISK_VETO_PENALTY = 0.15


class DisagreementDetector:
    """Scans all specialist outputs and records disagreements in the session.

    Four disagreement types (from the schema):
    1. DIRECTIONAL   — two agents have opposite bias signals (both high confidence)
    2. MAGNITUDE     — same direction but widely different confidence levels
    3. PRICE_TARGET  — options expected move and technical ATR forecast diverge significantly
    4. RISK_VETO     — risk agent vetoes a strategy proposed by strategy agent
    """

    def detect_all(
        self,
        session: AnalysisSession,
        technical: Optional[TechnicalReport] = None,
        options: Optional[OptionsFlowReport] = None,
        positioning: Optional[MMPositioningReport] = None,
        forecast: Optional[ForecastReport] = None,
        strategy: Optional[StrategyReport] = None,
        risk: Optional[RiskReport] = None,
    ) -> int:
        """Detect all disagreement types and record them in the session.

        Returns the total number of disagreements found.
        """
        count = 0
        count += self._check_directional(session, technical, options)
        count += self._check_directional_ta_vs_mm(session, technical, positioning)
        count += self._check_directional_op_vs_mm(session, options, positioning)
        count += self._check_magnitude(session, technical, options)
        count += self._check_price_target(session, options, forecast)
        count += self._check_risk_veto(session, strategy, risk)
        return count

    # ------------------------------------------------------------------

    def _check_directional(
        self,
        session: AnalysisSession,
        ta: Optional[TechnicalReport],
        op: Optional[OptionsFlowReport],
    ) -> int:
        if not ta or not op:
            return 0
        ta_sig = ta.signal
        op_sig = op.signal
        ta_conf = ta.confidence.adjusted
        op_conf = op.confidence.adjusted

        # Only flag if both have high confidence and signals are opposite
        if (
            ta_sig
            and op_sig
            and ta_sig.is_opposite(op_sig)
            and ta_conf >= _HIGH_CONF_THRESHOLD
            and op_conf >= _HIGH_CONF_THRESHOLD
        ):
            rec = DisagreementRecord(
                disagreement_type=DisagreementType.DIRECTIONAL,
                agent_a="TechnicalAnalysisAgent",
                agent_b="OptionsFlowAgent",
                description=(
                    f"Technical signal is {ta_sig.value} ({ta_conf:.0%} confidence) "
                    f"while options signal is {op_sig.value} ({op_conf:.0%} confidence)."
                ),
                agent_a_value=ta_sig.value,
                agent_b_value=op_sig.value,
                confidence_penalty=_DIRECTIONAL_PENALTY,
            )
            session.add_disagreement(rec)
            return 1
        return 0

    def _check_directional_ta_vs_mm(
        self,
        session: AnalysisSession,
        ta: Optional[TechnicalReport],
        mm: Optional[MMPositioningReport],
    ) -> int:
        if not ta or not mm:
            return 0
        ta_sig = ta.signal
        mm_sig = mm.signal
        ta_conf = ta.confidence.adjusted
        mm_conf = mm.confidence.adjusted
        if (
            ta_sig
            and mm_sig
            and ta_sig.is_opposite(mm_sig)
            and ta_conf >= _HIGH_CONF_THRESHOLD
            and mm_conf >= _HIGH_CONF_THRESHOLD
        ):
            rec = DisagreementRecord(
                disagreement_type=DisagreementType.DIRECTIONAL,
                agent_a="TechnicalAnalysisAgent",
                agent_b="MarketMakerPositioningAgent",
                description=(
                    f"Technical signal is {ta_sig.value} ({ta_conf:.0%} confidence) "
                    f"while MM positioning signal is {mm_sig.value} ({mm_conf:.0%} confidence)."
                ),
                agent_a_value=ta_sig.value,
                agent_b_value=mm_sig.value,
                confidence_penalty=_DIRECTIONAL_PENALTY,
            )
            session.add_disagreement(rec)
            return 1
        return 0

    def _check_directional_op_vs_mm(
        self,
        session: AnalysisSession,
        op: Optional[OptionsFlowReport],
        mm: Optional[MMPositioningReport],
    ) -> int:
        if not op or not mm:
            return 0
        op_sig = op.signal
        mm_sig = mm.signal
        op_conf = op.confidence.adjusted
        mm_conf = mm.confidence.adjusted
        if (
            op_sig
            and mm_sig
            and op_sig.is_opposite(mm_sig)
            and op_conf >= _HIGH_CONF_THRESHOLD
            and mm_conf >= _HIGH_CONF_THRESHOLD
        ):
            rec = DisagreementRecord(
                disagreement_type=DisagreementType.DIRECTIONAL,
                agent_a="OptionsFlowAgent",
                agent_b="MarketMakerPositioningAgent",
                description=(
                    f"Options flow signal is {op_sig.value} ({op_conf:.0%} confidence) "
                    f"while MM positioning signal is {mm_sig.value} ({mm_conf:.0%} confidence)."
                ),
                agent_a_value=op_sig.value,
                agent_b_value=mm_sig.value,
                confidence_penalty=_DIRECTIONAL_PENALTY,
            )
            session.add_disagreement(rec)
            return 1
        return 0

    def _check_magnitude(
        self,
        session: AnalysisSession,
        ta: Optional[TechnicalReport],
        op: Optional[OptionsFlowReport],
    ) -> int:
        if not ta or not op:
            return 0
        ta_conf = ta.confidence.adjusted
        op_conf = op.confidence.adjusted

        # Same direction, but confidence gap > 0.30
        ta_sig = ta.signal
        op_sig = op.signal
        if not ta_sig or not op_sig:
            return 0
        if not ta_sig.is_opposite(op_sig) and abs(ta_conf - op_conf) > 0.30:
            rec = DisagreementRecord(
                disagreement_type=DisagreementType.MAGNITUDE,
                agent_a="TechnicalAnalysisAgent",
                agent_b="OptionsFlowAgent",
                description=(
                    f"Both signals point {ta_sig.value} but confidence diverges: "
                    f"technical {ta_conf:.0%} vs options {op_conf:.0%}."
                ),
                agent_a_value=f"{ta_conf:.0%}",
                agent_b_value=f"{op_conf:.0%}",
                confidence_penalty=_MAGNITUDE_PENALTY,
            )
            session.add_disagreement(rec)
            return 1
        return 0

    def _check_price_target(
        self,
        session: AnalysisSession,
        op: Optional[OptionsFlowReport],
        fc: Optional[ForecastReport],
    ) -> int:
        if not op or not fc:
            return 0
        iv_move = op.interpretation.expected_weekly_move if op.interpretation else None
        if not iv_move or not fc.price_targets:
            return 0

        # Compare IV-implied weekly move vs price target range width
        pt = fc.price_targets
        ta_range = (pt.range_1sigma_high - pt.range_1sigma_low) / 2  # one-sided

        if pt.point_estimate and abs(ta_range - iv_move) / max(iv_move, 0.01) > 0.40:
            rec = DisagreementRecord(
                disagreement_type=DisagreementType.PRICE_TARGET,
                agent_a="OptionsFlowAgent",
                agent_b="ForecastAgent",
                description=(
                    f"IV-implied weekly move ({iv_move:.2f}) "
                    f"diverges >40% from forecast range half-width ({ta_range:.2f})."
                ),
                agent_a_value=f"{iv_move:.2f}",
                agent_b_value=f"{ta_range:.2f}",
                confidence_penalty=_PRICE_TARGET_PENALTY,
            )
            session.add_disagreement(rec)
            return 1
        return 0

    def _check_risk_veto(
        self,
        session: AnalysisSession,
        strategy: Optional[StrategyReport],
        risk: Optional[RiskReport],
    ) -> int:
        if not strategy or not risk:
            return 0
        count = 0
        for vetoed_type in risk.strategies_vetoed:
            matching = [c for c in strategy.candidates if c.strategy_type.value == vetoed_type]
            for candidate in matching:
                veto_flag = next(
                    (f for f in risk.risk_flags if f.vetoes_strategy == vetoed_type), None
                )
                reason = veto_flag.description if veto_flag else "CRITICAL risk flag"
                # Mark candidate as avoided
                candidate.avoid = True
                candidate.avoid_reason = reason
                rec = DisagreementRecord(
                    disagreement_type=DisagreementType.RISK_VETO,
                    agent_a="RiskAgent",
                    agent_b="StrategyAgent",
                    description=f"RiskAgent vetoed strategy '{vetoed_type}': {reason}",
                    agent_a_value="VETO",
                    agent_b_value=vetoed_type,
                    confidence_penalty=_RISK_VETO_PENALTY,
                )
                session.add_disagreement(rec)
                count += 1
        return count

    # ------------------------------------------------------------------
    # Agreement identification
    # ------------------------------------------------------------------

    def identify_agreements(
        self,
        technical: Optional[TechnicalReport] = None,
        options: Optional[OptionsFlowReport] = None,
        positioning: Optional[MMPositioningReport] = None,
    ) -> list[dict]:
        """Return a list of cross-agent agreement points.

        Each item is a dict with keys:
        - agents: list[str]
        - signal: str (AgentSignal.value)
        - description: str
        - strength: float (average adjusted confidence)
        """
        inputs: list[tuple[str, object, float]] = []
        if technical is not None:
            inputs.append(("TechnicalAnalysisAgent", technical.signal, technical.confidence.adjusted))
        if options is not None:
            inputs.append(("OptionsFlowAgent", options.signal, options.confidence.adjusted))
        if positioning is not None:
            inputs.append(("MarketMakerPositioningAgent", positioning.signal, positioning.confidence.adjusted))

        if len(inputs) < 2:
            return []

        agreements: list[dict] = []

        bullish = [(n, s, c) for n, s, c in inputs if s.is_bullish()]
        bearish = [(n, s, c) for n, s, c in inputs if s.is_bearish()]

        if len(bullish) >= 2:
            names = [n for n, _, _ in bullish]
            avg_conf = sum(c for _, _, c in bullish) / len(bullish)
            signals = [s for _, s, _ in bullish]
            min_mag = min(s.magnitude() for s in signals)
            agreed = next((s for s in signals if abs(s.magnitude() - min_mag) < 0.01), signals[0])
            agreements.append({
                "agents": names,
                "signal": agreed.value,
                "description": (
                    f"{' and '.join(names)} agree on bullish bias "
                    f"(avg confidence {avg_conf:.0%})"
                ),
                "strength": avg_conf,
            })

        if len(bearish) >= 2:
            names = [n for n, _, _ in bearish]
            avg_conf = sum(c for _, _, c in bearish) / len(bearish)
            signals = [s for _, s, _ in bearish]
            max_mag = max(s.magnitude() for s in signals)
            agreed = next((s for s in signals if abs(s.magnitude() - max_mag) < 0.01), signals[0])
            agreements.append({
                "agents": names,
                "signal": agreed.value,
                "description": (
                    f"{' and '.join(names)} agree on bearish bias "
                    f"(avg confidence {avg_conf:.0%})"
                ),
                "strength": avg_conf,
            })

        return agreements
