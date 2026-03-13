"""ConsensusEngine — confidence-weighted cross-agent signal synthesis.

Produces a ValidationReport that captures:
- Which agents agree / disagree
- The confidence-weighted composite directional signal
- Agreement points (multiple agents in same direction)
- Conflict points (agents in opposite directions or high magnitude gap)
- A one-paragraph narrative summary
"""

from __future__ import annotations

from typing import Optional

from nvda_agent.multi_agent.schemas.base import AgentSignal
from nvda_agent.multi_agent.schemas.forecast import ForecastReport
from nvda_agent.multi_agent.schemas.options import OptionsFlowReport
from nvda_agent.multi_agent.schemas.positioning import MMPositioningReport
from nvda_agent.multi_agent.schemas.session import AnalysisSession, DisagreementType
from nvda_agent.multi_agent.schemas.technical import TechnicalReport
from nvda_agent.multi_agent.schemas.validation import (
    AgreementPoint,
    ConflictPoint,
    SignalWeight,
    ValidationReport,
)

# Prior weight allocation (must sum to 1.0 across active agents)
_WEIGHTS: dict[str, float] = {
    "TechnicalAnalysisAgent": 0.40,
    "OptionsFlowAgent": 0.40,
    "MarketMakerPositioningAgent": 0.20,
}

# Threshold below which a signal is treated as neutral for agreement detection
_MAGNITUDE_THRESHOLD = 0.15
# Minimum confidence for a signal to participate in consensus
_MIN_CONF = 0.10
# Minimum confidence gap to flag a MAGNITUDE conflict
_MAGNITUDE_CONF_GAP = 0.30


class ConsensusEngine:
    """Synthesises Phase 1 agent signals into a structured ValidationReport.

    Usage::

        engine = ConsensusEngine()
        report = engine.synthesize(
            session=session,
            technical=technical_report,
            options=options_report,
            positioning=positioning_report,
        )
        session.validation_report = report
    """

    def synthesize(
        self,
        session: AnalysisSession,
        technical: Optional[TechnicalReport] = None,
        options: Optional[OptionsFlowReport] = None,
        positioning: Optional[MMPositioningReport] = None,
        forecast: Optional[ForecastReport] = None,
    ) -> ValidationReport:
        """Compute cross-agent consensus from Phase 1 outputs.

        Parameters
        ----------
        session:
            Active analysis session (used to read recorded disagreements).
        technical:
            TechnicalAnalysisAgent output.
        options:
            OptionsFlowAgent output.
        positioning:
            MarketMakerPositioningAgent output.
        forecast:
            Optional ForecastReport — if provided its penalty is carried forward.

        Returns
        -------
        ValidationReport
            Fully populated validation report.
        """
        symbol = session.symbol
        agents_considered: list[str] = []
        agents_missing: list[str] = []

        # ------------------------------------------------------------------
        # 1. Gather per-agent signals and compute SignalWeights
        # ------------------------------------------------------------------
        agent_inputs: list[tuple[str, AgentSignal, float]] = []  # (name, signal, adjusted_conf)

        if technical is not None:
            agent_inputs.append(
                ("TechnicalAnalysisAgent", technical.signal, technical.confidence.adjusted)
            )
            agents_considered.append("TechnicalAnalysisAgent")
        else:
            agents_missing.append("TechnicalAnalysisAgent")

        if options is not None:
            agent_inputs.append(
                ("OptionsFlowAgent", options.signal, options.confidence.adjusted)
            )
            agents_considered.append("OptionsFlowAgent")
        else:
            agents_missing.append("OptionsFlowAgent")

        if positioning is not None:
            agent_inputs.append(
                ("MarketMakerPositioningAgent", positioning.signal, positioning.confidence.adjusted)
            )
            agents_considered.append("MarketMakerPositioningAgent")
        else:
            agents_missing.append("MarketMakerPositioningAgent")

        # Re-normalise weights across available agents
        raw_weights = {name: _WEIGHTS.get(name, 0.1) for name, _, _ in agent_inputs}
        total_w = sum(raw_weights.values()) or 1.0
        norm_weights = {k: v / total_w for k, v in raw_weights.items()}

        signal_weights: list[SignalWeight] = []
        weighted_magnitude = 0.0
        total_evidence_weight = 0.0

        for name, sig, conf in agent_inputs:
            if conf < _MIN_CONF:
                continue
            w = norm_weights.get(name, 0.0)
            mag = sig.magnitude()
            contribution = mag * w * conf
            weighted_magnitude += contribution
            total_evidence_weight += w * conf
            signal_weights.append(SignalWeight(
                agent_name=name,
                signal=sig.value,
                confidence=conf,
                weight=w,
                weighted_magnitude=contribution,
            ))

        # Normalise composite to [-1, +1]
        composite = (weighted_magnitude / total_evidence_weight) if total_evidence_weight > 0 else 0.0
        composite = max(-1.0, min(1.0, composite))

        # ------------------------------------------------------------------
        # 2. Identify agreement points
        # ------------------------------------------------------------------
        agreement_points = self._find_agreements(agent_inputs)

        # ------------------------------------------------------------------
        # 3. Identify conflict points from session disagreements
        # ------------------------------------------------------------------
        conflict_points = self._find_conflicts(session, agent_inputs)

        # ------------------------------------------------------------------
        # 4. Compute consensus signal and confidence
        # ------------------------------------------------------------------
        consensus_signal = AgentSignal.from_magnitude(composite)

        # Average confidence of contributing agents (weighted)
        if signal_weights:
            raw_conf = sum(sw.confidence * sw.weight for sw in signal_weights) / (
                sum(sw.weight for sw in signal_weights) or 1.0
            )
        else:
            raw_conf = 0.20

        # Apply disagreement penalties
        penalty = min(session.total_confidence_penalty, 0.40)
        consensus_confidence = max(0.10, min(0.90, raw_conf - penalty))

        # ------------------------------------------------------------------
        # 5. Build narrative
        # ------------------------------------------------------------------
        narrative = self._build_narrative(
            symbol=symbol,
            signal_weights=signal_weights,
            agreement_points=agreement_points,
            conflict_points=conflict_points,
            consensus_signal=consensus_signal,
            consensus_confidence=consensus_confidence,
            penalty=penalty,
        )

        return ValidationReport(
            symbol=symbol,
            signal_weights=signal_weights,
            agreement_points=agreement_points,
            conflict_points=conflict_points,
            consensus_signal=consensus_signal.value,
            consensus_confidence=consensus_confidence,
            weighted_composite_score=composite,
            total_evidence_weight=total_evidence_weight,
            disagreement_penalty_applied=penalty,
            validation_narrative=narrative,
            agents_considered=agents_considered,
            agents_missing=agents_missing,
        )

    # ------------------------------------------------------------------
    # Agreement detection
    # ------------------------------------------------------------------

    def _find_agreements(
        self, agent_inputs: list[tuple[str, AgentSignal, float]]
    ) -> list[AgreementPoint]:
        """Identify groups of agents that agree on direction."""
        agreements: list[AgreementPoint] = []

        # Group agents by directional bucket: bullish, bearish, neutral/inconclusive
        bullish = [(n, s, c) for n, s, c in agent_inputs if s.is_bullish()]
        bearish = [(n, s, c) for n, s, c in agent_inputs if s.is_bearish()]
        neutral = [(n, s, c) for n, s, c in agent_inputs if s.is_neutral()]

        if len(bullish) >= 2:
            names = [n for n, _, _ in bullish]
            avg_conf = sum(c for _, _, c in bullish) / len(bullish)
            # Find shared signal level (use the least aggressive for conservative summary)
            signals_sorted = sorted(bullish, key=lambda x: x[1].magnitude())
            agreed_signal = signals_sorted[0][1]  # most conservative bullish
            agreements.append(AgreementPoint(
                agents=names,
                description=(
                    f"{' and '.join(names)} all show bullish signals "
                    f"(avg confidence {avg_conf:.0%})"
                ),
                signal=agreed_signal.value,
                strength=avg_conf,
            ))

        if len(bearish) >= 2:
            names = [n for n, _, _ in bearish]
            avg_conf = sum(c for _, _, c in bearish) / len(bearish)
            signals_sorted = sorted(bearish, key=lambda x: x[1].magnitude(), reverse=True)
            agreed_signal = signals_sorted[0][1]  # most conservative bearish
            agreements.append(AgreementPoint(
                agents=names,
                description=(
                    f"{' and '.join(names)} all show bearish signals "
                    f"(avg confidence {avg_conf:.0%})"
                ),
                signal=agreed_signal.value,
                strength=avg_conf,
            ))

        # Full unanimity (all 3 agree on same direction)
        if len(bullish) == len(agent_inputs) and len(agent_inputs) >= 2:
            # Already covered above; mark unanimity explicitly
            pass  # agreement already captured above

        return agreements

    # ------------------------------------------------------------------
    # Conflict detection (mirroring DisagreementDetector logic for ConflictPoint)
    # ------------------------------------------------------------------

    def _find_conflicts(
        self,
        session: AnalysisSession,
        agent_inputs: list[tuple[str, AgentSignal, float]],
    ) -> list[ConflictPoint]:
        """Derive ConflictPoints from session disagreements and direct signal comparison."""
        conflicts: list[ConflictPoint] = []
        seen_pairs: set[frozenset[str]] = set()

        # --- From recorded disagreements ---
        for d in session.disagreements:
            pair = frozenset([d.agent_a, d.agent_b])
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            conflicts.append(ConflictPoint(
                agent_a=d.agent_a,
                agent_b=d.agent_b,
                description=d.description,
                conflict_type=d.disagreement_type.value,
                severity=d.severity,
                resolution=d.resolution_narrative,
            ))

        # --- Direct pair comparisons not yet in session ---
        agent_map = {name: (sig, conf) for name, sig, conf in agent_inputs}

        pairs_to_check = [
            ("TechnicalAnalysisAgent", "OptionsFlowAgent"),
            ("TechnicalAnalysisAgent", "MarketMakerPositioningAgent"),
            ("OptionsFlowAgent", "MarketMakerPositioningAgent"),
        ]

        for a_name, b_name in pairs_to_check:
            pair = frozenset([a_name, b_name])
            if pair in seen_pairs:
                continue
            if a_name not in agent_map or b_name not in agent_map:
                continue

            a_sig, a_conf = agent_map[a_name]
            b_sig, b_conf = agent_map[b_name]

            # Directional conflict
            if a_sig.is_opposite(b_sig) and a_conf >= 0.40 and b_conf >= 0.40:
                seen_pairs.add(pair)
                conflicts.append(ConflictPoint(
                    agent_a=a_name,
                    agent_b=b_name,
                    description=(
                        f"{a_name} is {a_sig.value} ({a_conf:.0%}) while "
                        f"{b_name} is {b_sig.value} ({b_conf:.0%})."
                    ),
                    conflict_type="directional",
                    severity="HIGH" if (a_conf >= 0.55 and b_conf >= 0.55) else "MEDIUM",
                ))
            # Magnitude divergence: same direction but wide confidence gap
            elif (
                not a_sig.is_opposite(b_sig)
                and abs(a_conf - b_conf) > _MAGNITUDE_CONF_GAP
            ):
                seen_pairs.add(pair)
                conflicts.append(ConflictPoint(
                    agent_a=a_name,
                    agent_b=b_name,
                    description=(
                        f"{a_name} ({a_sig.value} @ {a_conf:.0%}) and "
                        f"{b_name} ({b_sig.value} @ {b_conf:.0%}) agree on direction "
                        f"but confidence gap is {abs(a_conf - b_conf):.0%}."
                    ),
                    conflict_type="magnitude",
                    severity="MEDIUM",
                ))

        return conflicts

    # ------------------------------------------------------------------
    # Narrative
    # ------------------------------------------------------------------

    @staticmethod
    def _build_narrative(
        symbol: str,
        signal_weights: list[SignalWeight],
        agreement_points: list[AgreementPoint],
        conflict_points: list[ConflictPoint],
        consensus_signal: AgentSignal,
        consensus_confidence: float,
        penalty: float,
    ) -> str:
        parts: list[str] = []

        # Opening
        parts.append(
            f"Consensus for {symbol}: {consensus_signal.value} at {consensus_confidence:.0%} confidence."
        )

        # Individual signals
        if signal_weights:
            sig_summaries = [
                f"{sw.agent_name} ({sw.signal} @ {sw.confidence:.0%})"
                for sw in signal_weights
            ]
            parts.append("Agent signals: " + "; ".join(sig_summaries) + ".")

        # Agreements
        for ap in agreement_points:
            parts.append(f"Agreement: {ap.description}.")

        # Conflicts
        if conflict_points:
            for cp in conflict_points:
                parts.append(
                    f"Conflict [{cp.severity}]: {cp.agent_a} vs {cp.agent_b} — {cp.description}"
                )
        else:
            parts.append("No directional conflicts detected.")

        # Penalty
        if penalty > 0:
            parts.append(
                f"Confidence reduced by {penalty:.0%} due to detected disagreements."
            )

        return " ".join(parts)
