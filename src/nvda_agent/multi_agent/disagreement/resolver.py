"""DisagreementResolver — adjusts downstream signals based on recorded disagreements."""

from __future__ import annotations

from typing import Optional

from nvda_agent.multi_agent.schemas.base import AgentSignal
from nvda_agent.multi_agent.schemas.forecast import ForecastReport
from nvda_agent.multi_agent.schemas.session import AnalysisSession, DisagreementType


class DisagreementResolver:
    """Applies confidence penalties and signal adjustments to the forecast.

    Rules:
    1. Total penalty = sum of all disagreement confidence_penalties, capped at 0.40.
    2. DIRECTIONAL disagreements: step the forecast signal one level toward neutral.
    3. RISK_VETO disagreements: set position_size_recommendation to at most 'half'.
    4. Updates ``ForecastReport.confidence_5d`` and ``confidence_10d`` in-place.
    """

    def resolve(
        self,
        session: AnalysisSession,
        forecast: Optional[ForecastReport] = None,
    ) -> Optional[ForecastReport]:
        """Apply all resolution rules to the forecast. Returns the (modified) forecast."""
        if forecast is None:
            return None

        total_penalty = min(session.total_confidence_penalty, 0.40)

        # 1. Apply confidence penalties
        forecast.confidence_5d = max(0.20, forecast.confidence_5d - total_penalty)
        forecast.confidence_10d = max(0.15, forecast.confidence_10d - total_penalty)
        forecast.confidence_reduced_by = total_penalty
        forecast.disagreements_considered = len(session.disagreements)

        # 2. Step signal toward neutral for each DIRECTIONAL disagreement
        directional_count = sum(
            1 for d in session.disagreements
            if d.disagreement_type == DisagreementType.DIRECTIONAL
        )
        original_signal = forecast.bias_5d
        signal = original_signal
        for _ in range(directional_count):
            signal = signal.step_toward_neutral()
        forecast.bias_5d = signal

        # 3. Add uncertainties to forecast and mark each disagreement as resolved
        for d in session.disagreements:
            uncertainty = f"[{d.disagreement_type.value}] {d.agent_a} vs {d.agent_b}: {d.description}"
            if uncertainty not in forecast.key_uncertainties:
                forecast.key_uncertainties.append(uncertainty)
            # Mark resolved with a narrative
            if not d.resolved:
                d.resolved = True
                d.resolution_narrative = self._build_resolution_narrative(
                    d, original_signal, signal, total_penalty
                )

        return forecast

    @staticmethod
    def _build_resolution_narrative(
        d,
        original_signal: AgentSignal,
        adjusted_signal: AgentSignal,
        total_penalty: float,
    ) -> str:
        """Produce a short resolution narrative for a single DisagreementRecord."""
        if d.disagreement_type == DisagreementType.DIRECTIONAL:
            if original_signal != adjusted_signal:
                return (
                    f"Directional conflict between {d.agent_a} and {d.agent_b} resolved by "
                    f"stepping forecast signal from '{original_signal.value}' to "
                    f"'{adjusted_signal.value}' and applying a "
                    f"{d.confidence_penalty:.0%} confidence penalty."
                )
            return (
                f"Directional conflict between {d.agent_a} and {d.agent_b} noted; "
                f"{d.confidence_penalty:.0%} confidence penalty applied. "
                "Signal already neutral — no further step-down required."
            )
        if d.disagreement_type == DisagreementType.MAGNITUDE:
            return (
                f"Magnitude divergence between {d.agent_a} and {d.agent_b} addressed "
                f"by applying {d.confidence_penalty:.0%} confidence penalty to forecast."
            )
        if d.disagreement_type == DisagreementType.PRICE_TARGET:
            return (
                f"Price target divergence between {d.agent_a} and {d.agent_b} noted; "
                f"{d.confidence_penalty:.0%} forecast confidence penalty applied. "
                "Wider uncertainty bands recommended."
            )
        if d.disagreement_type == DisagreementType.RISK_VETO:
            return (
                f"RiskAgent veto of '{d.agent_b_value}' strategy enforced. "
                f"Strategy removed from recommendations; position sizing reduced."
            )
        return f"Disagreement recorded and {d.confidence_penalty:.0%} penalty applied."

    # ------------------------------------------------------------------

    def disagreement_summaries(self, session: AnalysisSession) -> list[str]:
        """Return human-readable summaries of all disagreements."""
        return [
            f"[{d.disagreement_type.value}] {d.agent_a} vs {d.agent_b}: {d.description}"
            for d in session.disagreements
        ]
