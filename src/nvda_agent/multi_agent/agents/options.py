"""OptionsFlowAgent — computes options analytics and interprets flow (FACT + INFERENCE)."""

from __future__ import annotations

from typing import Optional

from nvda_agent.multi_agent.agents.base import BaseAgent
from nvda_agent.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel
from nvda_agent.multi_agent.schemas.market_data import MarketDataReport
from nvda_agent.multi_agent.schemas.options import (
    OptionsFlowReport,
    OptionsInterpretation,
    OptionsSnapshot,
)
from nvda_agent.multi_agent.schemas.plan import EvidenceItem
from nvda_agent.multi_agent.schemas.session import AnalysisSession


class OptionsFlowAgent(BaseAgent):
    """Phase 1 agent — options metrics and flow interpretation.

    FACT: ``OptionsSnapshot`` (raw OI, GEX, walls, IV, max pain).
    INFERENCE: ``OptionsInterpretation`` (bias from combined signals).

    Decision boundaries:
    - Only uses options chain + risk-free rate. Does NOT use OHLCV data.
    - Does NOT recommend trade structures (that is StrategyAgent's role).
    - Signals are neutral when chain data is unavailable.
    """

    agent_name = "OptionsFlowAgent"

    def run(
        self,
        symbol: str,
        session: AnalysisSession,
        market_data: Optional[MarketDataReport] = None,
        **kwargs,
    ) -> OptionsFlowReport:
        hypothesis = (
            "Options flow (max pain, GEX, OI skew, IV) reveals directional positioning bias"
        )
        required = [
            EvidenceItem(description="Max pain strike", source="compute_max_pain"),
            EvidenceItem(description="GEX and gamma regime", source="compute_gex"),
            EvidenceItem(description="Call/put walls", source="compute_walls"),
            EvidenceItem(description="ATM IV", source="get_atm_iv"),
        ]
        obtained: list[EvidenceItem] = []
        trace: list[str] = []

        chain_data = (market_data.options_chain if market_data else None) or {}
        risk_free_rate = (market_data.risk_free_rate if market_data else None) or 0.05
        spot = (market_data.spot_price if market_data else None) or 0.0

        if not chain_data:
            chain_result = self._run_tool("fetch_options_chain", symbol=symbol)
            if chain_result.success:
                chain_data = chain_result.data
            rate_result = self._run_tool("fetch_risk_free_rate")
            if rate_result.success:
                risk_free_rate = (rate_result.data or {}).get("risk_free_rate", 0.05)

        if not chain_data:
            plan = self._make_plan(
                symbol=symbol,
                current_hypothesis=hypothesis,
                required_evidence=required,
                evidence_obtained=obtained,
                reasoning_trace=["Options chain unavailable; all analytics skipped"],
            )
            report = self._unavailable(symbol)
            report.plan = plan
            return report

        trace.append("Options chain obtained")

        # --- FACT layer ---
        max_pain_data = self._tool_data("compute_max_pain", chain_data=chain_data) or {}
        gex_data = self._tool_data("compute_gex", chain_data=chain_data, risk_free_rate=risk_free_rate) or {}
        walls_data = self._tool_data("compute_walls", chain_data=chain_data) or {}
        skew_data = self._tool_data("compute_oi_skew", chain_data=chain_data) or {}
        iv_data = self._tool_data("get_atm_iv", chain_data=chain_data) or {}

        if max_pain_data:
            required[0].obtained = True
            required[0].value_summary = str(max_pain_data.get("max_pain_strike"))
            obtained.append(required[0])
            trace.append(f"Max pain: {max_pain_data.get('max_pain_strike')}")
        if gex_data:
            required[1].obtained = True
            required[1].value_summary = f"regime={gex_data.get('regime', 'unavailable')}"
            obtained.append(required[1])
            trace.append(f"GEX regime: {gex_data.get('regime', 'unavailable')}")
        if walls_data:
            required[2].obtained = True
            required[2].value_summary = (
                f"call_wall={walls_data.get('call_wall')}, put_wall={walls_data.get('put_wall')}"
            )
            obtained.append(required[2])
            trace.append("Walls computed")
        if iv_data:
            required[3].obtained = True
            required[3].value_summary = f"atm_iv={iv_data.get('atm_iv')}"
            obtained.append(required[3])
            trace.append(f"ATM IV: {iv_data.get('atm_iv')}")

        snapshot = OptionsSnapshot(
            spot_price=spot or chain_data.get("spot_price", 0.0),
            max_pain=max_pain_data.get("max_pain_strike"),
            total_gex=gex_data.get("total_gex"),
            gamma_flip=gex_data.get("gamma_flip"),
            call_wall=walls_data.get("call_wall"),
            put_wall=walls_data.get("put_wall"),
            oi_weighted_close=walls_data.get("oi_weighted_close"),
            put_call_oi_ratio=skew_data.get("put_call_ratio"),
            oi_skew_interpretation=skew_data.get("interpretation", "balanced"),
            atm_iv=iv_data.get("atm_iv"),
            weekly_expected_move=iv_data.get("weekly_expected_move"),
            iv_environment=iv_data.get("iv_environment", "normal"),
            gamma_regime=gex_data.get("regime", "unavailable"),
        )

        # --- INFERENCE layer ---
        interpretation = self._interpret(snapshot)

        plan = self._make_plan(
            symbol=symbol,
            current_hypothesis=hypothesis,
            required_evidence=required,
            evidence_obtained=obtained,
            reasoning_trace=trace,
        )

        dq = (market_data.data_quality.overall if market_data else 0.7)
        confidence = ConfidenceScore(
            value=interpretation.composite_score,
            evidence_weight=0.8 if snapshot.atm_iv else 0.4,
            signal_alignment=interpretation.signal_agreement,
            data_quality=dq,
        )

        return OptionsFlowReport(
            symbol=symbol,
            epistemic_layer=EpistemicLabel.INFERENCE,
            agent_name=self.agent_name,
            confidence=confidence,
            signal=interpretation.bias,
            snapshot=snapshot,
            interpretation=interpretation,
            plan=plan,
        )

    # ------------------------------------------------------------------

    def _interpret(self, s: OptionsSnapshot) -> OptionsInterpretation:
        result = self._tool_data("score_options_signals", snapshot={
            "spot_price": s.spot_price,
            "max_pain": s.max_pain,
            "oi_skew_interpretation": s.oi_skew_interpretation,
            "gamma_regime": s.gamma_regime,
            "call_wall": s.call_wall,
            "put_wall": s.put_wall,
            "weekly_expected_move": s.weekly_expected_move,
            "iv_environment": s.iv_environment,
        }) or {}

        return OptionsInterpretation(
            bias=AgentSignal(result.get("bias", "inconclusive")),
            composite_score=abs(result.get("composite", 0.0)),
            signal_agreement=result.get("agreement", 0.5),
            key_findings=result.get("key_findings", []),
            contradicting_signals=result.get("contradicting_signals", []),
            iv_environment=s.iv_environment or "normal",
            max_pain_distance_pct=result.get("max_pain_distance_pct"),
            expected_weekly_move=result.get("expected_weekly_move"),
        )

    def _unavailable(self, symbol: str) -> OptionsFlowReport:
        snapshot = OptionsSnapshot(spot_price=0.0)
        interpretation = OptionsInterpretation(
            bias=AgentSignal.INCONCLUSIVE,
            composite_score=0.0,
            signal_agreement=0.0,
            key_findings=["Options chain data unavailable"],
            contradicting_signals=[],
            iv_environment="unknown",
        )
        return OptionsFlowReport(
            symbol=symbol,
            epistemic_layer=EpistemicLabel.INFERENCE,
            agent_name=self.agent_name,
            confidence=ConfidenceScore.unavailable(),
            signal=AgentSignal.INCONCLUSIVE,
            snapshot=snapshot,
            interpretation=interpretation,
        )
