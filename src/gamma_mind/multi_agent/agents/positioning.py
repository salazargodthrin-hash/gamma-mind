"""MarketMakerPositioningAgent — infers dealer hedging dynamics (INFERENCE)."""

from __future__ import annotations

from typing import Optional

from gamma_mind.multi_agent.agents.base import BaseAgent
from gamma_mind.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel
from gamma_mind.multi_agent.schemas.market_data import MarketDataReport
from gamma_mind.multi_agent.schemas.options import OptionsFlowReport
from gamma_mind.multi_agent.schemas.plan import EvidenceItem
from gamma_mind.multi_agent.schemas.positioning import MMPositioningReport, PositioningModel
from gamma_mind.multi_agent.schemas.session import AnalysisSession


class MarketMakerPositioningAgent(BaseAgent):
    """Phase 1 agent — infers market maker / dealer positioning.

    Inputs: options chain (via MarketDataReport or direct fetch).
    Output: ``MMPositioningReport`` (INFERENCE).

    Decision boundaries:
    - Models DEALER hedging dynamics only — NOT retail sentiment.
    - ``dealer_spot_hedge_bias`` describes dealer's hedging direction,
      which is OPPOSITE to what would move the market.
    - Does NOT recommend trades.
    """

    agent_name = "MarketMakerPositioningAgent"

    def run(
        self,
        symbol: str,
        session: AnalysisSession,
        market_data: Optional[MarketDataReport] = None,
        options_report: Optional[OptionsFlowReport] = None,
        **kwargs,
    ) -> MMPositioningReport:
        hypothesis = (
            "Market maker delta-hedging dynamics create measurable price friction "
            "at GEX-weighted strikes"
        )
        required = [
            EvidenceItem(description="GEX data", source="compute_gex"),
            EvidenceItem(description="Walls data", source="compute_walls"),
            EvidenceItem(description="ATM IV", source="get_atm_iv"),
            EvidenceItem(description="Options snapshot max pain", source="options_report"),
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

        gex_data = self._tool_data("compute_gex", chain_data=chain_data, risk_free_rate=risk_free_rate) or {}
        walls_data = self._tool_data("compute_walls", chain_data=chain_data) or {}
        iv_data = self._tool_data("get_atm_iv", chain_data=chain_data) or {}

        if gex_data:
            required[0].obtained = True
            required[0].value_summary = f"regime={gex_data.get('regime', 'unavailable')}"
            obtained.append(required[0])
            trace.append(f"GEX regime: {gex_data.get('regime', 'unavailable')}")
        if walls_data:
            required[1].obtained = True
            obtained.append(required[1])
            trace.append("Walls data obtained")
        if iv_data:
            required[2].obtained = True
            required[2].value_summary = f"atm_iv={iv_data.get('atm_iv')}"
            obtained.append(required[2])
            trace.append(f"ATM IV: {iv_data.get('atm_iv')}")
        if options_report and options_report.snapshot:
            required[3].obtained = True
            required[3].value_summary = f"max_pain={options_report.snapshot.max_pain}"
            obtained.append(required[3])
            trace.append("Options snapshot max pain available")

        positioning = self._build_positioning_model(
            gex_data=gex_data,
            walls_data=walls_data,
            iv_data=iv_data,
            spot=spot,
            options_snap=options_report.snapshot if options_report else None,
        )

        # Confidence: higher when GEX data is full
        gamma_avail = gex_data.get("gamma_availability", "unavailable")
        data_quality = {"full": 0.9, "partial": 0.6, "unavailable": 0.3}.get(gamma_avail, 0.3)

        # Determine next step: unavailable GEX → insufficient data
        next_agent_request = None
        next_agent_reason = None
        if gamma_avail == "unavailable":
            trace.append("GEX unavailable — positioning model unreliable")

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
            value=0.6 if gamma_avail != "unavailable" else 0.3,
            evidence_weight=0.7 if chain_data else 0.2,
            signal_alignment=0.8,
            data_quality=data_quality,
        )

        return MMPositioningReport(
            symbol=symbol,
            epistemic_layer=EpistemicLabel.INFERENCE,
            agent_name=self.agent_name,
            confidence=confidence,
            signal=positioning.dealer_spot_hedge_bias,
            positioning=positioning,
            plan=plan,
        )

    # ------------------------------------------------------------------

    def _build_positioning_model(
        self,
        gex_data: dict,
        walls_data: dict,
        iv_data: dict,
        spot: float,
        options_snap=None,
    ) -> PositioningModel:
        result = self._tool_data(
            "compute_positioning_metrics",
            gex_data=gex_data,
            walls_data=walls_data,
            iv_data=iv_data,
            spot=spot,
            max_pain=getattr(options_snap, "max_pain", None) if options_snap else None,
        ) or {}

        return PositioningModel(
            gamma_regime=gex_data.get("regime", "unavailable"),
            dealer_spot_hedge_bias=AgentSignal(result.get("dealer_bias", "inconclusive")),
            squeeze_risk=result.get("squeeze_risk", 0.0),
            pinning_probability=result.get("pinning_probability", 0.0),
            expected_move_amplification=result.get("amplification", 1.0),
            regime_transition_risk=result.get("transition_risk", 0.0),
            key_strikes=result.get("key_strikes", []),
            reasoning=result.get("reasoning", []),
        )
