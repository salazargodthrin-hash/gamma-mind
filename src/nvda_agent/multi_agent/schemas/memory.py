"""AnalysisMemory — serialisable snapshot of a completed analysis session.

Persists price/options/technical context, agent hypotheses, unresolved questions,
and the synthesised directional view so future runs can restore state without
re-running every agent.

All models are Pydantic v2 with full JSON round-trip support.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field

from nvda_agent.multi_agent.schemas.base import AgentSignal, EpistemicLabel


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


class PriceContext(BaseModel):
    """Spot price and rate context at the time of analysis — FACT."""

    spot: float
    risk_free_rate: float = 0.05
    bar_count: int = 0
    data_as_of: Optional[datetime] = None
    weekly_expected_move: Optional[float] = None
    """Options-implied weekly expected move (dollar amount)."""
    vwap: Optional[float] = None


class TechnicalLevels(BaseModel):
    """Key price levels derived from technical analysis — FACT."""

    support_levels: list[float] = Field(default_factory=list)
    resistance_levels: list[float] = Field(default_factory=list)
    pivot: Optional[float] = None
    ema9: Optional[float] = None
    ema21: Optional[float] = None
    ema50: Optional[float] = None
    ema200: Optional[float] = None
    atr14: Optional[float] = None
    market_regime: Optional[str] = None


class OptionsContext(BaseModel):
    """Key options market structure metrics — FACT + light INFERENCE."""

    selected_expirations: list[str] = Field(default_factory=list)
    """ISO date strings from options chain contracts_by_expiration keys."""

    key_strikes: list[float] = Field(default_factory=list)
    """Deduped, sorted union of max_pain, call_wall, put_wall, gamma_flip, positioning.key_strikes."""

    max_pain: Optional[float] = None
    call_wall: Optional[float] = None
    put_wall: Optional[float] = None
    gamma_flip: Optional[float] = None
    atm_iv: Optional[float] = None
    iv_environment: str = "normal"
    """'low' | 'normal' | 'high'."""
    oi_skew: Optional[str] = None
    """'call_heavy' | 'put_heavy' | 'balanced'."""


class AgentHypothesis(BaseModel):
    """A single agent's working hypothesis at completion — INFERENCE."""

    agent_name: str
    hypothesis: str
    confidence: float
    epistemic_label: EpistemicLabel
    key_evidence: list[str] = Field(default_factory=list)
    """value_summary strings from plan.evidence_obtained (non-None only)."""


class AgentOutputSummary(BaseModel):
    """Compact summary of one completed agent's output."""

    agent_name: str
    signal: AgentSignal
    confidence: float
    key_findings: list[str] = Field(default_factory=list)
    generated_at: datetime


class UnresolvedQuestion(BaseModel):
    """An open question or unresolved disagreement from the session."""

    question: str
    raised_by: str
    priority: str = "medium"
    """'high' | 'medium' | 'low'."""
    blocking_agents: list[str] = Field(default_factory=list)


class SynthesizedView(BaseModel):
    """Final directional view synthesised from all agents — INFERENCE."""

    bias: AgentSignal
    confidence: float
    bull_case: str = ""
    bear_case: str = ""
    price_target: Optional[float] = None
    range_low: Optional[float] = None
    range_high: Optional[float] = None
    invalidation_triggers: list[str] = Field(default_factory=list)
    horizon_days: int = 5


# ---------------------------------------------------------------------------
# Top-level memory model
# ---------------------------------------------------------------------------


class AnalysisMemory(BaseModel):
    """Serialisable snapshot of a completed multi-agent analysis session.

    Designed for disk persistence via MemoryStore. Supports full JSON
    round-trip via to_json() / from_json().
    """

    ticker: str
    session_id: str
    horizon_days: int = 5
    created_at: datetime
    updated_at: datetime

    price_context: Optional[PriceContext] = None
    technical_levels: Optional[TechnicalLevels] = None
    options_context: Optional[OptionsContext] = None
    hypotheses: list[AgentHypothesis] = Field(default_factory=list)
    agent_summaries: list[AgentOutputSummary] = Field(default_factory=list)
    unresolved_questions: list[UnresolvedQuestion] = Field(default_factory=list)
    synthesized_view: Optional[SynthesizedView] = None

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_outputs(
        cls,
        ticker: str,
        session_id: str,
        horizon_days: int,
        outputs: dict,
        session: object,
        conclusions: object,
    ) -> "AnalysisMemory":
        """Build AnalysisMemory from orchestrator outputs.

        All extraction is guarded by isinstance / getattr — never raises on
        missing agents or unexpected output shapes.
        """
        now = datetime.now(tz=timezone.utc)

        # Resolve agent outputs by short key, falling back to long agent name.
        # The orchestrator inserts both keys pointing to the same object, so
        # prefer the short key to avoid duplicate processing.
        market_data = outputs.get("market_data") or outputs.get("MarketDataAgent")
        technical = outputs.get("technical") or outputs.get("TechnicalAnalysisAgent")
        options = outputs.get("options") or outputs.get("OptionsFlowAgent")
        positioning = outputs.get("positioning") or outputs.get("MarketMakerPositioningAgent")
        forecast = outputs.get("forecast") or outputs.get("ForecastAgent")
        risk = outputs.get("risk") or outputs.get("RiskAgent")

        # ---- PriceContext ------------------------------------------------
        price_context: Optional[PriceContext] = None
        if market_data is not None:
            spot = getattr(market_data, "spot_price", None)
            if spot is not None:
                rfr = getattr(market_data, "risk_free_rate", 0.05)
                dq = getattr(market_data, "data_quality", None)
                bar_count = int(getattr(dq, "ohlcv_bars_count", 0)) if dq is not None else 0
                vwap: Optional[float] = None
                if technical is not None:
                    sigs = getattr(technical, "signals", None)
                    if sigs is not None:
                        vwap = getattr(sigs, "vwap", None)
                weekly_em: Optional[float] = None
                if options is not None:
                    snap = getattr(options, "snapshot", None)
                    if snap is not None:
                        weekly_em = getattr(snap, "weekly_expected_move", None)
                price_context = PriceContext(
                    spot=float(spot),
                    risk_free_rate=float(rfr),
                    bar_count=bar_count,
                    weekly_expected_move=weekly_em,
                    vwap=vwap,
                )

        # ---- TechnicalLevels ---------------------------------------------
        technical_levels: Optional[TechnicalLevels] = None
        if technical is not None:
            sigs = getattr(technical, "signals", None)
            if sigs is not None:
                technical_levels = TechnicalLevels(
                    support_levels=list(getattr(sigs, "support_levels", [])),
                    resistance_levels=list(getattr(sigs, "resistance_levels", [])),
                    pivot=getattr(sigs, "pivot", None),
                    ema9=getattr(sigs, "ema9", None),
                    ema21=getattr(sigs, "ema21", None),
                    ema50=getattr(sigs, "ema50", None),
                    ema200=getattr(sigs, "ema200", None),
                    atr14=getattr(sigs, "atr14", None),
                    market_regime=getattr(sigs, "market_regime", None),
                )

        # ---- OptionsContext ----------------------------------------------
        options_context: Optional[OptionsContext] = None
        if options is not None:
            snap = getattr(options, "snapshot", None)
            interp = getattr(options, "interpretation", None)

            # selected_expirations from market_data.options_chain
            selected_expirations: list[str] = []
            if market_data is not None:
                chain = getattr(market_data, "options_chain", {})
                if isinstance(chain, dict):
                    cbe = chain.get("contracts_by_expiration", {})
                    if isinstance(cbe, dict):
                        selected_expirations = [str(k) for k in cbe.keys()]

            # key_strikes: union of wall/flip levels + positioning.key_strikes
            key_strikes_set: set[float] = set()
            if snap is not None:
                for attr in ("max_pain", "call_wall", "put_wall", "gamma_flip"):
                    val = getattr(snap, attr, None)
                    if val is not None:
                        key_strikes_set.add(float(val))
            if positioning is not None:
                pos_model = getattr(positioning, "positioning", None)
                if pos_model is not None:
                    for s in getattr(pos_model, "key_strikes", []):
                        if s is not None:
                            key_strikes_set.add(float(s))

            # iv_environment: snapshot first, interpretation fallback
            iv_env = "normal"
            if snap is not None:
                iv_env = getattr(snap, "iv_environment", None) or iv_env
            if iv_env == "normal" and interp is not None:
                iv_env = getattr(interp, "iv_environment", None) or iv_env

            options_context = OptionsContext(
                selected_expirations=selected_expirations,
                key_strikes=sorted(key_strikes_set),
                max_pain=getattr(snap, "max_pain", None) if snap is not None else None,
                call_wall=getattr(snap, "call_wall", None) if snap is not None else None,
                put_wall=getattr(snap, "put_wall", None) if snap is not None else None,
                gamma_flip=getattr(snap, "gamma_flip", None) if snap is not None else None,
                atm_iv=getattr(snap, "atm_iv", None) if snap is not None else None,
                iv_environment=iv_env,
                oi_skew=getattr(snap, "oi_skew_interpretation", None) if snap is not None else None,
            )

        # ---- AgentHypotheses ---------------------------------------------
        # De-duplicate by object identity so short/long key aliases don't double-count.
        hypotheses: list[AgentHypothesis] = []
        seen_ids: set[int] = set()
        for agent_output in outputs.values():
            if agent_output is None or id(agent_output) in seen_ids:
                continue
            seen_ids.add(id(agent_output))
            plan = getattr(agent_output, "plan", None)
            if plan is None:
                continue
            hyp = getattr(plan, "current_hypothesis", None)
            if not hyp:
                continue
            agent_name = (
                getattr(agent_output, "agent_name", None)
                or getattr(agent_output, "agent_type", None)
                or ""
            )
            confidence_obj = getattr(agent_output, "confidence", None)
            conf_val = _extract_confidence(confidence_obj)
            epi = getattr(agent_output, "epistemic_layer", EpistemicLabel.INFERENCE)
            evidence_items = getattr(plan, "evidence_obtained", [])
            key_evidence = [
                str(item.value_summary)
                for item in evidence_items
                if getattr(item, "value_summary", None) is not None
            ]
            hypotheses.append(
                AgentHypothesis(
                    agent_name=agent_name,
                    hypothesis=hyp,
                    confidence=conf_val,
                    epistemic_label=epi,
                    key_evidence=key_evidence,
                )
            )

        # ---- AgentOutputSummaries ----------------------------------------
        agent_summaries: list[AgentOutputSummary] = []

        if technical is not None:
            interp = getattr(technical, "interpretation", None)
            findings = list(getattr(interp, "key_findings", [])[:5]) if interp is not None else []
            agent_summaries.append(_make_summary(technical, findings, now))

        if options is not None:
            interp = getattr(options, "interpretation", None)
            findings = list(getattr(interp, "key_findings", [])[:5]) if interp is not None else []
            agent_summaries.append(_make_summary(options, findings, now))

        if positioning is not None:
            pos_model = getattr(positioning, "positioning", None)
            findings = (
                list(getattr(pos_model, "reasoning", [])[:3])
                if pos_model is not None
                else []
            )
            agent_summaries.append(_make_summary(positioning, findings, now))

        if risk is not None:
            flags = getattr(risk, "risk_flags", [])
            findings = [str(getattr(f, "description", "")) for f in flags[:3]]
            agent_summaries.append(_make_summary(risk, findings, now))

        if forecast is not None:
            bias_5d = getattr(forecast, "bias_5d", AgentSignal.INCONCLUSIVE)
            conf_5d = float(getattr(forecast, "confidence_5d", 0.0))
            bias_label = bias_5d.value if hasattr(bias_5d, "value") else str(bias_5d)
            bull = str(getattr(forecast, "bull_case", ""))[:80]
            findings = [f"5d {bias_label} @ {conf_5d:.0%}", bull]
            agent_summaries.append(_make_summary(forecast, findings, now))

        # ---- UnresolvedQuestions -----------------------------------------
        unresolved_questions: list[UnresolvedQuestion] = []

        if conclusions is not None:
            for q in getattr(conclusions, "open_questions", []):
                unresolved_questions.append(
                    UnresolvedQuestion(
                        question=str(q),
                        raised_by="orchestrator",
                        priority="medium",
                    )
                )

        if session is not None:
            for d in getattr(session, "disagreements", []):
                if not getattr(d, "resolved", True):
                    agent_a = getattr(d, "agent_a", "")
                    agent_b = getattr(d, "agent_b", "")
                    desc = getattr(d, "description", "")
                    unresolved_questions.append(
                        UnresolvedQuestion(
                            question=desc,
                            raised_by=f"{agent_a}/{agent_b}",
                            priority="high",
                        )
                    )

        # ---- SynthesizedView ---------------------------------------------
        synthesized_view: Optional[SynthesizedView] = None
        if forecast is not None:
            bias_5d = getattr(forecast, "bias_5d", AgentSignal.INCONCLUSIVE)
            conf_5d = float(getattr(forecast, "confidence_5d", 0.0))
            pt = getattr(forecast, "price_targets", None)
            synthesized_view = SynthesizedView(
                bias=bias_5d,
                confidence=conf_5d,
                bull_case=str(getattr(forecast, "bull_case", ""))[:500],
                bear_case=str(getattr(forecast, "bear_case", ""))[:500],
                price_target=getattr(pt, "point_estimate", None) if pt is not None else None,
                range_low=getattr(pt, "range_1sigma_low", None) if pt is not None else None,
                range_high=getattr(pt, "range_1sigma_high", None) if pt is not None else None,
                invalidation_triggers=list(getattr(forecast, "invalidation_triggers", [])),
                horizon_days=horizon_days,
            )

        return cls(
            ticker=ticker,
            session_id=session_id,
            horizon_days=horizon_days,
            created_at=now,
            updated_at=now,
            price_context=price_context,
            technical_levels=technical_levels,
            options_context=options_context,
            hypotheses=hypotheses,
            agent_summaries=agent_summaries,
            unresolved_questions=unresolved_questions,
            synthesized_view=synthesized_view,
        )

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def to_json(self) -> str:
        """Serialise to pretty-printed JSON string."""
        return self.model_dump_json(indent=2)

    @classmethod
    def from_json(cls, s: str) -> "AnalysisMemory":
        """Deserialise from JSON string."""
        return cls.model_validate_json(s)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _extract_confidence(confidence_obj: object) -> float:
    """Extract a float confidence value from a ConfidenceScore or plain float."""
    if confidence_obj is None:
        return 0.0
    if hasattr(confidence_obj, "adjusted"):
        return float(confidence_obj.adjusted)
    if isinstance(confidence_obj, (int, float)):
        return float(confidence_obj)
    return 0.0


def _make_summary(
    agent_output: object,
    findings: list[str],
    fallback_time: datetime,
) -> AgentOutputSummary:
    agent_name = (
        getattr(agent_output, "agent_name", None)
        or getattr(agent_output, "agent_type", None)
        or ""
    )
    signal = getattr(agent_output, "signal", AgentSignal.INCONCLUSIVE)
    if signal is None:
        signal = AgentSignal.INCONCLUSIVE
    conf_val = _extract_confidence(getattr(agent_output, "confidence", None))
    gen_at = getattr(agent_output, "generated_at", fallback_time) or fallback_time
    return AgentOutputSummary(
        agent_name=agent_name,
        signal=signal,
        confidence=conf_val,
        key_findings=findings,
        generated_at=gen_at,
    )
