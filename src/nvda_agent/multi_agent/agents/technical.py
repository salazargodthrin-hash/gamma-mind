"""TechnicalAnalysisAgent — computes indicators and interprets price action."""

from __future__ import annotations

from typing import Optional

from nvda_agent.multi_agent.agents.base import BaseAgent
from nvda_agent.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel
from nvda_agent.multi_agent.schemas.market_data import MarketDataReport
from nvda_agent.multi_agent.schemas.plan import EvidenceItem
from nvda_agent.multi_agent.schemas.session import AnalysisSession
from nvda_agent.multi_agent.schemas.technical import (
    TechnicalInterpretation,
    TechnicalReport,
    TechnicalSignalSet,
)


class TechnicalAnalysisAgent(BaseAgent):
    """Phase 1 agent — technical indicator computation and interpretation.

    FACT layer: ``TechnicalSignalSet`` (raw indicator values).
    INFERENCE layer: ``TechnicalInterpretation`` (signal scoring, bias).

    Decision boundaries:
    - Only uses OHLCV price/volume data. Never touches options data.
    - Does NOT recommend trade structures.
    - Caps confidence at 0.55 when EMA trend and MACD disagree.
    """

    agent_name = "TechnicalAnalysisAgent"

    def run(
        self,
        symbol: str,
        session: AnalysisSession,
        market_data: Optional[MarketDataReport] = None,
        **kwargs,
    ) -> TechnicalReport:
        hypothesis = (
            "EMA trend, RSI, MACD, and Bollinger Bands align to indicate a clear directional bias"
        )
        required = [
            EvidenceItem(description="EMA alignment", source="compute_technical_indicators"),
            EvidenceItem(description="RSI14 reading", source="compute_technical_indicators"),
            EvidenceItem(description="MACD histogram", source="compute_technical_indicators"),
        ]
        obtained: list[EvidenceItem] = []
        trace: list[str] = []

        bars = (market_data.ohlcv_bars if market_data else None) or []
        if not bars:
            bars_data = self._tool_data("fetch_ohlcv", symbol=symbol, lookback_days=90)
            bars = bars_data if isinstance(bars_data, list) else []

        if len(bars) < 20:
            plan = self._make_plan(
                symbol=symbol,
                current_hypothesis=hypothesis,
                required_evidence=required,
                evidence_obtained=obtained,
                reasoning_trace=["Insufficient OHLCV bars (< 20); cannot compute indicators"],
            )
            report = self._insufficient_data(symbol)
            report.plan = plan
            return report

        trace.append(f"Using {len(bars)} OHLCV bars")

        # --- FACT: raw indicator values ---
        indicators = self._tool_data("compute_technical_indicators", bars=bars) or {}
        levels_data = self._tool_data("find_price_levels", bars=bars) or {}
        regime_data = self._tool_data("classify_market_regime", bars=bars) or {}

        # Mark evidence obtained
        ema21 = indicators.get("ema21")
        rsi14 = indicators.get("rsi14")
        macd_hist = indicators.get("macd_hist")
        regime = regime_data.get("regime")

        if ema21 is not None:
            required[0].obtained = True
            required[0].value_summary = f"EMA21={ema21:.2f}"
            obtained.append(required[0])
            trace.append(f"EMA alignment: EMA21={ema21:.2f}")
        if rsi14 is not None:
            required[1].obtained = True
            required[1].value_summary = f"RSI14={rsi14:.1f}"
            obtained.append(required[1])
            trace.append(f"RSI14={rsi14:.1f}")
        if macd_hist is not None:
            required[2].obtained = True
            required[2].value_summary = f"MACD_hist={macd_hist:.3f}"
            obtained.append(required[2])
            trace.append(f"MACD_hist={macd_hist:.3f}")
        if regime:
            required_regime = EvidenceItem(description="Market regime", source="classify_market_regime")
            required_regime.obtained = True
            required_regime.value_summary = regime
            obtained.append(required_regime)
            trace.append(f"Market regime: {regime}")
        else:
            trace.append("Market regime unavailable (requires macro context)")

        signals = TechnicalSignalSet(
            close=bars[-1].get("close", 0.0),
            ema9=indicators.get("ema9"),
            ema21=ema21,
            ema50=indicators.get("ema50"),
            ema200=indicators.get("ema200"),
            rsi14=rsi14,
            macd=indicators.get("macd"),
            macd_signal=indicators.get("macd_signal"),
            macd_hist=macd_hist,
            bb_upper=indicators.get("bb_upper"),
            bb_lower=indicators.get("bb_lower"),
            bb_mid=indicators.get("bb_mid"),
            atr14=indicators.get("atr14"),
            vwap=indicators.get("vwap"),
            stoch_k=indicators.get("stoch_k"),
            stoch_d=indicators.get("stoch_d"),
            support_levels=levels_data.get("support", []),
            resistance_levels=levels_data.get("resistance", []),
            pivot=levels_data.get("pivot"),
            market_regime=regime_data.get("regime", "unknown"),
        )

        # --- INFERENCE: interpret signals ---
        interpretation = self._interpret(signals)

        # Determine next step: if confidence is capped (EMA-MACD disagreement), request RiskAgent
        next_agent_request = None
        next_agent_reason = None
        if interpretation.confidence_capped:
            next_agent_request = "RiskAgent"
            next_agent_reason = (
                "EMA-MACD disagreement detected; independent risk validation recommended"
            )
            trace.append("Confidence capped due to EMA-MACD disagreement; requesting RiskAgent")

        plan = self._make_plan(
            symbol=symbol,
            current_hypothesis=hypothesis,
            required_evidence=required,
            evidence_obtained=obtained,
            reasoning_trace=trace,
            next_agent_request=next_agent_request,
            next_agent_reason=next_agent_reason,
        )

        dq = (market_data.data_quality.overall if market_data else 0.7)
        confidence = ConfidenceScore(
            value=interpretation.raw_score,
            evidence_weight=min(len(bars) / 60, 1.0),
            signal_alignment=interpretation.signal_agreement,
            data_quality=dq,
        )

        return TechnicalReport(
            symbol=symbol,
            epistemic_layer=EpistemicLabel.INFERENCE,
            agent_name=self.agent_name,
            confidence=confidence,
            signal=interpretation.bias,
            signals=signals,
            interpretation=interpretation,
            plan=plan,
        )

    # ------------------------------------------------------------------

    def _interpret(self, s: TechnicalSignalSet) -> TechnicalInterpretation:
        result = self._tool_data("score_technical_signals", signals={
            "close": s.close,
            "ema21": s.ema21,
            "ema50": s.ema50,
            "ema200": s.ema200,
            "rsi14": s.rsi14,
            "macd_hist": s.macd_hist,
            "bb_upper": s.bb_upper,
            "bb_lower": s.bb_lower,
            "stoch_k": s.stoch_k,
            "stoch_d": s.stoch_d,
            "vwap": s.vwap,
        }) or {}

        findings = result.get("key_findings", [])
        if s.market_regime:
            findings = list(findings) + [f"Market regime: {s.market_regime}"]

        return TechnicalInterpretation(
            bias=AgentSignal(result.get("bias", "inconclusive")),
            raw_score=abs(result.get("effective_score", 0.0)),
            signal_agreement=result.get("agreement", 0.5),
            score_components=result.get("score_components", {}),
            key_findings=findings,
            contradicting_signals=result.get("contradicting_signals", []),
            confidence_capped=result.get("capped", False),
            regime=s.market_regime or "unknown",
        )

    def _insufficient_data(self, symbol: str) -> TechnicalReport:
        confidence = ConfidenceScore.unavailable()
        signals = TechnicalSignalSet(close=0.0)
        interpretation = TechnicalInterpretation(
            bias=AgentSignal.INCONCLUSIVE,
            raw_score=0.0,
            signal_agreement=0.0,
            score_components={},
            key_findings=["Insufficient OHLCV data (< 20 bars)"],
            contradicting_signals=[],
            confidence_capped=False,
            regime="unknown",
        )
        return TechnicalReport(
            symbol=symbol,
            epistemic_layer=EpistemicLabel.INFERENCE,
            agent_name=self.agent_name,
            confidence=confidence,
            signal=AgentSignal.INCONCLUSIVE,
            signals=signals,
            interpretation=interpretation,
        )
