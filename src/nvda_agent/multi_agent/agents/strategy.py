"""StrategyAgent — proposes trade structures based on forecast and IV environment."""

from __future__ import annotations

from typing import Optional

from nvda_agent.multi_agent.agents.base import BaseAgent
from nvda_agent.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel
from nvda_agent.multi_agent.schemas.forecast import ForecastReport
from nvda_agent.multi_agent.schemas.options import OptionsFlowReport
from nvda_agent.multi_agent.schemas.plan import EvidenceItem
from nvda_agent.multi_agent.schemas.session import AnalysisSession
from nvda_agent.multi_agent.schemas.strategy import (
    StrategyCandidate,
    StrategyLegDetail,
    StrategyMetrics,
    StrategyReport,
)
from nvda_agent.schemas import OptionType, StrategyType


class StrategyAgent(BaseAgent):
    """Phase 3 agent — strategy proposals (RECOMMENDATION layer).

    Inputs: ``ForecastReport``, ``OptionsFlowReport``.
    Output: ``StrategyReport`` (RECOMMENDATION) with 2–4 concrete candidates.

    Decision boundaries:
    - All output is labeled NOT FINANCIAL ADVICE.
    - Never produces stock/option buy/sell orders — only illustrative structures.
    - IV environment drives which strategy types are appropriate.
    - High-risk strategies (naked options) are avoided by default.
    """

    agent_name = "StrategyAgent"

    def run(
        self,
        symbol: str,
        session: AnalysisSession,
        forecast: Optional[ForecastReport] = None,
        options_report: Optional[OptionsFlowReport] = None,
        **kwargs,
    ) -> StrategyReport:
        hypothesis = (
            "Directional bias and IV environment support well-defined risk-bounded trade structures"
        )
        required = [
            EvidenceItem(
                description="ForecastReport (bias + price targets)", source="ForecastAgent"
            ),
            EvidenceItem(description="IV environment label", source="OptionsFlowAgent"),
        ]
        obtained: list[EvidenceItem] = []
        trace: list[str] = []

        if forecast is None:
            plan = self._make_plan(
                symbol=symbol,
                current_hypothesis=hypothesis,
                required_evidence=required,
                evidence_obtained=obtained,
                reasoning_trace=["No forecast provided; cannot generate strategies"],
            )
            report = self._no_forecast(symbol)
            report.plan = plan
            return report

        required[0].obtained = True
        required[0].value_summary = (
            f"{forecast.bias_5d.value} @ {forecast.confidence_5d:.2f}"
        )
        obtained.append(required[0])
        trace.append(f"Forecast: {forecast.bias_5d.value}, conf={forecast.confidence_5d:.2f}")

        bias = forecast.bias_5d
        conf = forecast.confidence_5d
        pt = forecast.price_targets
        spot = pt.point_estimate if pt else 0.0
        iv_env = (options_report.snapshot.iv_environment if options_report and options_report.snapshot else "normal")
        atm_iv = (options_report.snapshot.atm_iv if options_report and options_report.snapshot else None)
        weekly_move = pt.range_1sigma_high - spot if pt else 0.0

        if options_report and options_report.snapshot:
            required[1].obtained = True
            required[1].value_summary = iv_env
            obtained.append(required[1])
            trace.append(f"IV environment: {iv_env}")
        else:
            trace.append("No options report; defaulting IV environment to 'normal'")

        candidates: list[StrategyCandidate] = []

        if bias in {AgentSignal.BULLISH, AgentSignal.STRONGLY_BULLISH}:
            candidates.extend(self._bullish_candidates(symbol, spot, weekly_move, iv_env, conf, atm_iv, pt))
        elif bias in {AgentSignal.BEARISH, AgentSignal.STRONGLY_BEARISH}:
            candidates.extend(self._bearish_candidates(symbol, spot, weekly_move, iv_env, conf, atm_iv, pt))
        else:
            candidates.extend(self._neutral_candidates(symbol, spot, weekly_move, iv_env, conf, atm_iv, pt))

        # Mark primary recommendation (highest conviction, not avoided)
        primary = next((c for c in candidates if not c.avoid), None)
        if primary:
            primary.is_primary_recommendation = True

        avoided = [f"{c.strategy_type.value}: {c.avoid_reason}" for c in candidates if c.avoid and c.avoid_reason]

        # Low confidence → request RiskAgent review
        next_agent_request = None
        next_agent_reason = None
        if conf < 0.35:
            next_agent_request = "RiskAgent"
            next_agent_reason = (
                f"Low-confidence forecast ({conf:.0%}); "
                "recommend risk review before strategy selection"
            )
            trace.append(f"Low forecast confidence ({conf:.0%}); requesting RiskAgent")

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
            value=conf,
            evidence_weight=0.9,
            signal_alignment=0.8 if primary else 0.4,
            data_quality=0.8,
        )

        return StrategyReport(
            symbol=symbol,
            epistemic_layer=EpistemicLabel.RECOMMENDATION,
            agent_name=self.agent_name,
            confidence=confidence,
            signal=bias,
            candidates=candidates,
            primary_recommendation=primary,
            iv_environment=iv_env,
            strategies_avoided=avoided,
            plan=plan,
        )

    # ------------------------------------------------------------------
    # Strategy builders
    # ------------------------------------------------------------------

    def _bullish_candidates(self, symbol, spot, weekly_move, iv_env, conf, atm_iv, pt) -> list[StrategyCandidate]:
        candidates = []
        target = pt.range_1sigma_high if pt else (spot + weekly_move)
        low_end = pt.range_1sigma_low if pt else (spot - weekly_move)

        if iv_env == "high":
            # Prefer spreads (defined risk, sell premium)
            candidates.append(StrategyCandidate(
                strategy_type=StrategyType.BULL_CALL_SPREAD,
                rationale=(
                    f"Bullish bias ({conf:.0%} confidence) with high IV. "
                    "Bull call spread captures upside while capping premium cost."
                ),
                legs=[
                    StrategyLegDetail(instrument=f"{symbol} ATM Call", action="buy",
                                      strike=round(spot, 0), option_type=OptionType.CALL),
                    StrategyLegDetail(instrument=f"{symbol} Call", action="sell",
                                      strike=round(target, 0), option_type=OptionType.CALL),
                ],
                metrics=StrategyMetrics(max_loss=0.0, max_profit=round(target - spot, 2)),
                conviction=conf,
                iv_environment_match="High IV — spread reduces premium outlay",
            ))
            candidates.append(StrategyCandidate(
                strategy_type=StrategyType.CASH_SECURED_PUT,
                rationale=(
                    f"Sell OTM put at support to collect premium in high-IV environment. "
                    f"Bullish bias with intent to acquire shares at lower price."
                ),
                legs=[
                    StrategyLegDetail(instrument=f"{symbol} OTM Put", action="sell",
                                      strike=round(low_end, 0), option_type=OptionType.PUT),
                ],
                metrics=StrategyMetrics(max_profit=None, max_loss=round(low_end, 2)),
                conviction=min(conf, 0.65),
                iv_environment_match="High IV — cash-secured put earns elevated premium",
            ))
        else:
            # Low/normal IV: buy outright or spread
            candidates.append(StrategyCandidate(
                strategy_type=StrategyType.LONG_CALL,
                rationale=(
                    f"Directional bullish trade ({conf:.0%} confidence). "
                    "Long call provides leveraged upside with defined risk."
                ),
                legs=[
                    StrategyLegDetail(instrument=f"{symbol} Slight OTM Call", action="buy",
                                      strike=round(spot * 1.01, 0), option_type=OptionType.CALL),
                ],
                metrics=StrategyMetrics(max_loss=None, max_profit=None),
                conviction=conf,
                iv_environment_match="Normal/low IV — outright call purchase is cost-effective",
            ))
            candidates.append(StrategyCandidate(
                strategy_type=StrategyType.BULL_CALL_SPREAD,
                rationale="Defined-risk bullish spread; lower premium than outright call.",
                legs=[
                    StrategyLegDetail(instrument=f"{symbol} ATM Call", action="buy",
                                      strike=round(spot, 0), option_type=OptionType.CALL),
                    StrategyLegDetail(instrument=f"{symbol} OTM Call", action="sell",
                                      strike=round(target, 0), option_type=OptionType.CALL),
                ],
                metrics=StrategyMetrics(max_loss=None, max_profit=round(target - spot, 2)),
                conviction=conf * 0.9,
                iv_environment_match="Normal IV — spread is efficient",
            ))

        return candidates

    def _bearish_candidates(self, symbol, spot, weekly_move, iv_env, conf, atm_iv, pt) -> list[StrategyCandidate]:
        candidates = []
        target = pt.range_1sigma_low if pt else (spot - weekly_move)

        if iv_env == "high":
            candidates.append(StrategyCandidate(
                strategy_type=StrategyType.BEAR_PUT_SPREAD,
                rationale=(
                    f"Bearish bias ({conf:.0%} confidence) with high IV. "
                    "Bear put spread reduces cost vs outright put."
                ),
                legs=[
                    StrategyLegDetail(instrument=f"{symbol} ATM Put", action="buy",
                                      strike=round(spot, 0), option_type=OptionType.PUT),
                    StrategyLegDetail(instrument=f"{symbol} OTM Put", action="sell",
                                      strike=round(target, 0), option_type=OptionType.PUT),
                ],
                metrics=StrategyMetrics(max_loss=None, max_profit=round(spot - target, 2)),
                conviction=conf,
                iv_environment_match="High IV — spread lowers cost of put purchase",
            ))
        else:
            candidates.append(StrategyCandidate(
                strategy_type=StrategyType.LONG_PUT,
                rationale=f"Directional bearish trade ({conf:.0%} confidence). Long put for downside exposure.",
                legs=[
                    StrategyLegDetail(instrument=f"{symbol} ATM Put", action="buy",
                                      strike=round(spot, 0), option_type=OptionType.PUT),
                ],
                metrics=StrategyMetrics(max_loss=None, max_profit=round(spot, 2)),
                conviction=conf,
                iv_environment_match="Normal/low IV — outright put is cost-effective",
            ))
            candidates.append(StrategyCandidate(
                strategy_type=StrategyType.BEAR_PUT_SPREAD,
                rationale="Defined-risk bearish spread.",
                legs=[
                    StrategyLegDetail(instrument=f"{symbol} ATM Put", action="buy",
                                      strike=round(spot, 0), option_type=OptionType.PUT),
                    StrategyLegDetail(instrument=f"{symbol} OTM Put", action="sell",
                                      strike=round(target, 0), option_type=OptionType.PUT),
                ],
                metrics=StrategyMetrics(max_loss=None, max_profit=round(spot - target, 2)),
                conviction=conf * 0.85,
                iv_environment_match="Normal IV — spread remains efficient",
            ))

        return candidates

    def _neutral_candidates(self, symbol, spot, weekly_move, iv_env, conf, atm_iv, pt) -> list[StrategyCandidate]:
        candidates = []
        low = pt.range_1sigma_low if pt else (spot - weekly_move)
        high = pt.range_1sigma_high if pt else (spot + weekly_move)

        if iv_env == "high":
            candidates.append(StrategyCandidate(
                strategy_type=StrategyType.IRON_CONDOR,
                rationale=(
                    "Neutral/inconclusive bias in high-IV environment. "
                    "Iron condor profits from time decay if price stays within range."
                ),
                legs=[
                    StrategyLegDetail(instrument=f"{symbol} OTM Call", action="sell",
                                      strike=round(high, 0), option_type=OptionType.CALL),
                    StrategyLegDetail(instrument=f"{symbol} Far OTM Call", action="buy",
                                      strike=round(high * 1.03, 0), option_type=OptionType.CALL),
                    StrategyLegDetail(instrument=f"{symbol} OTM Put", action="sell",
                                      strike=round(low, 0), option_type=OptionType.PUT),
                    StrategyLegDetail(instrument=f"{symbol} Far OTM Put", action="buy",
                                      strike=round(low * 0.97, 0), option_type=OptionType.PUT),
                ],
                metrics=StrategyMetrics(max_profit=None, max_loss=None),
                conviction=0.5,
                iv_environment_match="High IV — ideal for selling premium via iron condor",
            ))
        else:
            candidates.append(StrategyCandidate(
                strategy_type=StrategyType.LONG_STRADDLE,
                rationale="Neutral on direction but expecting a move. Long straddle profits from volatility expansion.",
                legs=[
                    StrategyLegDetail(instrument=f"{symbol} ATM Call", action="buy",
                                      strike=round(spot, 0), option_type=OptionType.CALL),
                    StrategyLegDetail(instrument=f"{symbol} ATM Put", action="buy",
                                      strike=round(spot, 0), option_type=OptionType.PUT),
                ],
                metrics=StrategyMetrics(max_loss=None, max_profit=None),
                conviction=0.4,
                iv_environment_match="Normal/low IV — straddle cost is manageable",
            ))

        return candidates

    def _no_forecast(self, symbol: str) -> StrategyReport:
        return StrategyReport(
            symbol=symbol,
            epistemic_layer=EpistemicLabel.RECOMMENDATION,
            agent_name=self.agent_name,
            confidence=ConfidenceScore.unavailable(),
            signal=AgentSignal.INCONCLUSIVE,
            candidates=[],
            iv_environment="unknown",
            strategies_avoided=["All strategies: forecast unavailable"],
        )
