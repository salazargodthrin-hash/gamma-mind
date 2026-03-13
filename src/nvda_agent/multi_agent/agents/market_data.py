"""MarketDataAgent — fetches and validates raw market data (FACT layer)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from nvda_agent.multi_agent.agents.base import BaseAgent
from nvda_agent.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel
from nvda_agent.multi_agent.schemas.market_data import DataQualityReport, MarketDataReport
from nvda_agent.multi_agent.schemas.plan import EvidenceItem
from nvda_agent.multi_agent.schemas.session import AnalysisSession

if TYPE_CHECKING:
    from nvda_agent.multi_agent.tools.base import ToolRegistry


class MarketDataAgent(BaseAgent):
    """Phase 0 agent — fetches all raw data and writes it to the session.

    Outputs:
    - ``MarketDataReport`` (FACT): raw OHLCV bars, full options chain, risk-free rate,
      peer context, and a data quality report.

    Decision boundaries:
    - Does NOT compute indicators or interpret data.
    - Marks data quality LOW if fewer than 30 OHLCV bars are returned.
    - Marks options data unavailable if the chain is empty.
    """

    agent_name = "MarketDataAgent"

    def __init__(
        self,
        registry: "ToolRegistry",
        lookback_days: int = 90,
        peer_symbols: Optional[list[str]] = None,
    ) -> None:
        super().__init__(registry)
        self._lookback_days = lookback_days
        self._peers = peer_symbols or ["SPY", "QQQ", "SMH"]

    def run(self, symbol: str, session: AnalysisSession, **kwargs) -> MarketDataReport:
        hypothesis = (
            f"Sufficient market data (OHLCV + options + rate) exists for {symbol} analysis"
        )
        required = [
            EvidenceItem(description="OHLCV bars", source="fetch_ohlcv"),
            EvidenceItem(description="Options chain", source="fetch_options_chain"),
            EvidenceItem(description="Risk-free rate", source="fetch_risk_free_rate"),
        ]
        obtained: list[EvidenceItem] = []
        trace: list[str] = []

        # 1. Fetch OHLCV
        bars_data = self._tool_data("fetch_ohlcv", symbol=symbol, lookback_days=self._lookback_days)
        bars: list[dict] = bars_data if isinstance(bars_data, list) else []
        if bars:
            required[0].obtained = True
            required[0].value_summary = f"{len(bars)} bars"
            obtained.append(required[0])
            trace.append(f"Fetched {len(bars)} OHLCV bars")
        else:
            trace.append("OHLCV fetch returned no bars")

        # 2. Fetch options chain
        chain_data = self._tool_data("fetch_options_chain", symbol=symbol)
        if chain_data and isinstance(chain_data, dict):
            required[1].obtained = True
            required[1].value_summary = f"{len(chain_data)} expirations"
            obtained.append(required[1])
            trace.append("Fetched options chain")
        else:
            trace.append("Options chain unavailable")

        # 3. Fetch risk-free rate
        rate_data = self._tool_data("fetch_risk_free_rate")
        risk_free_rate: float = (rate_data or {}).get("risk_free_rate", 0.05)
        required[2].obtained = True
        required[2].value_summary = f"{risk_free_rate:.3f}"
        obtained.append(required[2])
        trace.append(f"Risk-free rate: {risk_free_rate:.3f}")

        # 4. Fetch peer context
        context_data = self._tool_data("fetch_market_context", symbols=self._peers, lookback_days=20)
        peer_context: dict = context_data if isinstance(context_data, dict) else {}

        # 5. Assess data quality
        dq_data = self._tool_data(
            "assess_data_quality",
            bars=bars,
            chain_data=chain_data if isinstance(chain_data, dict) else {},
        ) or {}
        dq = DataQualityReport(
            ohlcv_bars_count=dq_data.get("ohlcv_bars_count", 0),
            ohlcv_quality=dq_data.get("ohlcv_quality", "poor"),
            options_expirations=dq_data.get("options_expirations", 0),
            options_contracts=dq_data.get("options_contracts", 0),
            options_quality=dq_data.get("options_quality", "poor"),
            risk_free_rate_available=dq_data.get("risk_free_rate_available", False),
        )

        # 6. Derive spot price
        spot_price: Optional[float] = None
        if bars:
            spot_price = bars[-1].get("close")
        if spot_price is None and chain_data and isinstance(chain_data, dict):
            spot_price = chain_data.get("spot_price")

        # 7. Build confidence (FACT — reflects data completeness, not interpretation)
        confidence = ConfidenceScore(
            value=dq.overall,
            evidence_weight=min(len(bars) / 60, 1.0),
            signal_alignment=1.0,  # no signals at this layer
            data_quality=dq.overall,
        )

        # 8. Build plan
        next_agent_request = None
        next_agent_reason = None
        if len(bars) < 20:
            trace.append("Insufficient bars for reliable analysis")
        plan = self._make_plan(
            symbol=symbol,
            current_hypothesis=hypothesis,
            required_evidence=required,
            evidence_obtained=obtained,
            reasoning_trace=trace,
            next_agent_request=next_agent_request,
            next_agent_reason=next_agent_reason,
        )

        return MarketDataReport(
            symbol=symbol,
            epistemic_layer=EpistemicLabel.FACT,
            agent_name=self.agent_name,
            confidence=confidence,
            signal=AgentSignal.INCONCLUSIVE,
            ohlcv_bars=bars,
            options_chain=chain_data if isinstance(chain_data, dict) else {},
            spot_price=spot_price,
            risk_free_rate=risk_free_rate,
            peer_context=peer_context,
            data_quality=dq,
            plan=plan,
        )

