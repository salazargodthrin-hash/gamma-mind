"""MarketDataReport — FACT layer output from MarketDataAgent."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from gamma_mind.multi_agent.schemas.base import (
    AgentSignal,
    BaseAgentOutput,
    EpistemicLabel,
)


class DataQualityReport(BaseModel):
    """Quantified assessment of raw data quality."""

    ohlcv_bars_count: int = 0
    ohlcv_quality: str = "poor"
    """'good' (≥60 bars) | 'partial' (≥30) | 'poor' (<30)."""

    options_expirations: int = 0
    options_contracts: int = 0
    options_quality: str = "poor"
    """'good' (≥20 contracts) | 'poor' otherwise."""

    risk_free_rate_available: bool = False

    @property
    def overall(self) -> float:
        """Composite data quality score [0, 1]."""
        ohlcv_score = {"good": 1.0, "partial": 0.6, "poor": 0.2}.get(self.ohlcv_quality, 0.2)
        options_score = {"good": 1.0, "poor": 0.3}.get(self.options_quality, 0.3)
        rate_score = 1.0 if self.risk_free_rate_available else 0.5
        return round((ohlcv_score * 0.5 + options_score * 0.3 + rate_score * 0.2), 3)


class MarketDataReport(BaseAgentOutput):
    """Complete FACT-layer market data package.

    Contains raw data only — no interpretation, no signals.
    `signal` is always INCONCLUSIVE (data agent doesn't take a view).
    """

    epistemic_layer: EpistemicLabel = EpistemicLabel.FACT
    signal: AgentSignal = AgentSignal.INCONCLUSIVE

    # Core data (serialised dicts for tool-runner compatibility)
    ohlcv_bars: list[dict[str, Any]] = Field(default_factory=list)
    options_chain: dict[str, Any] = Field(default_factory=dict)
    peer_context: dict[str, Any] = Field(default_factory=dict)

    spot_price: Optional[float] = None
    risk_free_rate: float = 0.05

    # Quality assessment
    data_quality: DataQualityReport = Field(default_factory=DataQualityReport)

    @property
    def has_options(self) -> bool:
        return bool(self.options_chain.get("contracts_by_expiration"))

    @property
    def bar_count(self) -> int:
        return len(self.ohlcv_bars)
