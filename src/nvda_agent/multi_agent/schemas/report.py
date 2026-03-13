"""FinalReport — compiled output from ReportAgent (all epistemic layers)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field

from nvda_agent.multi_agent.schemas.base import (
    AgentSignal,
    BaseAgentOutput,
    EpistemicLabel,
)


class ReportSection(BaseModel):
    """A labeled section of the final report."""

    title: str
    content: str
    epistemic_label: EpistemicLabel
    confidence: Optional[float] = None
    """Highest confidence value among source agents for this section."""
    source_agents: list[str] = Field(default_factory=list)

    @property
    def header(self) -> str:
        label_str = f"[{self.epistemic_label.value}]"
        conf_str = f" ({self.confidence:.0%})" if self.confidence is not None else ""
        return f"## {label_str} {self.title}{conf_str}"

    def to_markdown(self) -> str:
        return f"{self.header}\n\n{self.content}\n"


class FinalReport(BaseAgentOutput):
    """Structured, labeled final research report.

    Each section is tagged with its epistemic layer. The report agent
    does not produce new analysis — it compiles, structures, and labels.

    Ten standard sections:
      1. [FACT]           Market Snapshot
      2. [FACT]           Technical Readings
      3. [FACT]           Options Structure
      4. [INFERENCE]      Technical Assessment
      5. [INFERENCE]      Options Flow Assessment
      6. [INFERENCE]      Market Maker Positioning
      7. [INFERENCE]      Forecast Synthesis
      8. [INFERENCE]      Risk Assessment
      9. [RECOMMENDATION] Strategy Proposals (NOT FINANCIAL ADVICE)
      10. [META]          Disagreements & Epistemic Caveats
    """

    epistemic_layer: EpistemicLabel = EpistemicLabel.FACT  # compilation — no new layer

    # Structured sections
    sections: list[ReportSection] = Field(default_factory=list)

    # Pre-compiled full markdown
    full_markdown: str = ""

    # Quick-access consensus
    consensus_signal: AgentSignal = AgentSignal.INCONCLUSIVE
    consensus_confidence: float = 0.0
    friday_close_target: Optional[float] = None
    friday_range_low: Optional[float] = None
    friday_range_high: Optional[float] = None

    # Metadata
    disclaimer: str = (
        "This report is for educational and research purposes only. "
        "It does not constitute financial advice. "
        "Trading involves substantial risk of loss."
    )

    def get_section(self, title: str) -> Optional[ReportSection]:
        for s in self.sections:
            if s.title.lower() == title.lower():
                return s
        return None

    def fact_sections(self) -> list[ReportSection]:
        return [s for s in self.sections if s.epistemic_label == EpistemicLabel.FACT]

    def inference_sections(self) -> list[ReportSection]:
        return [s for s in self.sections if s.epistemic_label == EpistemicLabel.INFERENCE]

    def recommendation_sections(self) -> list[ReportSection]:
        return [s for s in self.sections if s.epistemic_label == EpistemicLabel.RECOMMENDATION]
