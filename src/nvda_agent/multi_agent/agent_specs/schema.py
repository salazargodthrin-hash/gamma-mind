"""AgentInstructionSpec — structured prompt template for each reasoning agent.

Each spec captures the complete instruction surface for one agent:
  role, goals, allowed_tools, required_inputs, output_schema,
  constraints, failure_behavior, and execution metadata.

to_system_prompt() renders the spec as a structured text block ready for LLM
injection. The current pipeline is rule-based (no LLM calls in agents), so
the prompt is latent — available for future LLM-driven agent variants.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from nvda_agent.multi_agent.schemas.base import EpistemicLabel


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


class RequiredInput(BaseModel):
    """Declares one upstream input an agent depends on."""

    name: str
    """kwarg name matching the agent's run() signature (e.g. 'market_data')."""

    source: str
    """Agent class name that produces this input (e.g. 'MarketDataAgent')."""

    required: bool = False
    """True = hard dependency; False = optional (agent degrades without it)."""

    description: str = ""
    """What the input provides and why it is needed."""


class FailureBehavior(BaseModel):
    """How the agent behaves when inputs are missing or tools fail."""

    on_missing_inputs: str
    """What to do when required_inputs are absent."""

    on_tool_failure: str
    """What to do when a tool call returns an error."""

    fallback_output: str
    """Description of the minimal output the agent always produces."""

    min_data_required: str
    """Minimum data needed to produce a non-trivial (non-fallback) output."""


# ---------------------------------------------------------------------------
# Top-level spec
# ---------------------------------------------------------------------------


class AgentInstructionSpec(BaseModel):
    """Complete instruction spec for one agent in the multi-agent pipeline.

    Designed to be:
    - Machine-readable (Pydantic): used by tests, tooling, and the registry.
    - Human-readable (to_system_prompt): rendered as a structured text block
      that can be injected as an LLM system message in future variants.
    """

    agent_name: str
    """Must match BaseAgent.agent_name exactly."""

    phase: int
    """Execution phase: 0=data, 1=analysis, 2=synthesis, 3=recommendations, 4=report."""

    priority: int
    """Numeric priority within the orchestrator plan (lower = earlier)."""

    is_optional: bool = False
    """Whether the orchestrator may skip this agent without blocking the pipeline."""

    dependencies: list[str] = Field(default_factory=list)
    """Agent names that must complete before this agent can run."""

    # ---- Core instruction surface ----

    role: str
    """One-sentence description of the agent's purpose and epistemic position."""

    goals: list[str]
    """Ordered list of objectives the agent must fulfil on each run."""

    epistemic_layer: EpistemicLabel
    """Primary epistemic layer of the agent's output (FACT / INFERENCE / RECOMMENDATION / META)."""

    allowed_tools: list[str] = Field(default_factory=list)
    """Tool names from the ToolRegistry this agent is authorised to call."""

    required_inputs: list[RequiredInput] = Field(default_factory=list)
    """Upstream agent outputs this agent consumes."""

    output_schema: str
    """Class name of the Pydantic output model (e.g. 'TechnicalReport')."""

    constraints: list[str]
    """Hard rules the agent must always follow — violations are bugs."""

    failure_behavior: FailureBehavior
    """Declared behaviour for missing inputs and tool failures."""

    # ---- Optional narrative ----

    notes: Optional[str] = None
    """Free-form additional context or design rationale."""

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def to_system_prompt(self, symbol: Optional[str] = None) -> str:
        """Render spec as a structured system-prompt text block.

        The rendered prompt is suitable for injection as an LLM system message.
        It is NOT used by the current rule-based pipeline but is available for
        LLM-backed agent variants.

        Args:
            symbol: Optional ticker symbol to interpolate into the prompt
                    (e.g. 'NVDA'). Omit for a generic, symbol-agnostic prompt.
        """
        sym_line = f" for **{symbol}**" if symbol else ""
        lines: list[str] = []

        # Header
        lines += [
            f"## AGENT: {self.agent_name}",
            "",
            f"### ROLE",
            self.role,
            "",
        ]

        # Symbol context (optional)
        if symbol:
            lines += [
                f"### CURRENT SYMBOL",
                f"You are analysing **{symbol}**.{sym_line}",
                "",
            ]

        # Goals
        lines += ["### GOALS"]
        for i, goal in enumerate(self.goals, 1):
            lines.append(f"{i}. {goal}")
        lines.append("")

        # Epistemic layer
        lines += [
            "### EPISTEMIC LAYER",
            f"**{self.epistemic_layer.value.upper()}** — "
            + _EPISTEMIC_DESCRIPTIONS.get(self.epistemic_layer, self.epistemic_layer.value),
            "",
        ]

        # Allowed tools
        if self.allowed_tools:
            lines += ["### ALLOWED TOOLS"]
            for t in self.allowed_tools:
                lines.append(f"- `{t}`")
            lines.append("")
        else:
            lines += ["### ALLOWED TOOLS", "_No tool calls — operates on upstream inputs only._", ""]

        # Required inputs
        if self.required_inputs:
            lines += ["### REQUIRED INPUTS"]
            for inp in self.required_inputs:
                req_tag = "[REQUIRED]" if inp.required else "[optional]"
                desc = f" — {inp.description}" if inp.description else ""
                lines.append(f"- `{inp.name}` from **{inp.source}** {req_tag}{desc}")
            lines.append("")
        else:
            lines += ["### REQUIRED INPUTS", "_Phase 0 — no upstream agent inputs._", ""]

        # Output schema
        lines += [
            "### OUTPUT SCHEMA",
            f"`{self.output_schema}`",
            "",
        ]

        # Constraints
        lines += ["### CONSTRAINTS"]
        for c in self.constraints:
            lines.append(f"- {c}")
        lines.append("")

        # Failure behavior
        fb = self.failure_behavior
        lines += [
            "### FAILURE BEHAVIOR",
            f"- **If inputs are missing:** {fb.on_missing_inputs}",
            f"- **If a tool fails:** {fb.on_tool_failure}",
            f"- **Fallback output:** {fb.fallback_output}",
            f"- **Minimum data required:** {fb.min_data_required}",
            "",
        ]

        # Notes
        if self.notes:
            lines += ["### NOTES", self.notes, ""]

        # Footer
        lines += [
            "---",
            f"_Spec for {self.agent_name} | Phase {self.phase} | Priority {self.priority}"
            + (" | optional" if self.is_optional else "")
            + "_",
        ]

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_EPISTEMIC_DESCRIPTIONS: dict[EpistemicLabel, str] = {
    EpistemicLabel.FACT: (
        "your outputs are directly observed or computed from raw data — no interpretation."
    ),
    EpistemicLabel.INFERENCE: (
        "your outputs are conclusions derived from facts using a model or scoring function."
    ),
    EpistemicLabel.RECOMMENDATION: (
        "your outputs are actionable proposals (NOT FINANCIAL ADVICE)."
    ),
    EpistemicLabel.META: (
        "your outputs describe the analysis process itself (methodology, caveats, disagreements)."
    ),
}
