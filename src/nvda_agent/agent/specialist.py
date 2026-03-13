"""Specialist analyst agent.

Each specialist runs a multi-turn Claude conversation with a specific set of
computation tools. Claude calls tools, receives results, continues reasoning,
and finally calls submit_*_analysis to return a typed AnalystView.

The tool-use loop exits when:
  1. The submit_*_analysis tool is called (success path)
  2. Max tool calls are reached (returns fallback AnalystView)
  3. LLM returns stop_reason="end_turn" without submitting (fallback)
  4. An exception occurs (returns VERY_HIGH uncertainty fallback)
"""

from __future__ import annotations

import json
import logging
from datetime import date

from nvda_agent.agent.llm_provider import LLMProvider
from nvda_agent.agent.prompts import MACRO_ANALYST, OPTIONS_ANALYST, TECHNICAL_ANALYST
from nvda_agent.agent.tools import ANALYST_TOOL_MAP
from nvda_agent.agent.views import AnalystView

# TYPE_CHECKING only — ToolRunner import kept lazy to avoid yfinance at import time
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from nvda_agent.agent.tool_runner import ToolRunner

logger = logging.getLogger(__name__)

# Maximum tool calls per specialist to bound API cost
_MAX_TOOL_CALLS = 10

_SYSTEM_PROMPTS = {
    "technical": TECHNICAL_ANALYST,
    "options": OPTIONS_ANALYST,
    "macro": MACRO_ANALYST,
}


def _blocks_to_dicts(content: list) -> list[dict]:
    """Convert response content blocks to plain dicts for message history.

    Works with both real anthropic content types and mock objects.
    """
    result = []
    for block in content:
        btype = getattr(block, "type", None)
        if btype == "text":
            result.append({"type": "text", "text": block.text})
        elif btype == "tool_use":
            result.append(
                {
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                }
            )
    return result


class SpecialistAgent:
    """Runs a specialist analyst conversation with tool use.

    Usage::

        runner = ToolRunner(ohlcv_provider, options_provider, rate_provider)
        agent = SpecialistAgent("technical", llm_provider, runner, "claude-sonnet-4-6")
        view = agent.analyze("NVDA", horizon_days=10)
    """

    def __init__(
        self,
        analyst_type: str,
        llm_provider: LLMProvider,
        tool_runner: ToolRunner,
        model: str = "claude-sonnet-4-6",
    ) -> None:
        if analyst_type not in ANALYST_TOOL_MAP:
            raise ValueError(
                f"Unknown analyst_type {analyst_type!r}. "
                f"Must be one of: {list(ANALYST_TOOL_MAP)}"
            )
        self._type = analyst_type
        self._llm = llm_provider
        self._runner = tool_runner
        self._model = model

    def analyze(
        self,
        symbol: str,
        horizon_days: int,
        peer_context: dict | None = None,
    ) -> AnalystView:
        """Run the specialist analysis and return a typed AnalystView.

        Args:
            symbol:        Ticker to analyse.
            horizon_days:  Forecast horizon in calendar days.
            peer_context:  Optional dict of partial results from other specialists
                           (used if the orchestrator wants to pass context).

        Returns:
            AnalystView – always returns a view, even if the LLM failed.
        """
        tools, submit_tool = ANALYST_TOOL_MAP[self._type]
        system = _SYSTEM_PROMPTS[self._type]

        initial_msg = (
            f"Analyse {symbol} with a {horizon_days}-day forecast horizon. "
            f"Today is {date.today()}. "
            f"Use your tools to gather data, then call {submit_tool} to submit your view."
        )
        if peer_context:
            initial_msg += (
                f"\n\nContext from other analysts:\n{json.dumps(peer_context, indent=2)}"
            )

        messages: list[dict] = [{"role": "user", "content": initial_msg}]
        tools_called: list[str] = []
        tool_call_count = 0

        try:
            while tool_call_count < _MAX_TOOL_CALLS:
                response = self._llm.create_message(
                    model=self._model,
                    system=system,
                    messages=messages,
                    tools=tools,
                )

                # Add the assistant turn to history
                messages.append(
                    {"role": "assistant", "content": _blocks_to_dicts(response.content)}
                )

                if response.stop_reason == "end_turn":
                    logger.warning(
                        "%s specialist ended without submitting a view", self._type
                    )
                    break

                if response.stop_reason == "tool_use":
                    tool_results: list[dict] = []
                    submit_input: dict | None = None

                    for block in response.content:
                        if getattr(block, "type", None) != "tool_use":
                            continue

                        if block.name == submit_tool:
                            # Collect submit input; send a dummy result so Claude sees acknowledgement
                            submit_input = block.input
                            tool_results.append(
                                {
                                    "type": "tool_result",
                                    "tool_use_id": block.id,
                                    "content": "Analysis submitted successfully.",
                                }
                            )
                        else:
                            # Run the tool and collect result
                            tool_result_json = self._runner.run(block.name, block.input)
                            tool_results.append(
                                {
                                    "type": "tool_result",
                                    "tool_use_id": block.id,
                                    "content": tool_result_json,
                                }
                            )
                            tools_called.append(block.name)
                            tool_call_count += 1
                            logger.debug(
                                "%s specialist called tool: %s", self._type, block.name
                            )

                    # Add tool results to history
                    if tool_results:
                        messages.append({"role": "user", "content": tool_results})

                    if submit_input is not None:
                        logger.info(
                            "%s specialist submitted view: bias=%s conf=%.2f",
                            self._type,
                            submit_input.get("bias", "?"),
                            submit_input.get("confidence", 0.0),
                        )
                        return AnalystView(
                            analyst_type=self._type,
                            bias=submit_input.get("bias", "neutral"),
                            confidence=float(submit_input.get("confidence", 0.5)),
                            headline=submit_input.get("headline", ""),
                            key_findings=submit_input.get("key_findings", []),
                            contradicting_evidence=submit_input.get(
                                "contradicting_evidence", []
                            ),
                            uncertainty_flags=submit_input.get("uncertainty_flags", []),
                            data_quality_notes=submit_input.get("data_quality_notes", []),
                            price_target=submit_input.get("price_target"),
                            support_level=submit_input.get("support_level"),
                            resistance_level=submit_input.get("resistance_level"),
                            tools_called=tools_called,
                            reasoning_steps=submit_input.get("reasoning_steps", []),
                        )

        except Exception as exc:  # noqa: BLE001
            logger.error("%s specialist raised exception: %s", self._type, exc, exc_info=True)
            return _fallback_view(self._type, tools_called, reason=str(exc))

        # Reached here: max calls exceeded or end_turn without submit
        return _fallback_view(
            self._type,
            tools_called,
            reason="max tool calls reached without submit" if tool_call_count >= _MAX_TOOL_CALLS
            else "LLM stopped without submitting",
        )


def _fallback_view(analyst_type: str, tools_called: list[str], reason: str) -> AnalystView:
    """Return a conservative fallback view indicating incomplete analysis."""
    return AnalystView(
        analyst_type=analyst_type,
        bias="neutral",
        confidence=0.30,
        headline=f"{analyst_type.capitalize()} analysis incomplete",
        uncertainty_flags=["analysis_incomplete", reason],
        tools_called=tools_called,
    )
