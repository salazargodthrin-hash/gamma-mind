"""Cross-analyst debate module.

detect_contradictions() identifies when specialist views conflict.
run_debate()            uses Claude to resolve the contradiction and returns a DebateRecord.

Contradiction definition:
  Two views hold OPPOSITE biases AND both have confidence > 0.55.
  OR one view lists the other's key finding in its contradicting_evidence.
"""

from __future__ import annotations

import logging

from gamma_mind.agent.llm_provider import LLMProvider
from gamma_mind.agent.prompts import DEBATE_MODERATOR
from gamma_mind.agent.tools import DEBATE_TOOLS
from gamma_mind.agent.views import AnalystView, DebateRecord

logger = logging.getLogger(__name__)

# Confidence threshold: below this, a view is too weak to constitute a contradiction
_CONTRADICTION_CONFIDENCE_THRESHOLD = 0.55

_OPPOSITE_BIASES = {
    ("bullish", "bearish"),
    ("bearish", "bullish"),
}


def detect_contradictions(views: list[AnalystView]) -> list[str]:
    """Return a list of contradiction descriptions, or empty list if none.

    Scans every pair of views for:
      1. Opposite biases with both confidence > threshold
      2. One view's key_findings appearing in another's contradicting_evidence
    """
    contradictions: list[str] = []

    for i, view_a in enumerate(views):
        for view_b in views[i + 1 :]:
            # Check 1: opposite high-confidence biases
            if (
                (view_a.bias, view_b.bias) in _OPPOSITE_BIASES
                and view_a.confidence > _CONTRADICTION_CONFIDENCE_THRESHOLD
                and view_b.confidence > _CONTRADICTION_CONFIDENCE_THRESHOLD
            ):
                contradictions.append(
                    f"{view_a.analyst_type} is {view_a.bias} "
                    f"({view_a.confidence:.0%} confidence) vs "
                    f"{view_b.analyst_type} is {view_b.bias} "
                    f"({view_b.confidence:.0%} confidence)"
                )

            # Check 2: one view's findings in the other's contradicting_evidence
            for finding in view_a.key_findings:
                for contra in view_b.contradicting_evidence:
                    # Simple substring check — finding themes overlap
                    if _themes_overlap(finding, contra):
                        contradictions.append(
                            f"{view_a.analyst_type} key finding contradicted by "
                            f"{view_b.analyst_type}: '{_truncate(finding, 60)}'"
                        )
                        break

    # Deduplicate
    return list(dict.fromkeys(contradictions))


def run_debate(
    views: list[AnalystView],
    llm_provider: LLMProvider,
    model: str,
) -> DebateRecord:
    """Run a single Claude conversation to resolve contradictions between views.

    Args:
        views:        Analyst views with detected contradictions.
        llm_provider: LLM provider to use for the debate.
        model:        Model name for the debate instance.

    Returns:
        DebateRecord with the resolution and confidence adjustment.
    """
    views_text = _format_views(views)
    contradictions = detect_contradictions(views)
    contradiction_text = "\n".join(f"• {c}" for c in contradictions) if contradictions else "None"

    user_message = (
        f"## Analyst Views\n\n{views_text}\n\n"
        f"## Detected Contradictions\n\n{contradiction_text}\n\n"
        "Please identify the core tensions, evaluate the quality of each argument, "
        "and provide a resolution. Call submit_debate_resolution when done."
    )

    messages = [{"role": "user", "content": user_message}]

    try:
        response = llm_provider.create_message(
            model=model,
            system=DEBATE_MODERATOR,
            messages=messages,
            tools=DEBATE_TOOLS,
        )

        # Look for submit_debate_resolution in the response
        for block in response.content:
            if getattr(block, "type", None) == "tool_use" and block.name == "submit_debate_resolution":
                inp = block.input
                return DebateRecord(
                    views_presented=[
                        f"{v.analyst_type}: {v.bias} ({v.confidence:.0%})"
                        for v in views
                    ],
                    contradictions_identified=inp.get(
                        "contradictions_identified", contradictions
                    ),
                    resolution=inp.get("resolution", "No resolution provided"),
                    confidence_adjustment=float(inp.get("confidence_adjustment", -0.10)),
                    debate_rounds=1,
                )

        # If Claude didn't call the tool, extract text response as resolution
        text = " ".join(
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text"
        )
        logger.warning("Debate Claude did not call submit_debate_resolution — using text")
        return DebateRecord(
            views_presented=[
                f"{v.analyst_type}: {v.bias} ({v.confidence:.0%})" for v in views
            ],
            contradictions_identified=contradictions,
            resolution=text or "Debate inconclusive",
            confidence_adjustment=-0.10,
            debate_rounds=1,
        )

    except Exception as exc:  # noqa: BLE001
        logger.error("Debate failed: %s", exc, exc_info=True)
        return DebateRecord(
            views_presented=[
                f"{v.analyst_type}: {v.bias} ({v.confidence:.0%})" for v in views
            ],
            contradictions_identified=contradictions,
            resolution=f"Debate failed: {exc}",
            confidence_adjustment=-0.15,
            debate_rounds=0,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _format_views(views: list[AnalystView]) -> str:
    sections = []
    for v in views:
        findings = "\n".join(f"  • {f}" for f in v.key_findings) or "  (none)"
        contra = "\n".join(f"  • {c}" for c in v.contradicting_evidence) or "  (none)"
        sections.append(
            f"### {v.analyst_type.upper()} ANALYST\n"
            f"Bias: {v.bias}  |  Confidence: {v.confidence:.0%}\n"
            f"Headline: {v.headline}\n\n"
            f"Key Findings:\n{findings}\n\n"
            f"Contradicting Evidence:\n{contra}\n"
        )
    return "\n---\n".join(sections)


def _themes_overlap(text_a: str, text_b: str) -> bool:
    """Rough check if two strings share meaningful keyword overlap."""
    keywords_a = {w.lower() for w in text_a.split() if len(w) > 4}
    keywords_b = {w.lower() for w in text_b.split() if len(w) > 4}
    return len(keywords_a & keywords_b) >= 2


def _truncate(text: str, max_len: int) -> str:
    return text[:max_len] + "…" if len(text) > max_len else text
