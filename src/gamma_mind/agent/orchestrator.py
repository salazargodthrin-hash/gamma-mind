"""Agent-based research orchestrator.

ResearchOrchestrator coordinates the full multi-agent pipeline:

  Phase 1: Specialist agents run in parallel threads (TA + OA + MA)
  Phase 2: Contradiction detection; optional debate
  Phase 3: Synthesis by orchestrator Claude instance → ResearchNote
  Phase 4: Strategy proposals (existing engine reused)

Fallback (no LLM provider):
  Delegates to AnalysisOrchestrator (existing deterministic pipeline)
  and converts AgentReport → ResearchNote.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from app.providers.base import OHLCVProvider, OptionsProvider, RateProvider
    from gamma_mind.schemas import AgentReport, ForecastResult

from gamma_mind.agent.debate import detect_contradictions, run_debate
from gamma_mind.agent.llm_provider import LLMProvider
from gamma_mind.agent.prompts import ORCHESTRATOR
from gamma_mind.agent.specialist import SpecialistAgent
from gamma_mind.agent.tool_runner import ToolRunner
from gamma_mind.agent.tools import SYNTHESIS_TOOLS
from gamma_mind.agent.views import AnalystView, DebateRecord, ResearchNote, UncertaintyLevel

logger = logging.getLogger(__name__)
JsonDict = dict[str, Any]

# Specialist types to always run
_SPECIALIST_TYPES = ["technical", "options", "macro"]


class ResearchOrchestrator:
    """Multi-agent research orchestrator.

    Usage::

        # With LLM (agent mode)
        orch = ResearchOrchestrator.from_env()
        note = orch.research("NVDA", horizon_days=10)

        # Without LLM (fallback pipeline mode)
        orch = ResearchOrchestrator(llm_provider=None)
        note = orch.research("NVDA", horizon_days=10)

    Dependency injection::

        orch = ResearchOrchestrator(
            llm_provider=MyMockLLM(),
            ohlcv_provider=FakeOHLCVProvider(),
            options_provider=FakeOptionsProvider(),
        )
    """

    def __init__(
        self,
        llm_provider: Optional[LLMProvider] = None,
        ohlcv_provider: Optional[OHLCVProvider] = None,
        options_provider: Optional[OptionsProvider] = None,
        rate_provider: Optional[RateProvider] = None,
        orchestrator_model: str = "claude-opus-4-6",
        specialist_model: str = "claude-sonnet-4-6",
    ) -> None:
        self._llm = llm_provider
        self._orchestrator_model = orchestrator_model
        self._specialist_model = specialist_model

        # Only import the registry (which pulls in yfinance) when providers are not injected.
        if (
            ohlcv_provider is not None
            and options_provider is not None
            and rate_provider is not None
        ):
            self._ohlcv = ohlcv_provider
            self._options = options_provider
            self._rate = rate_provider
        else:
            from app.providers.registry import (
                build_ohlcv_provider,
                build_options_provider,
                build_rate_provider,
            )
            self._ohlcv = (
                ohlcv_provider if ohlcv_provider is not None else build_ohlcv_provider()
            )
            self._options = (
                options_provider
                if options_provider is not None
                else build_options_provider()
            )
            self._rate = rate_provider if rate_provider is not None else build_rate_provider()

    @classmethod
    def from_env(cls) -> ResearchOrchestrator:
        """Build from environment variables.

        Reads LLM_PROVIDER / LLM_BASE_URL / LLM_API_KEY (and the legacy
        ANTHROPIC_API_KEY) via the shared settings object.  All provider
        types (anthropic, openai, openai_compatible) are handled by the
        factory function in llm_provider.py.
        """
        from gamma_mind.config import settings
        from gamma_mind.agent.llm_provider import build_llm_provider_from_settings

        llm_provider: Optional[LLMProvider] = build_llm_provider_from_settings(settings)

        if llm_provider is not None:
            logger.info(
                "Agent mode: orchestrator=%s  specialist=%s",
                settings.agent_orchestrator_model,
                settings.agent_specialist_model,
            )
        else:
            logger.info("No LLM credentials found — falling back to deterministic pipeline")

        return cls(
            llm_provider=llm_provider,
            orchestrator_model=settings.agent_orchestrator_model,
            specialist_model=settings.agent_specialist_model,
        )

    # ------------------------------------------------------------------
    # Primary entry point
    # ------------------------------------------------------------------

    def research(
        self,
        symbol: str,
        horizon_days: int = 10,
        include_options: bool = True,
    ) -> ResearchNote:
        """Run the full research pipeline for *symbol*.

        Falls back to the deterministic AnalysisOrchestrator when no LLM
        provider is configured.

        Args:
            symbol:          Ticker to analyse (e.g. "NVDA").
            horizon_days:    Forecast horizon in calendar days.
            include_options: If False, skip options analysis (faster).

        Returns:
            ResearchNote with consensus bias, views, optional debate, and strategies.
        """
        if self._llm is None:
            logger.info("No LLM provider — running deterministic fallback pipeline")
            return self._fallback_pipeline(symbol, horizon_days, include_options)

        return self._agent_pipeline(symbol, horizon_days, include_options)

    # ------------------------------------------------------------------
    # Agent pipeline
    # ------------------------------------------------------------------

    def _agent_pipeline(
        self, symbol: str, horizon_days: int, include_options: bool
    ) -> ResearchNote:
        logger.info(
            "Agent pipeline: %s  horizon=%dd  options=%s", symbol, horizon_days, include_options
        )

        # Phase 1: Run specialists in parallel
        specialist_types = (
            _SPECIALIST_TYPES if include_options else ["technical", "macro"]
        )
        views = self._run_specialists_parallel(symbol, horizon_days, specialist_types)
        total_tool_calls = sum(len(v.tools_called) for v in views)

        # Phase 2: Conditional debate
        debate: Optional[DebateRecord] = None
        contradictions = detect_contradictions(views)
        if contradictions:
            logger.info("Contradictions detected (%d) — running debate", len(contradictions))
            debate = run_debate(views, self._llm, self._orchestrator_model)  # type: ignore[arg-type]

        # Phase 3: Synthesis
        note = self._synthesise(symbol, views, debate)
        note.total_tool_calls = total_tool_calls
        note.specialist_agents_used = [v.analyst_type for v in views]
        note.model_used = self._orchestrator_model

        # Phase 4: Strategies
        note.strategy_suggestions = self._build_strategies(symbol, note, include_options)

        return note

    def _run_specialists_parallel(
        self, symbol: str, horizon_days: int, specialist_types: list[str]
    ) -> list[AnalystView]:
        """Run specialist agents concurrently and collect views."""
        views: list[AnalystView] = []

        def _run_one(analyst_type: str) -> AnalystView:
            # Each specialist gets its own ToolRunner to avoid cross-thread cache collisions
            runner = ToolRunner(self._ohlcv, self._options, self._rate)
            agent = SpecialistAgent(
                analyst_type, self._llm, runner, self._specialist_model  # type: ignore[arg-type]
            )
            return agent.analyze(symbol, horizon_days)

        with ThreadPoolExecutor(max_workers=len(specialist_types)) as pool:
            future_to_type = {
                pool.submit(_run_one, t): t for t in specialist_types
            }
            for future in as_completed(future_to_type):
                analyst_type = future_to_type[future]
                try:
                    view = future.result()
                except Exception as exc:  # noqa: BLE001
                    logger.error("Specialist %s raised: %s", analyst_type, exc)
                    from gamma_mind.agent.specialist import _fallback_view
                    view = _fallback_view(analyst_type, [], reason=str(exc))
                views.append(view)
                logger.info(
                    "Specialist %s complete: bias=%s conf=%.2f",
                    view.analyst_type, view.bias, view.confidence,
                )

        return views

    def _synthesise(
        self,
        symbol: str,
        views: list[AnalystView],
        debate: Optional[DebateRecord],
    ) -> ResearchNote:
        """Ask orchestrator Claude to synthesise all views into a ResearchNote."""
        assert self._llm is not None  # only called from _agent_pipeline

        user_message = _build_synthesis_prompt(symbol, views, debate)
        messages = [{"role": "user", "content": user_message}]

        try:
            response = self._llm.create_message(
                model=self._orchestrator_model,
                system=ORCHESTRATOR,
                messages=messages,
                tools=SYNTHESIS_TOOLS,
            )

            for block in response.content:
                if (
                    getattr(block, "type", None) == "tool_use"
                    and block.name == "submit_research_note"
                ):
                    return _build_research_note(symbol, block.input, views, debate)

            # If no tool call, extract text and build minimal note
            text = " ".join(
                block.text
                for block in response.content
                if getattr(block, "type", None) == "text"
            )
            logger.warning("Orchestrator did not call submit_research_note — building fallback")
            return _note_from_views_heuristic(symbol, views, debate, synthesis_narrative=text)

        except Exception as exc:  # noqa: BLE001
            logger.error("Synthesis failed: %s", exc, exc_info=True)
            return _note_from_views_heuristic(
                symbol, views, debate, synthesis_narrative=f"Synthesis failed: {exc}"
            )

    def _build_strategies(
        self, symbol: str, note: ResearchNote, include_options: bool
    ) -> list[JsonDict]:
        """Run the existing strategy engine and return proposals as dicts."""
        try:
            from gamma_mind.strategy.engine import suggest_strategies

            forecast = _note_to_minimal_forecast(note, symbol)

            # Retrieve cached chain if options were run
            chain = None
            if include_options and self._options is not None:
                # We need to fetch the chain if not cached — wrap in try.
                try:
                    chain = self._options.fetch_chain(symbol)
                except Exception:  # noqa: BLE001
                    chain = None

            proposals = suggest_strategies(forecast, chain=chain)
            return [p.model_dump(mode="json") for p in proposals]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Strategy generation failed: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Fallback pipeline
    # ------------------------------------------------------------------

    def _fallback_pipeline(
        self, symbol: str, horizon_days: int, include_options: bool
    ) -> ResearchNote:
        """Run the deterministic AnalysisOrchestrator and convert to ResearchNote."""
        from app.orchestrator import AnalysisOrchestrator

        orch = AnalysisOrchestrator(
            ohlcv_provider=self._ohlcv,
            options_provider=self._options,
            rate_provider=self._rate,
        )
        report = orch.run_analysis(
            symbol=symbol,
            horizon_days=horizon_days,
            include_options=include_options,
        )
        return _agent_report_to_research_note(report)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_synthesis_prompt(
    symbol: str,
    views: list[AnalystView],
    debate: Optional[DebateRecord],
) -> str:
    sections = [f"# Research Synthesis Request: {symbol}\n"]

    for v in views:
        findings = "\n".join(f"  • {f}" for f in v.key_findings) or "  (none provided)"
        contra = "\n".join(f"  • {c}" for c in v.contradicting_evidence) or "  (none)"
        price_info = ""
        if v.price_target is not None:
            price_info = f"\n  Price target: ${v.price_target:.2f}"
        sections.append(
            f"## {v.analyst_type.upper()} ANALYST\n"
            f"Bias: **{v.bias}** | Confidence: {v.confidence:.0%}{price_info}\n"
            f"Headline: {v.headline}\n\n"
            f"Key Findings:\n{findings}\n\n"
            f"Contradicting Evidence:\n{contra}\n"
            f"Uncertainty Flags: {', '.join(v.uncertainty_flags) or 'none'}\n"
        )

    if debate is not None:
        sections.append(
            "## DEBATE RECORD\n"
            "Contradictions:\n"
            + "\n".join(f"  • {c}" for c in debate.contradictions_identified)
            + f"\n\nResolution: {debate.resolution}\n"
            f"Confidence adjustment: {debate.confidence_adjustment:+.2f}\n"
        )

    sections.append(
        "Please synthesise the above views into a comprehensive research note. "
        "Call submit_research_note with your synthesis."
    )

    return "\n---\n".join(sections)


def _build_research_note(
    symbol: str,
    inp: JsonDict,
    views: list[AnalystView],
    debate: Optional[DebateRecord],
) -> ResearchNote:
    ta_view = next((v for v in views if v.analyst_type == "technical"), None)
    oa_view = next((v for v in views if v.analyst_type == "options"), None)
    ma_view = next((v for v in views if v.analyst_type == "macro"), None)

    return ResearchNote(
        symbol=symbol,
        consensus_bias=inp.get("consensus_bias", "neutral"),
        confidence=float(inp.get("confidence", 0.5)),
        uncertainty_level=UncertaintyLevel(inp.get("uncertainty_level", "MODERATE")),
        technical_view=ta_view,
        options_view=oa_view,
        macro_view=ma_view,
        debate=debate,
        friday_close_target=inp.get("friday_close_target"),
        friday_close_range_low=inp.get("friday_close_range_low"),
        friday_close_range_high=inp.get("friday_close_range_high"),
        key_uncertainties=inp.get("key_uncertainties", []),
        invalidation_triggers=inp.get("invalidation_triggers", []),
        synthesis_narrative=inp.get("synthesis_narrative", ""),
        executive_summary=inp.get("executive_summary", []),
    )


def _note_from_views_heuristic(
    symbol: str,
    views: list[AnalystView],
    debate: Optional[DebateRecord],
    synthesis_narrative: str = "",
) -> ResearchNote:
    """Build a ResearchNote from views without LLM synthesis (heuristic fallback)."""
    ta_view = next((v for v in views if v.analyst_type == "technical"), None)
    oa_view = next((v for v in views if v.analyst_type == "options"), None)
    ma_view = next((v for v in views if v.analyst_type == "macro"), None)

    bias_votes: dict[str, float] = {}
    for v in views:
        bias_votes[v.bias] = bias_votes.get(v.bias, 0.0) + v.confidence
    consensus_bias = max(bias_votes, key=lambda b: bias_votes[b]) if bias_votes else "neutral"

    avg_conf = sum(v.confidence for v in views) / len(views) if views else 0.5
    if debate is not None:
        avg_conf = max(0.0, avg_conf + debate.confidence_adjustment)

    has_contradictions = debate is not None or len(detect_contradictions(views)) > 0
    uncertainty = UncertaintyLevel.HIGH if has_contradictions else UncertaintyLevel.MODERATE

    price_targets = [v.price_target for v in views if v.price_target is not None]
    target = sum(price_targets) / len(price_targets) if price_targets else None

    return ResearchNote(
        symbol=symbol,
        consensus_bias=consensus_bias,
        confidence=round(avg_conf, 3),
        uncertainty_level=uncertainty,
        technical_view=ta_view,
        options_view=oa_view,
        macro_view=ma_view,
        debate=debate,
        friday_close_target=target,
        synthesis_narrative=(
            synthesis_narrative
            or "Synthesis generated from heuristic aggregation of specialist views."
        ),
        executive_summary=[
            f"Consensus: {consensus_bias} with {avg_conf:.0%} confidence",
            *(
                [f"Debate: {debate.resolution[:120]}"]
                if debate else []
            ),
        ],
    )


def _note_to_minimal_forecast(
    note: ResearchNote,
    symbol: str,
) -> ForecastResult:
    """Build a minimal ForecastResult from a ResearchNote for strategy generation."""
    from gamma_mind.schemas import Bias, ForecastResult

    bias_map = {"bullish": Bias.BULLISH, "bearish": Bias.BEARISH, "neutral": Bias.NEUTRAL}
    bias = bias_map.get(note.consensus_bias, Bias.NEUTRAL)

    # Rough price estimate — strategies need some price context
    # Use technical view price target if available, else 0 (caller should pass current price)
    ta = note.technical_view
    oa = note.options_view
    pt = (
        note.friday_close_target
        or (ta.price_target if ta else None)
        or (oa.price_target if oa else None)
        or 100.0
    )

    atr_est = pt * 0.03
    lo = note.friday_close_range_low or (pt - atr_est)
    hi = note.friday_close_range_high or (pt + atr_est)

    score = 0.3 if bias == Bias.BULLISH else -0.3 if bias == Bias.BEARISH else 0.0

    return ForecastResult(
        as_of=datetime.now(tz=UTC),
        symbol=symbol,
        current_price=pt,
        bias_5d=bias,
        bias_10d=bias,
        confidence_5d=note.confidence,
        confidence_10d=note.confidence,
        target_friday_close=pt,
        friday_range_low=lo,
        friday_range_high=hi,
        friday_range_low_2s=lo - atr_est,
        friday_range_high_2s=hi + atr_est,
        bull_invalidation=pt * 0.95,
        bear_invalidation=pt * 1.05,
        composite_score=score,
        technical_score=score,
    )


def _agent_report_to_research_note(report: AgentReport) -> ResearchNote:
    """Convert a legacy AgentReport to a ResearchNote."""
    fc = report.forecast
    bias_str = fc.bias_5d.value

    strategies = [s.model_dump(mode="json") for s in report.strategies]

    return ResearchNote(
        symbol=report.symbol,
        consensus_bias=bias_str,
        confidence=fc.confidence_5d,
        uncertainty_level=UncertaintyLevel.MODERATE,
        friday_close_target=fc.target_friday_close,
        friday_close_range_low=fc.friday_range_low,
        friday_close_range_high=fc.friday_range_high,
        strategy_suggestions=strategies,
        invalidation_triggers=[
            f"Bull invalidation: ${fc.bull_invalidation:.2f}",
            f"Bear invalidation: ${fc.bear_invalidation:.2f}",
        ],
        key_uncertainties=fc.key_risks,
        synthesis_narrative=(
            f"{fc.bull_case}\n\nBear case: {fc.bear_case}"
        ),
        executive_summary=[
            f"Bias: {bias_str} ({fc.confidence_5d:.0%} confidence)",
            f"Target Friday close: ${fc.target_friday_close:.2f}",
            f"1σ range: ${fc.friday_range_low:.2f}–${fc.friday_range_high:.2f}",
        ],
        model_used="deterministic-pipeline",
    )
