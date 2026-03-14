"""MultiAgentOrchestrator — objective-driven, gap-aware, iterative execution engine.

Responsibilities:
1. Parse a user request (str / dict / AnalysisRequest) → AnalysisRequest
2. Determine a structured AnalysisObjective from the request
3. Build an OrchestrationPlan (agent specs with priorities, deps, skip conditions)
4. Execute the plan in a dependency-respecting loop:
   run ready agents → extract conclusions → detect gaps → apply skips → schedule follow-ups
5. Synthesize a FinalReport from all accumulated outputs
6. Return the full OrchestrationResult
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from gamma_mind.multi_agent.agents.forecast import ForecastAgent
from gamma_mind.multi_agent.agents.market_data import MarketDataAgent
from gamma_mind.multi_agent.agents.options import OptionsFlowAgent
from gamma_mind.multi_agent.agents.positioning import MarketMakerPositioningAgent
from gamma_mind.multi_agent.agents.report import ReportAgent
from gamma_mind.multi_agent.agents.risk import RiskAgent
from gamma_mind.multi_agent.agents.strategy import StrategyAgent
from gamma_mind.multi_agent.agents.technical import TechnicalAnalysisAgent
from gamma_mind.multi_agent.disagreement.consensus import ConsensusEngine
from gamma_mind.multi_agent.disagreement.detector import DisagreementDetector
from gamma_mind.multi_agent.disagreement.resolver import DisagreementResolver
from gamma_mind.multi_agent.schemas.base import AgentSignal, ConfidenceScore, EpistemicLabel
from gamma_mind.multi_agent.schemas.forecast import ForecastReport
from gamma_mind.multi_agent.schemas.market_data import MarketDataReport
from gamma_mind.multi_agent.schemas.options import OptionsFlowReport
from gamma_mind.multi_agent.schemas.orchestration import (
    AgentSpec,
    AgentSpecStatus,
    AnalysisFocus,
    AnalysisObjective,
    AnalysisRequest,
    Conclusion,
    ConclusionSet,
    FollowUpRequest,
    GapSeverity,
    GapType,
    InformationGap,
    OrchestrationDecision,
    OrchestrationPlan,
    OrchestrationResult,
)
from gamma_mind.multi_agent.schemas.plan import NextStepType
from gamma_mind.multi_agent.schemas.positioning import MMPositioningReport
from gamma_mind.multi_agent.schemas.report import FinalReport
from gamma_mind.multi_agent.schemas.risk import RiskFlagType, RiskReport, RiskSeverity
from gamma_mind.multi_agent.schemas.session import AnalysisSession
from gamma_mind.multi_agent.schemas.strategy import StrategyReport
from gamma_mind.multi_agent.schemas.technical import TechnicalReport
from gamma_mind.multi_agent.tools.base import ToolRegistry

if TYPE_CHECKING:
    from app.providers.base import OHLCVProvider, OptionsProvider, RateProvider


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

# Maps canonical output key → default kwarg name for most agents.
# Agents that use a different name are handled in _AGENT_OPTIONS_KWARG.
KEY_TO_KWARG: dict[str, str] = {
    "market_data": "market_data",
    "technical": "technical",
    "options": "options",
    "positioning": "positioning",
    "forecast": "forecast",
    "strategy": "strategy",
    "risk": "risk",
}

# Agents that receive the options output under the kwarg "options_report"
# instead of the default "options"
_AGENT_OPTIONS_KWARG: dict[str, str] = {
    "MarketMakerPositioningAgent": "options_report",
    "StrategyAgent": "options_report",
}

# Maps agent_name → output key it produces
OUTPUT_KEY_BY_AGENT: dict[str, str] = {
    "MarketDataAgent": "market_data",
    "TechnicalAnalysisAgent": "technical",
    "OptionsFlowAgent": "options",
    "MarketMakerPositioningAgent": "positioning",
    "ForecastAgent": "forecast",
    "StrategyAgent": "strategy",
    "RiskAgent": "risk",
    "ReportAgent": "report",
}

# Focus → required + optional agent sets
FOCUS_AGENTS: dict[str, dict[str, list[str]]] = {
    AnalysisFocus.FULL_ANALYSIS: {
        "required": [
            "MarketDataAgent",
            "TechnicalAnalysisAgent",
            "OptionsFlowAgent",
            "MarketMakerPositioningAgent",
            "ForecastAgent",
            "StrategyAgent",
            "RiskAgent",
            "ReportAgent",
        ],
        "optional": [],
    },
    AnalysisFocus.TECHNICAL_ONLY: {
        "required": [
            "MarketDataAgent",
            "TechnicalAnalysisAgent",
            "ForecastAgent",
            "ReportAgent",
        ],
        "optional": [],
    },
    AnalysisFocus.OPTIONS_FLOW: {
        "required": [
            "MarketDataAgent",
            "OptionsFlowAgent",
            "MarketMakerPositioningAgent",
            "ForecastAgent",
            "ReportAgent",
        ],
        "optional": ["TechnicalAnalysisAgent"],
    },
    AnalysisFocus.WEEKLY_PRICE_TARGET: {
        "required": [
            "MarketDataAgent",
            "TechnicalAnalysisAgent",
            "OptionsFlowAgent",
            "MarketMakerPositioningAgent",
            "ForecastAgent",
            "ReportAgent",
        ],
        "optional": ["StrategyAgent", "RiskAgent"],
    },
    AnalysisFocus.RISK_ASSESSMENT: {
        "required": [
            "MarketDataAgent",
            "TechnicalAnalysisAgent",
            "OptionsFlowAgent",
            "MarketMakerPositioningAgent",
            "ForecastAgent",
            "RiskAgent",
            "ReportAgent",
        ],
        "optional": ["StrategyAgent"],
    },
    AnalysisFocus.EARNINGS_SETUP: {
        "required": [
            "MarketDataAgent",
            "TechnicalAnalysisAgent",
            "OptionsFlowAgent",
            "MarketMakerPositioningAgent",
            "ForecastAgent",
            "StrategyAgent",
            "RiskAgent",
            "ReportAgent",
        ],
        "optional": [],
    },
}

FOCUS_QUESTIONS: dict[str, list[str]] = {
    AnalysisFocus.FULL_ANALYSIS: [
        "5-day price target?",
        "Optimal options strategy?",
        "Key risks?",
    ],
    AnalysisFocus.TECHNICAL_ONLY: [
        "Trend direction?",
        "Key support/resistance levels?",
        "Market regime?",
    ],
    AnalysisFocus.OPTIONS_FLOW: [
        "Options positioning bias?",
        "IV environment?",
        "Expected weekly move?",
    ],
    AnalysisFocus.WEEKLY_PRICE_TARGET: [
        "Friday close target?",
        "1σ expected range?",
        "Directional bias?",
    ],
    AnalysisFocus.RISK_ASSESSMENT: [
        "Overall risk level?",
        "Strategies to avoid?",
        "Position sizing?",
    ],
    AnalysisFocus.EARNINGS_SETUP: [
        "5-day bias?",
        "Earnings IV setup?",
        "Optimal structure for earnings?",
    ],
}

# Query keywords → inferred focus (evaluated in order; first match wins)
_FOCUS_KEYWORDS: list[tuple[AnalysisFocus, list[str]]] = [
    (AnalysisFocus.OPTIONS_FLOW, ["option", "flow", "iv", "volatility", "gex", "gamma"]),
    (AnalysisFocus.RISK_ASSESSMENT, ["risk", "hedge", "protect", "downside"]),
    (AnalysisFocus.TECHNICAL_ONLY, ["technical", "chart", "ema", "rsi", "macd", "trend"]),
    (AnalysisFocus.EARNINGS_SETUP, ["earn", "earnings", "report"]),
    (AnalysisFocus.WEEKLY_PRICE_TARGET, ["target", "price", "friday", "weekly", "close"]),
]

# Canonical spec definitions — filtered by objective to build the plan
_AGENT_SPEC_TEMPLATES: dict[str, AgentSpec] = {
    "MarketDataAgent": AgentSpec(
        agent_name="MarketDataAgent",
        priority=0,
        dependencies=[],
        is_optional=False,
        context_keys=[],
    ),
    "TechnicalAnalysisAgent": AgentSpec(
        agent_name="TechnicalAnalysisAgent",
        priority=1,
        dependencies=["MarketDataAgent"],
        is_optional=False,
        context_keys=["market_data"],
    ),
    "OptionsFlowAgent": AgentSpec(
        agent_name="OptionsFlowAgent",
        priority=1,
        dependencies=["MarketDataAgent"],
        is_optional=False,
        skip_condition=GapType.NO_OPTIONS_DATA,
        context_keys=["market_data"],
    ),
    "MarketMakerPositioningAgent": AgentSpec(
        agent_name="MarketMakerPositioningAgent",
        priority=2,
        dependencies=["MarketDataAgent", "OptionsFlowAgent"],
        is_optional=True,
        skip_condition=GapType.NO_OPTIONS_DATA,
        context_keys=["market_data", "options"],
    ),
    "ForecastAgent": AgentSpec(
        agent_name="ForecastAgent",
        priority=3,
        dependencies=["MarketDataAgent"],
        is_optional=False,
        context_keys=["market_data", "technical", "options", "positioning"],
    ),
    "StrategyAgent": AgentSpec(
        agent_name="StrategyAgent",
        priority=4,
        dependencies=["ForecastAgent"],
        is_optional=True,
        context_keys=["forecast", "options"],
    ),
    "RiskAgent": AgentSpec(
        agent_name="RiskAgent",
        priority=4,
        dependencies=["ForecastAgent"],
        is_optional=True,
        context_keys=["market_data", "technical", "options", "positioning", "forecast", "strategy"],
    ),
    "ReportAgent": AgentSpec(
        agent_name="ReportAgent",
        priority=5,
        dependencies=["ForecastAgent"],
        is_optional=False,
        context_keys=[
            "market_data", "technical", "options", "positioning",
            "forecast", "strategy", "risk",
        ],
    ),
}

# Agents whose specs require all in-plan deps to be resolved (not skipped)
# before they can run.  Others can proceed if deps are done OR skipped.
_HARD_DEP_AGENTS: set[str] = {"ForecastAgent", "ReportAgent"}


# ---------------------------------------------------------------------------
# Tool registry factory (module-level, preserved for backward compat)
# ---------------------------------------------------------------------------


def build_tool_registry(
    ohlcv_provider: "OHLCVProvider",
    options_provider: "OptionsProvider",
    rate_provider: "RateProvider",
) -> ToolRegistry:
    """Construct a ToolRegistry wired to the given data providers."""
    from gamma_mind.multi_agent.tools.analytics import (
        AggregateForecastSignalsTool,
        AssessDataQualityTool,
        ClassifyMarketRegimeTool,
        ComputeGEXTool,
        ComputeMaxPainTool,
        ComputeOISkewTool,
        ComputePositioningMetricsTool,
        ComputeTechnicalIndicatorsTool,
        ComputeWallsTool,
        EstimateWeeklyMoveTool,
        FindPriceLevelsTool,
        GetATMIVTool,
        ScoreOptionsSignalsTool,
        ScoreTechnicalSignalsTool,
    )
    from gamma_mind.multi_agent.tools.market import (
        FetchChainTool,
        FetchContextTool,
        FetchOHLCVTool,
        FetchRiskFreeRateTool,
    )

    registry = ToolRegistry()

    registry.register(FetchOHLCVTool(ohlcv_provider))
    registry.register(FetchContextTool(ohlcv_provider))
    registry.register(FetchChainTool(options_provider))
    registry.register(FetchRiskFreeRateTool(rate_provider))

    registry.register(ComputeTechnicalIndicatorsTool())
    registry.register(FindPriceLevelsTool())
    registry.register(ClassifyMarketRegimeTool())
    registry.register(ComputeMaxPainTool())
    registry.register(ComputeGEXTool())
    registry.register(ComputeWallsTool())
    registry.register(ComputeOISkewTool())
    registry.register(GetATMIVTool())
    registry.register(ScoreTechnicalSignalsTool())
    registry.register(ScoreOptionsSignalsTool())
    registry.register(ComputePositioningMetricsTool())
    registry.register(AggregateForecastSignalsTool())
    registry.register(EstimateWeeklyMoveTool())
    registry.register(AssessDataQualityTool())

    return registry


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class MultiAgentOrchestrator:
    """Objective-driven, gap-aware, iterative multi-agent execution engine.

    Public API:
        result = orchestrator.analyze("NVDA")
        result = orchestrator.analyze({"symbol": "NVDA", "horizon_days": 10})
        result = orchestrator.analyze(AnalysisRequest(symbol="NVDA", focus=AnalysisFocus.TECHNICAL_ONLY))

    Returns OrchestrationResult (contains FinalReport + full audit trail).
    """

    def __init__(
        self,
        registry: Optional[ToolRegistry] = None,
        ohlcv_provider: Optional["OHLCVProvider"] = None,
        options_provider: Optional["OptionsProvider"] = None,
        rate_provider: Optional["RateProvider"] = None,
        max_phase_workers: int = 3,
    ) -> None:
        if registry is not None:
            self._registry = registry
        else:
            if ohlcv_provider is None or options_provider is None or rate_provider is None:
                from app.providers.registry import (
                    build_ohlcv_provider,
                    build_options_provider,
                    build_rate_provider,
                )

                ohlcv_provider = ohlcv_provider or build_ohlcv_provider()
                options_provider = options_provider or build_options_provider()
                rate_provider = rate_provider or build_rate_provider()

            self._registry = build_tool_registry(ohlcv_provider, options_provider, rate_provider)

        self._max_phase_workers = max_phase_workers
        self._detector = DisagreementDetector()
        self._resolver = DisagreementResolver()
        self._consensus = ConsensusEngine()
        self._decision_log: list[OrchestrationDecision] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, request: Any, **kwargs: Any) -> OrchestrationResult:
        """Run the full objective-driven multi-agent analysis.

        Args:
            request: str (symbol), dict, or AnalysisRequest.
            **kwargs: Override fields in the parsed request
                      (e.g. horizon_days=10, focus=AnalysisFocus.TECHNICAL_ONLY).

        Returns:
            OrchestrationResult with final_report + full audit trail.
        """
        self._decision_log = []

        # 1. Parse
        parsed = self._parse_request(request, **kwargs)
        self._log("parse_request", f"Parsed request for {parsed.symbol}", data={"symbol": parsed.symbol})

        # 2. Determine objective
        objective = self._determine_objective(parsed)
        self._log(
            "determine_objective",
            f"Objective: {objective.focus.value} for {objective.symbol}",
            data={"focus": objective.focus.value, "required": objective.required_agents},
        )

        # 3. Build plan
        plan = self._build_plan(objective)
        self._log(
            "build_plan",
            f"Plan: {len(plan.specs)} agent specs",
            data={"specs": [s.agent_name for s in plan.specs]},
        )

        # 4. Create session
        session = AnalysisSession(
            symbol=parsed.symbol,
            horizon_days=parsed.horizon_days,
            created_at=datetime.now(timezone.utc),
        )

        # 5. Execute plan
        outputs, conclusions = self._execute_plan(plan, session, objective)

        # 6. Synthesize
        final_report = self._synthesize(objective, outputs, conclusions, session)
        self._log("synthesize", "Final report synthesized", data={"has_report": final_report is not None})

        # 6b. Build session memory (local import avoids circular-import risk)
        from gamma_mind.multi_agent.schemas.memory import AnalysisMemory  # noqa: PLC0415
        session.memory = AnalysisMemory.from_outputs(
            ticker=parsed.symbol,
            session_id=session.session_id,
            horizon_days=parsed.horizon_days,
            outputs=outputs,
            session=session,
            conclusions=conclusions,
        )
        self._log("build_memory", f"Session memory built for {parsed.symbol}")

        return OrchestrationResult(
            request=parsed,
            objective=objective,
            plan=plan,
            session=session,
            conclusions=conclusions,
            decision_log=list(self._decision_log),
            final_report=final_report,
            followup_iterations=plan.current_iteration,
            agent_outputs=outputs,
        )

    @classmethod
    def from_env(cls) -> "MultiAgentOrchestrator":
        """Build from environment/settings."""
        return cls()

    # ------------------------------------------------------------------
    # Parsing and planning
    # ------------------------------------------------------------------

    def _parse_request(self, raw: Any, **kwargs: Any) -> AnalysisRequest:
        """Normalise raw input (str / dict / AnalysisRequest) into AnalysisRequest."""
        if isinstance(raw, AnalysisRequest):
            req = raw
        elif isinstance(raw, str):
            req = AnalysisRequest(symbol=raw)
        elif isinstance(raw, dict):
            req = AnalysisRequest(**raw)
        else:
            req = AnalysisRequest(symbol=str(raw))

        # Apply kwargs overrides
        if kwargs:
            req = req.model_copy(update={k: v for k, v in kwargs.items() if hasattr(req, k)})
        return req

    def _determine_objective(self, request: AnalysisRequest) -> AnalysisObjective:
        """Derive a structured AnalysisObjective from the request."""
        focus = request.focus or self._infer_focus(request.query)

        agents_cfg = FOCUS_AGENTS[focus]
        required = list(agents_cfg["required"])
        optional = list(agents_cfg["optional"])

        # Respect fast_mode: drop positioning + strategy
        if request.fast_mode:
            required = [a for a in required if a not in ("MarketMakerPositioningAgent", "StrategyAgent")]
            optional = [a for a in optional if a not in ("MarketMakerPositioningAgent", "StrategyAgent")]

        # Respect include_options=False
        if not request.include_options:
            required = [a for a in required if a not in ("OptionsFlowAgent", "MarketMakerPositioningAgent")]
            optional = [a for a in optional if a not in ("OptionsFlowAgent", "MarketMakerPositioningAgent")]

        # Respect include_strategy=False
        if not request.include_strategy:
            required = [a for a in required if a != "StrategyAgent"]
            optional = [a for a in optional if a != "StrategyAgent"]

        return AnalysisObjective(
            symbol=request.symbol,
            horizon_days=request.horizon_days,
            focus=focus,
            required_agents=required,
            optional_agents=optional,
            key_questions=list(FOCUS_QUESTIONS.get(focus, [])),
            constraints={
                "include_options": request.include_options,
                "include_strategy": request.include_strategy,
                "fast_mode": request.fast_mode,
            },
        )

    def _infer_focus(self, query: str) -> AnalysisFocus:
        """Scan query keywords to infer analysis focus; defaults to FULL_ANALYSIS."""
        q = query.lower()
        for focus, keywords in _FOCUS_KEYWORDS:
            if any(kw in q for kw in keywords):
                return focus
        return AnalysisFocus.FULL_ANALYSIS

    def _build_plan(self, objective: AnalysisObjective) -> OrchestrationPlan:
        """Filter AGENT_SPEC_TEMPLATES to agents in the objective and build a plan."""
        all_agents = set(objective.required_agents) | set(objective.optional_agents)
        specs: list[AgentSpec] = []

        for name in _AGENT_SPEC_TEMPLATES:
            if name not in all_agents:
                continue
            spec = self._spec_for_agent(name, objective)
            specs.append(spec)

        return OrchestrationPlan(objective=objective, specs=specs)

    def _spec_for_agent(self, name: str, objective: AnalysisObjective) -> AgentSpec:
        """Build an AgentSpec for the given agent, filtered to in-plan dependencies."""
        template = _AGENT_SPEC_TEMPLATES[name]
        all_agents = set(objective.required_agents) | set(objective.optional_agents)

        # Only include dependencies that are in the plan
        filtered_deps = [d for d in template.dependencies if d in all_agents]
        is_optional = name in objective.optional_agents

        return AgentSpec(
            agent_name=name,
            priority=template.priority,
            dependencies=filtered_deps,
            is_optional=is_optional,
            skip_condition=template.skip_condition,
            context_keys=template.context_keys,
            rationale="",
        )

    # ------------------------------------------------------------------
    # Execution loop
    # ------------------------------------------------------------------

    def _execute_plan(
        self,
        plan: OrchestrationPlan,
        session: AnalysisSession,
        objective: AnalysisObjective,
    ) -> tuple[dict[str, Any], ConclusionSet]:
        """Execute the plan iteratively, extracting conclusions and detecting gaps."""
        outputs: dict[str, Any] = {}
        conclusions = ConclusionSet(open_questions=list(objective.key_questions))
        known_gap_ids: set[str] = set()
        completed: set[str] = set()
        skipped: set[str] = set()

        while not plan.is_complete():
            batch = plan.ready_specs(completed, skipped)
            if not batch:
                break  # deadlock or no remaining work

            # Apply skip conditions based on currently detected gaps
            current_gap_types = {g.gap_type for g in conclusions.gaps}
            for spec in batch:
                if spec.skip_condition and spec.skip_condition in current_gap_types:
                    plan.mark_skipped(spec.agent_name, f"gap: {spec.skip_condition.value}")
                    skipped.add(spec.agent_name)
                    session.record_agent_skipped(spec.agent_name, f"gap: {spec.skip_condition.value}")
                    self._log(
                        "skip_agent",
                        f"Skipping {spec.agent_name} due to gap {spec.skip_condition.value}",
                        affected_agents=[spec.agent_name],
                    )
            batch = [s for s in batch if s.status == AgentSpecStatus.PENDING]

            if not batch:
                # All ready specs were skipped; loop to find next ready specs
                plan.current_iteration += 1
                continue

            # Group by priority and execute each priority group
            for priority_group in _group_by_priority(batch):
                new_outputs = self._execute_batch(priority_group, outputs, session)
                # Also store outputs under their short keys for context_keys lookups
                short_key_outputs = {
                    OUTPUT_KEY_BY_AGENT[name]: out
                    for name, out in new_outputs.items()
                    if name in OUTPUT_KEY_BY_AGENT
                }
                new_outputs.update(short_key_outputs)
                outputs.update(new_outputs)

                for spec in priority_group:
                    name = spec.agent_name
                    if new_outputs.get(name) is not None:
                        plan.mark_done(name)
                        completed.add(name)
                        self._log("invoke_agent", f"Completed {name}", affected_agents=[name])
                    else:
                        plan.mark_failed(name, "returned None")
                        self._log(
                            "invoke_agent",
                            f"Agent {name} returned None",
                            affected_agents=[name],
                            data={"failed": True},
                        )

                # Extract conclusions from new outputs
                for name, out in new_outputs.items():
                    if out is not None:
                        for c in self._extract_conclusions(name, out):
                            conclusions.add(c)

                # Disagreement detection after batches that include Phase 1 or Phase 4 agents
                self._run_disagreement_detection(outputs, session, completed)

                # Gap detection
                new_gaps = self._detect_gaps(outputs, conclusions, session, plan)
                for g in new_gaps:
                    if g.gap_id not in known_gap_ids:
                        known_gap_ids.add(g.gap_id)
                        conclusions.add_gap(g)
                        self._log(
                            "detect_gap",
                            g.description,
                            data={"gap_type": g.gap_type.value, "severity": g.severity.value},
                        )

                # Follow-up scheduling within iteration budget
                if plan.current_iteration < plan.max_followup_iterations:
                    for fs in self._plan_followups(conclusions.gaps, outputs, plan):
                        plan.add_spec(fs)
                        self._log(
                            "plan_followup",
                            fs.rationale,
                            affected_agents=[fs.agent_name],
                        )

            plan.current_iteration += 1

        self._update_answered_questions(conclusions, outputs)
        return outputs, conclusions

    def _execute_batch(
        self,
        specs: list[AgentSpec],
        outputs: dict[str, Any],
        session: AnalysisSession,
    ) -> dict[str, Any]:
        """Execute a batch of specs in parallel, returning {agent_name: output}."""
        if not specs:
            return {}

        agent_map = self._build_agent_map()
        results: dict[str, Any] = {}

        def _run_one(spec: AgentSpec) -> tuple[str, Any]:
            agent = agent_map.get(spec.agent_name)
            if agent is None:
                return spec.agent_name, None
            kwargs = self._build_agent_kwargs(spec, outputs)
            try:
                out = agent.execute(session.symbol, session, **kwargs)
                return spec.agent_name, out
            except Exception as exc:
                session.record_agent_failed(spec.agent_name, str(exc))
                return spec.agent_name, None

        if len(specs) == 1:
            name, out = _run_one(specs[0])
            results[name] = out
        else:
            with ThreadPoolExecutor(max_workers=min(self._max_phase_workers, len(specs))) as exe:
                futures = {exe.submit(_run_one, spec): spec for spec in specs}
                for future in as_completed(futures):
                    try:
                        name, out = future.result()
                        results[name] = out
                    except Exception as exc:
                        spec = futures[future]
                        session.record_agent_failed(spec.agent_name, str(exc))
                        results[spec.agent_name] = None

        return results

    def _build_agent_kwargs(self, spec: AgentSpec, outputs: dict[str, Any]) -> dict[str, Any]:
        """Build kwargs dict for an agent from its context_keys and available outputs."""
        kwargs: dict[str, Any] = {}
        options_kwarg = _AGENT_OPTIONS_KWARG.get(spec.agent_name, KEY_TO_KWARG["options"])

        for key in spec.context_keys:
            value = outputs.get(key)
            if value is None:
                continue
            if key == "options":
                kwargs[options_kwarg] = value
            else:
                kwarg_name = KEY_TO_KWARG.get(key, key)
                kwargs[kwarg_name] = value

        return kwargs

    def _build_agent_map(self) -> dict[str, Any]:
        """Build a fresh dict of {agent_name: agent_instance}."""
        return {
            "MarketDataAgent": MarketDataAgent(self._registry),
            "TechnicalAnalysisAgent": TechnicalAnalysisAgent(self._registry),
            "OptionsFlowAgent": OptionsFlowAgent(self._registry),
            "MarketMakerPositioningAgent": MarketMakerPositioningAgent(self._registry),
            "ForecastAgent": ForecastAgent(self._registry),
            "StrategyAgent": StrategyAgent(self._registry),
            "RiskAgent": RiskAgent(self._registry),
            "ReportAgent": ReportAgent(self._registry),
        }

    # ------------------------------------------------------------------
    # Conclusion extraction
    # ------------------------------------------------------------------

    def _extract_conclusions(self, agent_name: str, output: Any) -> list[Conclusion]:
        """Dispatch to the appropriate extractor for the agent."""
        try:
            extractors = {
                "TechnicalAnalysisAgent": self._extract_from_technical,
                "OptionsFlowAgent": self._extract_from_options,
                "MarketMakerPositioningAgent": self._extract_from_positioning,
                "ForecastAgent": self._extract_from_forecast,
                "RiskAgent": self._extract_from_risk,
                "StrategyAgent": self._extract_from_strategy,
            }
            fn = extractors.get(agent_name)
            return fn(output) if fn else []
        except Exception:
            return []

    def _extract_from_technical(self, output: TechnicalReport) -> list[Conclusion]:
        conclusions = []
        if hasattr(output, "interpretation") and output.interpretation:
            interp = output.interpretation
            claim = f"Technical bias: {interp.bias.value if hasattr(interp, 'bias') else str(interp)}"
            conclusions.append(
                Conclusion(
                    source_agent="TechnicalAnalysisAgent",
                    claim=claim,
                    epistemic_label=EpistemicLabel.INFERENCE,
                    confidence=getattr(output.confidence, "value", 0.5),
                    tags=["technical", "directional"],
                )
            )
        elif hasattr(output, "signal"):
            conclusions.append(
                Conclusion(
                    source_agent="TechnicalAnalysisAgent",
                    claim=f"Technical signal: {output.signal.value}",
                    epistemic_label=EpistemicLabel.INFERENCE,
                    confidence=getattr(output.confidence, "value", 0.5),
                    tags=["technical", "directional"],
                )
            )
        return conclusions

    def _extract_from_options(self, output: OptionsFlowReport) -> list[Conclusion]:
        conclusions = []
        if hasattr(output, "interpretation") and output.interpretation:
            interp = output.interpretation
            claim = f"Options bias: {interp.bias.value if hasattr(interp, 'bias') else str(interp)}"
            conclusions.append(
                Conclusion(
                    source_agent="OptionsFlowAgent",
                    claim=claim,
                    epistemic_label=EpistemicLabel.INFERENCE,
                    confidence=getattr(output.confidence, "value", 0.5),
                    tags=["options", "directional"],
                )
            )
        elif hasattr(output, "signal"):
            conclusions.append(
                Conclusion(
                    source_agent="OptionsFlowAgent",
                    claim=f"Options signal: {output.signal.value}",
                    epistemic_label=EpistemicLabel.INFERENCE,
                    confidence=getattr(output.confidence, "value", 0.5),
                    tags=["options", "directional"],
                )
            )
        return conclusions

    def _extract_from_positioning(self, output: MMPositioningReport) -> list[Conclusion]:
        conclusions = []
        if hasattr(output, "positioning") and output.positioning:
            pos = output.positioning
            claim = (
                f"Dealer spot hedge bias: {pos.dealer_spot_hedge_bias.value}"
                if hasattr(pos, "dealer_spot_hedge_bias")
                else "Dealer positioning available"
            )
            conclusions.append(
                Conclusion(
                    source_agent="MarketMakerPositioningAgent",
                    claim=claim,
                    epistemic_label=EpistemicLabel.INFERENCE,
                    confidence=getattr(output.confidence, "value", 0.5),
                    tags=["positioning", "directional"],
                )
            )
        return conclusions

    def _extract_from_forecast(self, output: ForecastReport) -> list[Conclusion]:
        conclusions = []
        if hasattr(output, "bias_5d"):
            claim = (
                f"5-day bias: {output.bias_5d.value}, confidence: {output.confidence_5d:.0%}"
            )
            conclusions.append(
                Conclusion(
                    source_agent="ForecastAgent",
                    claim=claim,
                    epistemic_label=EpistemicLabel.INFERENCE,
                    confidence=output.confidence_5d,
                    tags=["forecast", "directional"],
                )
            )
        if hasattr(output, "price_targets") and output.price_targets:
            pt = output.price_targets
            claim = (
                f"Price target: {pt.point_estimate:.2f} "
                f"[{pt.range_1sigma_low:.2f} – {pt.range_1sigma_high:.2f}]"
            )
            conclusions.append(
                Conclusion(
                    source_agent="ForecastAgent",
                    claim=claim,
                    epistemic_label=EpistemicLabel.INFERENCE,
                    confidence=getattr(output, "confidence_5d", 0.5),
                    tags=["forecast", "price_target"],
                )
            )
        return conclusions

    def _extract_from_risk(self, output: RiskReport) -> list[Conclusion]:
        conclusions = []
        if hasattr(output, "risk_flags") and output.risk_flags:
            for flag in output.risk_flags:
                severity = getattr(flag, "severity", None)
                if severity in (RiskSeverity.HIGH, RiskSeverity.CRITICAL):
                    conclusions.append(
                        Conclusion(
                            source_agent="RiskAgent",
                            claim=f"Risk flag [{severity.value}]: {flag.description}",
                            epistemic_label=EpistemicLabel.INFERENCE,
                            confidence=0.7,
                            tags=["risk", severity.value.lower()],
                        )
                    )
        if hasattr(output, "overall_risk_level") and output.overall_risk_level:
            conclusions.append(
                Conclusion(
                    source_agent="RiskAgent",
                    claim=f"Overall risk level: {output.overall_risk_level}",
                    epistemic_label=EpistemicLabel.INFERENCE,
                    confidence=0.6,
                    tags=["risk", "summary"],
                )
            )
        return conclusions

    def _extract_from_strategy(self, output: StrategyReport) -> list[Conclusion]:
        conclusions = []
        if hasattr(output, "primary_recommendation") and output.primary_recommendation:
            rec = output.primary_recommendation
            name = getattr(rec, "strategy_type", str(rec))
            claim = f"Primary strategy: {name}"
            conclusions.append(
                Conclusion(
                    source_agent="StrategyAgent",
                    claim=claim,
                    epistemic_label=EpistemicLabel.RECOMMENDATION,
                    confidence=getattr(rec, "conviction", 0.5),
                    tags=["strategy", "recommendation"],
                )
            )
        return conclusions

    # ------------------------------------------------------------------
    # Gap detection
    # ------------------------------------------------------------------

    def _detect_gaps(
        self,
        outputs: dict[str, Any],
        conclusions: ConclusionSet,
        session: AnalysisSession,
        plan: OrchestrationPlan,
    ) -> list[InformationGap]:
        gaps: list[InformationGap] = []

        # Support both short keys ("market_data") and agent-name keys ("MarketDataAgent")
        def _get(short_key: str, agent_name: str) -> Any:
            return outputs.get(agent_name) or outputs.get(short_key)

        md: Optional[MarketDataReport] = _get("market_data", "MarketDataAgent")

        # NO_OPTIONS_DATA — options chain absent or empty
        if md is not None and not _get("options", "OptionsFlowAgent"):
            has_chain = md.has_options if hasattr(md, "has_options") else bool(
                md.options_chain if hasattr(md, "options_chain") else False
            )
            if not has_chain:
                gaps.append(
                    InformationGap(
                        gap_id="NO_OPTIONS_DATA_001",
                        gap_type=GapType.NO_OPTIONS_DATA,
                        description="Options chain unavailable; options-dependent agents will be skipped.",
                        severity=GapSeverity.DEGRADING,
                        affected_agents=["OptionsFlowAgent", "MarketMakerPositioningAgent"],
                    )
                )

        # INSUFFICIENT_HISTORY — not enough OHLCV bars
        if md is not None:
            bar_count = (
                md.bar_count if hasattr(md, "bar_count")
                else len(md.ohlcv_bars) if hasattr(md, "ohlcv_bars")
                else len(md.bars) if hasattr(md, "bars")
                else None
            )
            if bar_count is not None and bar_count < 30:
                gaps.append(
                    InformationGap(
                        gap_id="INSUFFICIENT_HISTORY_001",
                        gap_type=GapType.INSUFFICIENT_HISTORY,
                        description=f"Only {bar_count} OHLCV bars available; indicators may be unreliable.",
                        severity=GapSeverity.BLOCKING if bar_count < 10 else GapSeverity.DEGRADING,
                        affected_agents=["TechnicalAnalysisAgent", "ForecastAgent"],
                    )
                )

        # LOW_CONFIDENCE — forecast confidence below threshold
        forecast: Optional[ForecastReport] = _get("forecast", "ForecastAgent")
        if forecast is not None and hasattr(forecast, "confidence_5d"):
            if forecast.confidence_5d < 0.35:
                gaps.append(
                    InformationGap(
                        gap_id="LOW_CONFIDENCE_001",
                        gap_type=GapType.LOW_CONFIDENCE,
                        description=f"Forecast confidence is low ({forecast.confidence_5d:.0%}); output is unreliable.",
                        severity=GapSeverity.ACCEPTABLE,
                        affected_agents=["ForecastAgent"],
                    )
                )

        # AGENT_FAILURE — required or optional spec failed
        for spec in plan.specs:
            if spec.status == AgentSpecStatus.FAILED:
                gap_id = f"AGENT_FAILURE_{spec.agent_name.upper()}_001"
                severity = (
                    GapSeverity.BLOCKING
                    if not spec.is_optional
                    else GapSeverity.DEGRADING
                )
                gaps.append(
                    InformationGap(
                        gap_id=gap_id,
                        gap_type=GapType.AGENT_FAILURE,
                        description=f"Agent {spec.agent_name} failed: {spec.rationale}",
                        severity=severity,
                        affected_agents=[spec.agent_name],
                    )
                )

        return gaps

    def _plan_followups(
        self,
        gaps: list[InformationGap],
        outputs: dict[str, Any],
        plan: OrchestrationPlan,
    ) -> list[AgentSpec]:
        """Schedule follow-up retry specs for optional agents that failed,
        and process AGENT_REQUEST plans from completed agents."""
        follow_ups: list[AgentSpec] = []

        # Existing: retry optional agents that failed
        for gap in gaps:
            if gap.resolved:
                continue
            if gap.gap_type != GapType.AGENT_FAILURE:
                continue
            for agent_name in gap.affected_agents:
                spec = plan.get_spec(agent_name)
                if spec is None:
                    continue
                # Only retry optional agents within retry budget
                if not spec.is_optional:
                    continue
                if spec.invocation_count >= spec.max_retries:
                    continue
                retry_spec = AgentSpec(
                    agent_name=agent_name,
                    priority=spec.priority,
                    dependencies=spec.dependencies,
                    is_optional=spec.is_optional,
                    skip_condition=spec.skip_condition,
                    context_keys=spec.context_keys,
                    rationale=f"Retry after failure (attempt {spec.invocation_count + 1})",
                    invocation_count=spec.invocation_count + 1,
                )
                follow_ups.append(retry_spec)

        # New: process AGENT_REQUEST plans from completed agents
        agent_map_names = set(self._build_agent_map().keys())
        for agent_name, output in outputs.items():
            if output is None:
                continue
            agent_plan = getattr(output, "plan", None)
            if agent_plan is None:
                continue
            if agent_plan.next_step_type != NextStepType.AGENT_REQUEST:
                continue
            requested = agent_plan.next_agent_request
            if not requested or requested not in agent_map_names:
                continue
            # Don't duplicate specs already in plan
            if plan.get_spec(requested) is not None:
                continue
            # Get template spec or build minimal one
            template = _AGENT_SPEC_TEMPLATES.get(requested)
            follow_ups.append(AgentSpec(
                agent_name=requested,
                priority=template.priority if template else 8,
                dependencies=[agent_name],
                is_optional=True,
                rationale=(
                    f"Requested by {agent_name}: "
                    f"{agent_plan.next_agent_reason or 'additional context needed'}"
                ),
            ))

        return follow_ups

    # ------------------------------------------------------------------
    # Disagreement passthrough
    # ------------------------------------------------------------------

    def _run_disagreement_detection(
        self,
        outputs: dict[str, Any],
        session: AnalysisSession,
        completed: set[str],
    ) -> None:
        """Invoke DisagreementDetector and DisagreementResolver on available outputs."""
        phase1 = {"TechnicalAnalysisAgent", "OptionsFlowAgent", "MarketMakerPositioningAgent"}
        phase4 = {"StrategyAgent", "RiskAgent"}

        if completed & phase1:
            self._detector.detect_all(
                session=session,
                technical=outputs.get("TechnicalAnalysisAgent"),
                options=outputs.get("OptionsFlowAgent"),
                positioning=outputs.get("MarketMakerPositioningAgent"),
            )
            # Run cross-agent consensus synthesis after Phase 1 agents complete.
            # Store ValidationReport on session so ForecastAgent can use it.
            if session.validation_report is None:
                session.validation_report = self._consensus.synthesize(
                    session=session,
                    technical=outputs.get("TechnicalAnalysisAgent"),
                    options=outputs.get("OptionsFlowAgent"),
                    positioning=outputs.get("MarketMakerPositioningAgent"),
                )
                self._log(
                    "consensus_synthesis",
                    f"Consensus: {session.validation_report.consensus_signal} "
                    f"@ {session.validation_report.consensus_confidence:.0%}",
                    data={
                        "consensus_signal": session.validation_report.consensus_signal,
                        "consensus_confidence": session.validation_report.consensus_confidence,
                        "n_agreements": session.validation_report.n_agreements,
                        "n_conflicts": session.validation_report.n_conflicts,
                    },
                )

        if completed & phase4:
            self._detector.detect_all(
                session=session,
                strategy=outputs.get("StrategyAgent"),
                risk=outputs.get("RiskAgent"),
            )

        forecast = outputs.get("ForecastAgent")
        if forecast and session.has_unresolved_disagreements:
            self._resolver.resolve(session, forecast)

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------

    def _synthesize(
        self,
        objective: AnalysisObjective,
        outputs: dict[str, Any],
        conclusions: ConclusionSet,
        session: AnalysisSession,
    ) -> Optional[FinalReport]:
        """Run ReportAgent on all accumulated outputs to produce the FinalReport."""
        report_output = outputs.get("ReportAgent")
        if isinstance(report_output, FinalReport):
            return report_output

        # If ReportAgent didn't run, produce a minimal fallback
        return FinalReport(
            symbol=objective.symbol,
            epistemic_layer=EpistemicLabel.FACT,
            agent_name="ReportAgent",
            confidence=ConfidenceScore.unavailable(),
            signal=AgentSignal.INCONCLUSIVE,
            full_markdown=(
                f"# {objective.symbol} Analysis\n\n"
                f"_Report generation failed or was not included in the plan._\n\n"
                f"Conclusions: {conclusions.summary()}"
            ),
        )

    def _update_answered_questions(
        self,
        conclusions: ConclusionSet,
        outputs: dict[str, Any],
    ) -> None:
        """Mark forecast questions as answered if ForecastAgent completed."""
        forecast = outputs.get("ForecastAgent")
        if forecast is None:
            return
        for q in list(conclusions.open_questions):
            if any(kw in q.lower() for kw in ("target", "bias", "range", "direction", "price")):
                conclusions.mark_question_answered(q, "ForecastAgent")

    # ------------------------------------------------------------------
    # Decision logging
    # ------------------------------------------------------------------

    def _log(
        self,
        decision_type: str,
        rationale: str,
        affected_agents: Optional[list[str]] = None,
        data: Optional[dict[str, Any]] = None,
    ) -> OrchestrationDecision:
        decision = OrchestrationDecision(
            decision_type=decision_type,
            rationale=rationale,
            affected_agents=affected_agents or [],
            data=data or {},
        )
        self._decision_log.append(decision)
        return decision


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _group_by_priority(specs: list[AgentSpec]) -> list[list[AgentSpec]]:
    """Group specs by ascending priority value. Each group runs together."""
    priority_map: dict[int, list[AgentSpec]] = {}
    for s in specs:
        priority_map.setdefault(s.priority, []).append(s)
    return [priority_map[p] for p in sorted(priority_map)]
