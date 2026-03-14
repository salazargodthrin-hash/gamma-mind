"""Claude tool_use JSON schema definitions.

Each constant is a dict matching the Anthropic tool schema format:
  { name, description, input_schema }

Grouped by:
  - Core computation tools (shared across specialists)
  - Per-specialist submit_analysis tools
  - Debate resolution tool
  - Synthesis / research note tool
"""

from __future__ import annotations

from typing import Any, TypeAlias

ToolSchema: TypeAlias = dict[str, Any]

# ---------------------------------------------------------------------------
# Core computation tools
# ---------------------------------------------------------------------------

FETCH_OHLCV: ToolSchema = {
    "name": "fetch_ohlcv",
    "description": (
        "Fetch historical daily OHLCV (Open/High/Low/Close/Volume) bar data for a ticker. "
        "Returns a summary with recent bars, period high/low, and current price. "
        "Call this first to understand current price context."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {
                "type": "string",
                "description": "Ticker symbol, e.g. 'NVDA'",
            },
            "lookback_days": {
                "type": "integer",
                "description": "Calendar days of history to fetch (default 90)",
                "default": 90,
            },
        },
        "required": ["symbol"],
    },
}

COMPUTE_TECHNICAL_INDICATORS: ToolSchema = {
    "name": "compute_technical_indicators",
    "description": (
        "Compute technical indicators for a symbol: EMA-9/21/50/200, RSI-14, "
        "MACD, Bollinger Bands, ATR-14, VWAP, Stochastic. "
        "Returns current readings for all indicators. "
        "Use this to assess trend, momentum, and volatility."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Ticker symbol"},
            "lookback_days": {
                "type": "integer",
                "description": "Days of history for indicator calculation (default 90)",
                "default": 90,
            },
        },
        "required": ["symbol"],
    },
}

FIND_PRICE_LEVELS: ToolSchema = {
    "name": "find_price_levels",
    "description": (
        "Identify key support and resistance price levels from historical OHLCV data. "
        "Returns a list of levels with price, type (support/resistance), "
        "strength (0-1), and description."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Ticker symbol"},
            "lookback_days": {
                "type": "integer",
                "description": "Days of history for level detection (default 90)",
                "default": 90,
            },
        },
        "required": ["symbol"],
    },
}

FETCH_OPTIONS_CHAIN: ToolSchema = {
    "name": "fetch_options_chain",
    "description": (
        "Fetch the current options chain snapshot for a symbol. "
        "Returns near-expiry call and put contracts with strike, OI, volume, IV, bid/ask. "
        "Use this before computing any options metrics."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Underlying ticker symbol"},
            "max_expirations": {
                "type": "integer",
                "description": "Maximum number of expirations to include (default 4)",
                "default": 4,
            },
        },
        "required": ["symbol"],
    },
}

COMPUTE_MAX_PAIN: ToolSchema = {
    "name": "compute_max_pain",
    "description": (
        "Compute the max pain strike — the price at which the total dollar value "
        "of expiring options is minimised (largest number of contracts expire worthless). "
        "Returns the max pain strike and its distance from current spot price."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Underlying ticker symbol"},
        },
        "required": ["symbol"],
    },
}

COMPUTE_GEX: ToolSchema = {
    "name": "compute_gex",
    "description": (
        "Compute dealer Gamma Exposure (GEX) for a symbol. "
        "Positive GEX → dealers long gamma → price pinning / mean-reversion expected. "
        "Negative GEX → dealers short gamma → amplified directional moves expected. "
        "Returns net GEX, gamma flip level, squeeze risk score (0-1)."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Underlying ticker symbol"},
        },
        "required": ["symbol"],
    },
}

COMPUTE_WALLS: ToolSchema = {
    "name": "compute_walls",
    "description": (
        "Identify call wall (strike with highest call OI) and put wall "
        "(strike with highest put OI) for the nearest expiration. "
        "Call wall acts as ceiling; put wall acts as floor. "
        "Returns strikes, OI levels, call/put OI ratio, and interpretation."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Underlying ticker symbol"},
        },
        "required": ["symbol"],
    },
}

COMPUTE_OI_SKEW: ToolSchema = {
    "name": "compute_oi_skew",
    "description": (
        "Compute the open interest skew between calls and puts. "
        "Positive skew → more call OI (bullish positioning). "
        "Negative skew → more put OI (hedging / bearish positioning). "
        "Returns a single numeric skew value."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Underlying ticker symbol"},
        },
        "required": ["symbol"],
    },
}

GET_ATM_IV: ToolSchema = {
    "name": "get_atm_iv",
    "description": (
        "Get the at-the-money implied volatility for the nearest expiration. "
        "Low IV (<30%) favours debit strategies. High IV (>50%) favours credit strategies. "
        "Returns ATM IV as a decimal (e.g. 0.45 = 45%) and an interpretation."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {"type": "string", "description": "Underlying ticker symbol"},
        },
        "required": ["symbol"],
    },
}

FETCH_MARKET_CONTEXT: ToolSchema = {
    "name": "fetch_market_context",
    "description": (
        "Fetch OHLCV data for broad market context symbols (QQQ, SOXX, ^VIX). "
        "Returns current price, period high/low, and return % for each symbol. "
        "Use this to assess whether the market environment is risk-on or risk-off."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "symbols": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Context symbols to fetch (default: ['QQQ', 'SOXX', '^VIX'])",
                "default": ["QQQ", "SOXX", "^VIX"],
            },
            "lookback_days": {
                "type": "integer",
                "description": "Days of history (default 60)",
                "default": 60,
            },
        },
        "required": [],
    },
}

CLASSIFY_MARKET_REGIME: ToolSchema = {
    "name": "classify_market_regime",
    "description": (
        "Classify the current market regime based on QQQ trend, SOXX trend, and VIX level. "
        "Returns regime score (+1 = full risk-on, -1 = full risk-off), "
        "VIX regime (low/normal/elevated/high), and trend labels."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "symbol": {
                "type": "string",
                "description": "Primary symbol (used for context; default 'NVDA')",
                "default": "NVDA",
            },
            "lookback_days": {
                "type": "integer",
                "description": "Days of history for regime classification (default 60)",
                "default": 60,
            },
        },
        "required": [],
    },
}


# ---------------------------------------------------------------------------
# Per-specialist submit_analysis tools
# ---------------------------------------------------------------------------

_ANALYST_VIEW_SUBMIT_PROPERTIES: ToolSchema = {
    "bias": {
        "type": "string",
        "enum": ["bullish", "bearish", "neutral"],
        "description": "Directional bias from this analyst's perspective",
    },
    "confidence": {
        "type": "number",
        "description": (
            "Confidence in bias from 0.0 to 1.0. "
            "If major indicators disagree, cap at 0.55. "
            "Only use >0.75 when signals are strongly aligned."
        ),
    },
    "headline": {
        "type": "string",
        "description": "One concise sentence summarising your view",
    },
    "key_findings": {
        "type": "array",
        "items": {"type": "string"},
        "description": "Main signals supporting your bias (3-5 bullets)",
    },
    "contradicting_evidence": {
        "type": "array",
        "items": {"type": "string"},
        "description": "Signals that contradict your view — be honest here",
    },
    "uncertainty_flags": {
        "type": "array",
        "items": {"type": "string"},
        "description": "Conditions that increase uncertainty (e.g. conflicting RSI/MACD)",
    },
    "data_quality_notes": {
        "type": "array",
        "items": {"type": "string"},
        "description": "Any data gaps or quality issues encountered",
    },
    "price_target": {
        "type": "number",
        "description": "Your estimated Friday close target price (optional)",
    },
    "support_level": {
        "type": "number",
        "description": "Key support level you identified (optional)",
    },
    "resistance_level": {
        "type": "number",
        "description": "Key resistance level you identified (optional)",
    },
    "reasoning_steps": {
        "type": "array",
        "items": {"type": "string"},
        "description": "Summary of your reasoning process",
    },
}

SUBMIT_TECHNICAL_ANALYSIS: ToolSchema = {
    "name": "submit_technical_analysis",
    "description": (
        "Submit your completed technical analysis view. "
        "Call this ONLY when you have finished all tool calls and are ready to submit. "
        "This ends the technical analysis phase."
    ),
    "input_schema": {
        "type": "object",
        "properties": _ANALYST_VIEW_SUBMIT_PROPERTIES,
        "required": ["bias", "confidence", "headline"],
    },
}

SUBMIT_OPTIONS_ANALYSIS: ToolSchema = {
    "name": "submit_options_analysis",
    "description": (
        "Submit your completed options analysis view. "
        "Call this ONLY when you have finished all tool calls and are ready to submit. "
        "This ends the options analysis phase."
    ),
    "input_schema": {
        "type": "object",
        "properties": _ANALYST_VIEW_SUBMIT_PROPERTIES,
        "required": ["bias", "confidence", "headline"],
    },
}

SUBMIT_MACRO_ANALYSIS: ToolSchema = {
    "name": "submit_macro_analysis",
    "description": (
        "Submit your completed macro analysis view. "
        "Call this ONLY when you have finished all tool calls and are ready to submit. "
        "This ends the macro analysis phase."
    ),
    "input_schema": {
        "type": "object",
        "properties": _ANALYST_VIEW_SUBMIT_PROPERTIES,
        "required": ["bias", "confidence", "headline"],
    },
}


# ---------------------------------------------------------------------------
# Debate resolution tool
# ---------------------------------------------------------------------------

SUBMIT_DEBATE_RESOLUTION: ToolSchema = {
    "name": "submit_debate_resolution",
    "description": (
        "Submit the debate resolution after reviewing all analyst views. "
        "Identify the core tension, weigh the evidence quality, and provide a resolution."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "contradictions_identified": {
                "type": "array",
                "items": {"type": "string"},
                "description": "The specific contradictions between analyst views",
            },
            "resolution": {
                "type": "string",
                "description": (
                    "How the debate resolves: which view is more credible and why. "
                    "Can acknowledge irresolution if evidence is genuinely mixed."
                ),
            },
            "confidence_adjustment": {
                "type": "number",
                "description": (
                    "Adjustment to overall confidence (-0.3 to 0.0). "
                    "Negative value reflects uncertainty from disagreement."
                ),
            },
            "views_presented": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Brief label for each view presented "
                    "(e.g. 'Technical: bullish 70%')"
                ),
            },
        },
        "required": ["resolution", "confidence_adjustment"],
    },
}


# ---------------------------------------------------------------------------
# Synthesis / final research note tool
# ---------------------------------------------------------------------------

SUBMIT_RESEARCH_NOTE: ToolSchema = {
    "name": "submit_research_note",
    "description": (
        "Submit the final synthesised research note after reviewing all specialist views. "
        "Synthesise the evidence into a unified directional view with uncertainty assessment."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "consensus_bias": {
                "type": "string",
                "enum": ["bullish", "bearish", "neutral"],
                "description": "Overall consensus directional bias",
            },
            "confidence": {
                "type": "number",
                "description": "Overall confidence 0.0–1.0 (after debate adjustment if applicable)",
            },
            "uncertainty_level": {
                "type": "string",
                "enum": ["LOW", "MODERATE", "HIGH", "VERY_HIGH"],
                "description": (
                    "LOW: signals strongly aligned; "
                    "MODERATE: minor disagreements; "
                    "HIGH: significant contradictions; "
                    "VERY_HIGH: analysts in strong disagreement or data gaps"
                ),
            },
            "friday_close_target": {
                "type": "number",
                "description": "Point estimate for Friday close (optional)",
            },
            "friday_close_range_low": {
                "type": "number",
                "description": "Lower bound of Friday close range (~1σ, optional)",
            },
            "friday_close_range_high": {
                "type": "number",
                "description": "Upper bound of Friday close range (~1σ, optional)",
            },
            "key_uncertainties": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Top 2-4 factors that could invalidate this view",
            },
            "invalidation_triggers": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Specific price levels or events that would invalidate the thesis",
            },
            "synthesis_narrative": {
                "type": "string",
                "description": "2-4 paragraph narrative synthesising all views",
            },
            "executive_summary": {
                "type": "array",
                "items": {"type": "string"},
                "description": "3-5 bullet-point executive summary",
            },
        },
        "required": [
            "consensus_bias",
            "confidence",
            "uncertainty_level",
            "synthesis_narrative",
            "executive_summary",
        ],
    },
}


# ---------------------------------------------------------------------------
# Per-specialist tool sets
# ---------------------------------------------------------------------------

TECHNICAL_TOOLS: list[ToolSchema] = [
    FETCH_OHLCV,
    COMPUTE_TECHNICAL_INDICATORS,
    FIND_PRICE_LEVELS,
    CLASSIFY_MARKET_REGIME,
    SUBMIT_TECHNICAL_ANALYSIS,
]

OPTIONS_TOOLS: list[ToolSchema] = [
    FETCH_OHLCV,
    FETCH_OPTIONS_CHAIN,
    COMPUTE_MAX_PAIN,
    COMPUTE_GEX,
    COMPUTE_WALLS,
    COMPUTE_OI_SKEW,
    GET_ATM_IV,
    SUBMIT_OPTIONS_ANALYSIS,
]

MACRO_TOOLS: list[ToolSchema] = [
    FETCH_MARKET_CONTEXT,
    CLASSIFY_MARKET_REGIME,
    FETCH_OHLCV,
    SUBMIT_MACRO_ANALYSIS,
]

DEBATE_TOOLS: list[ToolSchema] = [SUBMIT_DEBATE_RESOLUTION]

SYNTHESIS_TOOLS: list[ToolSchema] = [SUBMIT_RESEARCH_NOTE]

# Map analyst_type → (tool_list, submit_tool_name)
ANALYST_TOOL_MAP: dict[str, tuple[list[ToolSchema], str]] = {
    "technical": (TECHNICAL_TOOLS, "submit_technical_analysis"),
    "options": (OPTIONS_TOOLS, "submit_options_analysis"),
    "macro": (MACRO_TOOLS, "submit_macro_analysis"),
}
