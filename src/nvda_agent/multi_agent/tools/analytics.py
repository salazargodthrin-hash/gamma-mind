"""Analytics tools — wrap technical and options analytics modules."""

from __future__ import annotations

from typing import Any, Optional

from nvda_agent.multi_agent.tools.base import BaseTool, ToolResult


# ---------------------------------------------------------------------------
# Technical analytics tools
# ---------------------------------------------------------------------------


class ComputeTechnicalIndicatorsTool(BaseTool):
    """Compute EMA, RSI, MACD, Bollinger Bands, ATR, VWAP, Stochastic."""

    _name = "compute_technical_indicators"
    _description = (
        "Given a list of OHLCV bar dicts, compute technical indicators "
        "(EMA9/21/50/200, RSI14, MACD, Bollinger Bands, ATR14, VWAP, Stochastic). "
        "Returns a dict of indicator values."
    )
    _allowed_agents = frozenset({"TechnicalAnalysisAgent", "ForecastAgent"})

    def run(self, bars: list[dict], **_: Any) -> ToolResult:
        def _compute():
            from datetime import datetime, timezone

            from nvda_agent.schemas import OHLCVBar
            from nvda_agent.technical.indicators import compute_signals

            ohlcv_bars: list[OHLCVBar] = []
            for b in bars:
                date_val = b.get("date")
                if isinstance(date_val, datetime):
                    ts = date_val
                elif isinstance(date_val, str):
                    if "T" in date_val or " " in date_val:
                        ts = datetime.fromisoformat(date_val)
                    else:
                        parts = date_val.split("-")
                        ts = datetime(int(parts[0]), int(parts[1]), int(parts[2]), tzinfo=timezone.utc)
                else:
                    ts = datetime.now(tz=timezone.utc)
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                ohlcv_bars.append(OHLCVBar(
                    ts=ts,
                    open=float(b.get("open", b.get("close", 0.0))),
                    high=float(b.get("high", b.get("close", 0.0))),
                    low=float(b.get("low", b.get("close", 0.0))),
                    close=float(b.get("close", 0.0)),
                    volume=float(b.get("volume", 0)),
                ))

            signals = compute_signals(ohlcv_bars)
            return {
                "ema9": signals.ema_9,
                "ema21": signals.ema_21,
                "ema50": signals.ema_50,
                "ema200": signals.ema_200,
                "rsi14": signals.rsi_14,
                "macd": signals.macd,
                "macd_signal": signals.macd_signal,
                "macd_hist": signals.macd_hist,
                "bb_upper": signals.bb_upper,
                "bb_mid": signals.bb_mid,
                "bb_lower": signals.bb_lower,
                "atr14": signals.atr_14,
                "vwap": signals.vwap,
                "stoch_k": signals.stoch_k,
                "stoch_d": signals.stoch_d,
            }

        return self._timed(_compute)


class FindPriceLevelsTool(BaseTool):
    """Identify key support/resistance price levels."""

    _name = "find_price_levels"
    _description = (
        "Find key support and resistance price levels from OHLCV bars. "
        "Returns a dict with 'support' and 'resistance' level lists."
    )
    _allowed_agents = frozenset({"TechnicalAnalysisAgent", "ForecastAgent", "RiskAgent"})

    def run(self, bars: list[dict], **_: Any) -> ToolResult:
        def _compute():
            import pandas as pd

            from nvda_agent.technical.levels import find_levels

            df = pd.DataFrame(bars)
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date").sort_index()
            levels = find_levels(df)
            return {
                "support": levels.support,
                "resistance": levels.resistance,
                "pivot": levels.pivot,
            }

        return self._timed(_compute)


class ClassifyMarketRegimeTool(BaseTool):
    """Classify the current market regime (trending/ranging/volatile)."""

    _name = "classify_market_regime"
    _description = (
        "Classify the market regime from OHLCV bars. "
        "Returns regime label and trend direction."
    )
    _allowed_agents = frozenset(
        {"TechnicalAnalysisAgent", "MacroAgent", "ForecastAgent", "RiskAgent"}
    )

    def run(self, bars: list[dict], **_: Any) -> ToolResult:
        def _compute():
            import pandas as pd

            from nvda_agent.technical.regime import classify_regime

            df = pd.DataFrame(bars)
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date").sort_index()
            regime = classify_regime(df)
            return {
                "regime": regime.regime if hasattr(regime, "regime") else str(regime),
                "trend_direction": getattr(regime, "trend_direction", "unknown"),
                "volatility_state": getattr(regime, "volatility_state", "unknown"),
            }

        return self._timed(_compute)


# ---------------------------------------------------------------------------
# Options analytics tools
# ---------------------------------------------------------------------------


class ComputeMaxPainTool(BaseTool):
    """Compute max pain strike for the nearest expiration."""

    _name = "compute_max_pain"
    _description = (
        "Compute the max pain strike — the price at which aggregate option "
        "holder losses are maximised at expiration."
    )
    _allowed_agents = frozenset(
        {"OptionsFlowAgent", "MarketMakerPositioningAgent", "ForecastAgent"}
    )

    def run(self, chain_data: dict, expiration: Optional[str] = None, **_: Any) -> ToolResult:
        def _compute():
            from nvda_agent.options_analytics.max_pain import compute_max_pain

            # Rebuild a minimal chain object from the serialised dict
            from nvda_agent.schemas import OptionsChain

            chain = _chain_from_dict(chain_data)
            exp = _pick_expiration(chain, expiration)
            result = compute_max_pain(chain, expiration=exp)
            return {
                "max_pain_strike": result.max_pain_strike,
                "expiration": str(result.expiration) if result.expiration else None,
                "total_pain": result.total_pain if hasattr(result, "total_pain") else None,
            }

        return self._timed(_compute)


class ComputeGEXTool(BaseTool):
    """Compute Gamma Exposure (GEX) and identify the gamma flip level."""

    _name = "compute_gex"
    _description = (
        "Compute Gamma Exposure (GEX). Returns total GEX, per-strike GEX, "
        "gamma flip level, and regime ('positive_gamma' | 'negative_gamma')."
    )
    _allowed_agents = frozenset(
        {"OptionsFlowAgent", "MarketMakerPositioningAgent", "ForecastAgent", "RiskAgent"}
    )

    def run(self, chain_data: dict, risk_free_rate: float = 0.05, **_: Any) -> ToolResult:
        def _compute():
            from nvda_agent.options_analytics.gamma_exposure import compute_gex

            chain = _chain_from_dict(chain_data)
            result = compute_gex(chain)
            if result is None:
                return {
                    "total_gex": None,
                    "gamma_flip": None,
                    "regime": "unavailable",
                    "gamma_availability": "unavailable",
                    "per_strike": [],
                }
            return {
                "total_gex": result.total_gex,
                "gamma_flip": result.gamma_flip,
                "regime": result.gamma_regime if hasattr(result, "gamma_regime") else None,
                "gamma_availability": getattr(result, "gamma_availability", "unavailable"),
                "per_strike": getattr(result, "per_strike_gex", []),
            }

        return self._timed(_compute)


class ComputeWallsTool(BaseTool):
    """Identify call wall and put wall (highest OI strikes)."""

    _name = "compute_walls"
    _description = (
        "Find call wall (largest call OI strike) and put wall (largest put OI strike). "
        "Also returns OI-weighted expected close."
    )
    _allowed_agents = frozenset(
        {"OptionsFlowAgent", "MarketMakerPositioningAgent", "ForecastAgent"}
    )

    def run(self, chain_data: dict, expiration: Optional[str] = None, **_: Any) -> ToolResult:
        def _compute():
            from nvda_agent.options_analytics.walls import compute_walls, oi_weighted_expected_close

            chain = _chain_from_dict(chain_data)
            exp = _pick_expiration(chain, expiration)
            walls = compute_walls(chain, expiration=exp)
            oi_close = oi_weighted_expected_close(chain, expiration=exp)
            return {
                "call_wall": getattr(walls, "call_wall_strike", None),
                "put_wall": getattr(walls, "put_wall_strike", None),
                "call_wall_oi": getattr(walls, "call_wall_oi", None),
                "put_wall_oi": getattr(walls, "put_wall_oi", None),
                "oi_weighted_close": oi_close,
            }

        return self._timed(_compute)


class ComputeOISkewTool(BaseTool):
    """Compute put/call OI skew (bearish/bullish positioning bias)."""

    _name = "compute_oi_skew"
    _description = (
        "Compute OI skew: put OI / call OI ratio, and interpretation "
        "('call_heavy' | 'put_heavy' | 'balanced')."
    )
    _allowed_agents = frozenset({"OptionsFlowAgent", "MarketMakerPositioningAgent"})

    def run(self, chain_data: dict, expiration: Optional[str] = None, **_: Any) -> ToolResult:
        def _compute():
            from nvda_agent.options_analytics.walls import oi_skew

            chain = _chain_from_dict(chain_data)
            exp = _pick_expiration(chain, expiration)
            result = oi_skew(chain, expiration=exp)
            return result if isinstance(result, dict) else {"skew": result}

        return self._timed(_compute)


class GetATMIVTool(BaseTool):
    """Get the at-the-money implied volatility for the nearest expiration."""

    _name = "get_atm_iv"
    _description = (
        "Return the ATM implied volatility (annualised) for the nearest expiration. "
        "Also returns the weekly expected move derived from IV."
    )
    _allowed_agents = frozenset(
        {"OptionsFlowAgent", "MarketMakerPositioningAgent", "ForecastAgent", "StrategyAgent", "RiskAgent"}
    )

    def run(self, chain_data: dict, **_: Any) -> ToolResult:
        def _compute():
            from nvda_agent.options_analytics.surface import build_surface

            chain = _chain_from_dict(chain_data)
            surface = build_surface(chain, enrich_greeks=False)
            spot = chain_data.get("spot_price", 0.0)
            atm_iv = getattr(surface, "atm_iv", None)

            # Weekly expected move ≈ spot × IV × sqrt(5/252)
            weekly_move = None
            if atm_iv and spot:
                import math

                weekly_move = round(spot * atm_iv * math.sqrt(5 / 252), 2)
            return {
                "atm_iv": atm_iv,
                "weekly_expected_move": weekly_move,
                "iv_percentile": getattr(surface, "iv_percentile", None),
                "iv_environment": (
                    "high" if (atm_iv or 0) > 0.45
                    else "low" if (atm_iv or 0) < 0.25
                    else "normal"
                ),
            }

        return self._timed(_compute)


# ---------------------------------------------------------------------------
# Scoring / aggregation tools (pure computation — no external data fetches)
# ---------------------------------------------------------------------------

_SIGNAL_WEIGHTS = {
    "ema_trend": 0.25,
    "rsi": 0.20,
    "macd": 0.20,
    "bb_position": 0.15,
    "stochastic": 0.10,
    "vwap": 0.10,
}


class ScoreTechnicalSignalsTool(BaseTool):
    """Score technical indicator signals into a composite directional bias."""

    _name = "score_technical_signals"
    _description = (
        "Given a dict of raw indicator values (close, ema21, ema50, ema200, rsi14, "
        "macd_hist, bb_upper, bb_lower, stoch_k, stoch_d, vwap), compute a weighted "
        "composite score and directional bias."
    )
    _allowed_agents = frozenset({"TechnicalAnalysisAgent"})

    def run(self, signals: dict, **_: Any) -> ToolResult:
        def _compute():
            from nvda_agent.multi_agent.schemas.base import AgentSignal

            s = signals
            score_components: dict[str, float] = {}
            close = s.get("close") or 0.0

            # EMA trend
            ema_votes = []
            if s.get("ema21") and close:
                ema_votes.append(1.0 if close > s["ema21"] else -1.0)
            if s.get("ema50") and close:
                ema_votes.append(1.0 if close > s["ema50"] else -1.0)
            if s.get("ema200") and close:
                ema_votes.append(0.5 if close > s["ema200"] else -0.5)
            score_components["ema_trend"] = (
                sum(ema_votes) / max(len(ema_votes), 1) if ema_votes else 0.0
            )

            # RSI
            rsi14 = s.get("rsi14")
            if rsi14 is not None:
                if rsi14 > 70:
                    score_components["rsi"] = -0.5
                elif rsi14 < 30:
                    score_components["rsi"] = 0.5
                elif rsi14 > 55:
                    score_components["rsi"] = 0.6
                elif rsi14 < 45:
                    score_components["rsi"] = -0.6
                else:
                    score_components["rsi"] = 0.0

            # MACD
            macd_hist = s.get("macd_hist")
            if macd_hist is not None:
                score_components["macd"] = 1.0 if macd_hist > 0 else -1.0

            # Bollinger Band position
            bb_upper = s.get("bb_upper")
            bb_lower = s.get("bb_lower")
            if bb_upper and bb_lower and close:
                bb_range = bb_upper - bb_lower
                if bb_range > 0:
                    pos = (close - bb_lower) / bb_range
                    score_components["bb_position"] = (pos - 0.5) * 2

            # Stochastic
            stoch_k = s.get("stoch_k")
            stoch_d = s.get("stoch_d")
            if stoch_k is not None and stoch_d is not None:
                if stoch_k > 80:
                    score_components["stochastic"] = -0.4
                elif stoch_k < 20:
                    score_components["stochastic"] = 0.4
                else:
                    score_components["stochastic"] = 0.4 if stoch_k > stoch_d else -0.4

            # VWAP
            vwap = s.get("vwap")
            if vwap and close:
                score_components["vwap"] = 0.5 if close > vwap else -0.5

            # Weighted composite
            total_weight = sum(_SIGNAL_WEIGHTS.get(k, 0.1) for k in score_components)
            composite = (
                sum(_SIGNAL_WEIGHTS.get(k, 0.1) * v for k, v in score_components.items())
                / total_weight
                if total_weight > 0
                else 0.0
            )

            # Agreement
            same_dir = sum(1 for v in score_components.values() if (v * composite) >= 0)
            agreement = same_dir / max(len(score_components), 1)

            # Cap when EMA trend and MACD disagree
            capped = (
                "ema_trend" in score_components
                and "macd" in score_components
                and (score_components["ema_trend"] * score_components["macd"]) < 0
            )
            effective_score = (
                min(abs(composite), 0.55) * (1 if composite >= 0 else -1) if capped else composite
            )

            bias = AgentSignal.from_magnitude(effective_score).value

            # Key findings
            findings: list[str] = []
            ema200 = s.get("ema200")
            if ema200 and close:
                findings.append(
                    f"Price {'above' if close > ema200 else 'below'} 200-EMA ({ema200:.2f})"
                )
            if rsi14 is not None:
                findings.append(f"RSI14 = {rsi14:.1f}")
            if macd_hist is not None:
                findings.append(
                    f"MACD histogram {'positive' if macd_hist > 0 else 'negative'} ({macd_hist:.3f})"
                )

            contradicting: list[str] = []
            if capped:
                contradicting.append("EMA trend and MACD disagree — capping confidence at 0.55")

            return {
                "score_components": score_components,
                "composite": composite,
                "agreement": agreement,
                "capped": capped,
                "bias": bias,
                "effective_score": effective_score,
                "key_findings": findings,
                "contradicting_signals": contradicting,
            }

        return self._timed(_compute)


class ScoreOptionsSignalsTool(BaseTool):
    """Score options flow signals into a composite directional bias."""

    _name = "score_options_signals"
    _description = (
        "Given an options snapshot dict (spot_price, max_pain, oi_skew_interpretation, "
        "gamma_regime, call_wall, put_wall, weekly_expected_move, iv_environment), "
        "compute a vote-averaged composite score and directional bias."
    )
    _allowed_agents = frozenset({"OptionsFlowAgent"})

    def run(self, snapshot: dict, **_: Any) -> ToolResult:
        def _compute():
            from nvda_agent.multi_agent.schemas.base import AgentSignal

            s = snapshot
            votes: list[float] = []
            findings: list[str] = []

            spot = s.get("spot_price") or 0.0
            max_pain = s.get("max_pain")

            # Max pain
            if max_pain and spot:
                delta = (max_pain - spot) / spot
                votes.append(max(min(delta * 10, 1.0), -1.0))
                findings.append(
                    f"Max pain at {max_pain:.2f} ({'above' if max_pain > spot else 'below'} spot)"
                )

            # OI skew
            oi_skew = s.get("oi_skew_interpretation")
            if oi_skew == "call_heavy":
                votes.append(0.6)
                findings.append("Call-heavy OI: market positioning bullish")
            elif oi_skew == "put_heavy":
                votes.append(-0.6)
                findings.append("Put-heavy OI: market positioning bearish / hedged")

            # GEX regime
            gamma_regime = s.get("gamma_regime")
            if gamma_regime == "positive_gamma":
                votes.append(0.2)
                findings.append("Positive GEX: dealers dampening moves (stabilising)")
            elif gamma_regime == "negative_gamma":
                votes.append(-0.2)
                findings.append("Negative GEX: dealers amplifying moves (destabilising)")

            # Call wall vs put wall
            call_wall = s.get("call_wall")
            put_wall = s.get("put_wall")
            if call_wall and put_wall and spot:
                call_dist = abs(call_wall - spot) / spot
                put_dist = abs(put_wall - spot) / spot
                if call_dist < put_dist:
                    votes.append(0.3)
                    findings.append(
                        f"Call wall at {call_wall:.2f} closer than put wall at {put_wall:.2f}"
                    )
                else:
                    votes.append(-0.3)
                    findings.append(
                        f"Put wall at {put_wall:.2f} closer than call wall at {call_wall:.2f}"
                    )

            if not votes:
                composite = 0.0
                agreement = 0.5
            else:
                composite = sum(votes) / len(votes)
                same_dir = sum(1 for v in votes if (v * composite) >= 0)
                agreement = same_dir / len(votes)

            bias = AgentSignal.from_magnitude(composite).value

            max_pain_distance_pct = (
                abs((max_pain - spot) / spot * 100) if (max_pain and spot) else None
            )
            weekly_expected_move = s.get("weekly_expected_move")

            return {
                "composite": composite,
                "agreement": agreement,
                "bias": bias,
                "key_findings": findings,
                "contradicting_signals": [],
                "max_pain_distance_pct": max_pain_distance_pct,
                "expected_weekly_move": weekly_expected_move,
            }

        return self._timed(_compute)


class ComputePositioningMetricsTool(BaseTool):
    """Compute market maker dealer positioning metrics from GEX, walls, and IV data."""

    _name = "compute_positioning_metrics"
    _description = (
        "Given GEX data, walls data, IV data, spot price, and optional max pain, "
        "compute dealer bias, squeeze risk, pinning probability, move amplification, "
        "and regime transition risk."
    )
    _allowed_agents = frozenset({"MarketMakerPositioningAgent"})

    def run(
        self,
        gex_data: dict,
        walls_data: dict,
        iv_data: dict,
        spot: float,
        max_pain: Optional[float] = None,
        **_: Any,
    ) -> ToolResult:
        def _compute():
            from nvda_agent.multi_agent.schemas.base import AgentSignal

            total_gex = gex_data.get("total_gex", 0.0) or 0.0
            gamma_flip = gex_data.get("gamma_flip")
            gamma_regime = gex_data.get("regime", "unavailable")

            call_wall = walls_data.get("call_wall")
            put_wall = walls_data.get("put_wall")
            atm_iv = iv_data.get("atm_iv") or 0.0

            reasoning: list[str] = []

            # Dealer hedge bias
            if gamma_regime == "positive_gamma":
                dealer_bias = AgentSignal.BEARISH.value
                reasoning.append("Positive GEX: dealers sell rallies, buy dips (stabilising)")
            elif gamma_regime == "negative_gamma":
                dealer_bias = AgentSignal.BULLISH.value
                reasoning.append("Negative GEX: dealers buy rallies, sell dips (amplifying)")
            else:
                dealer_bias = AgentSignal.INCONCLUSIVE.value
                reasoning.append("GEX regime unavailable — cannot model dealer bias")

            # Squeeze risk
            squeeze_risk = 0.0
            if gamma_regime == "negative_gamma":
                if call_wall and spot and call_wall > spot:
                    dist = (call_wall - spot) / spot
                    squeeze_risk = max(0.0, min(1.0, 0.8 - dist * 5))
                    reasoning.append(
                        f"Call wall at {call_wall:.2f} ({dist:.1%} above spot); squeeze risk elevated"
                    )
            elif gamma_regime == "positive_gamma":
                squeeze_risk = 0.05

            # Pinning probability
            pinning_prob = 0.0
            if max_pain and spot:
                dist = abs(max_pain - spot) / spot
                base_pin = max(0.0, 0.7 - dist * 10)
                iv_penalty = min(atm_iv * 0.5, 0.3)
                pinning_prob = max(0.0, base_pin - iv_penalty)
                reasoning.append(
                    f"Max pain at {max_pain:.2f}; pinning probability {pinning_prob:.1%}"
                )

            # Amplification
            if gamma_regime == "negative_gamma":
                total_gex_abs = abs(total_gex) if total_gex else 0
                amplification = 1.0 + min(total_gex_abs / 1e9, 0.5)
            elif gamma_regime == "positive_gamma":
                total_gex_abs = abs(total_gex) if total_gex else 0
                amplification = max(0.7, 1.0 - min(total_gex_abs / 2e9, 0.3))
            else:
                amplification = 1.0

            # Transition risk
            transition_risk = 0.0
            if gamma_flip and spot:
                flip_dist = abs(gamma_flip - spot) / spot
                transition_risk = max(0.0, 0.8 - flip_dist * 20)
                if transition_risk > 0.3:
                    reasoning.append(
                        f"Price within {flip_dist:.1%} of gamma flip ({gamma_flip:.2f}); transition risk high"
                    )

            key_strikes: list[float] = []
            if gamma_flip:
                key_strikes.append(gamma_flip)
            if call_wall:
                key_strikes.append(call_wall)
            if put_wall:
                key_strikes.append(put_wall)

            return {
                "dealer_bias": dealer_bias,
                "squeeze_risk": squeeze_risk,
                "pinning_probability": pinning_prob,
                "amplification": amplification,
                "transition_risk": transition_risk,
                "key_strikes": key_strikes,
                "reasoning": reasoning,
            }

        return self._timed(_compute)


class AggregateForecastSignalsTool(BaseTool):
    """Aggregate technical, options, and MM signals into a weighted composite forecast score."""

    _name = "aggregate_forecast_signals"
    _description = (
        "Given directional signal strings and confidence values for technical (40%), "
        "options (40%), and market-maker (10%) agents, compute a weighted composite score."
    )
    _allowed_agents = frozenset({"ForecastAgent"})

    def run(
        self,
        technical_signal: Optional[str] = None,
        options_signal: Optional[str] = None,
        mm_signal: Optional[str] = None,
        technical_confidence: float = 0.0,
        options_confidence: float = 0.0,
        mm_confidence: float = 0.0,
        **_: Any,
    ) -> ToolResult:
        def _compute():
            from nvda_agent.multi_agent.schemas.base import AgentSignal

            def _mag(sig_str: Optional[str]) -> float:
                if not sig_str:
                    return 0.0
                try:
                    return AgentSignal(sig_str).magnitude()
                except Exception:
                    return 0.0

            composite = (
                0.40 * _mag(technical_signal)
                + 0.40 * _mag(options_signal)
                + 0.10 * _mag(mm_signal)
            )
            return {"composite_score": composite}

        return self._timed(_compute)


class EstimateWeeklyMoveTool(BaseTool):
    """Estimate weekly price move and targets from IV/ATR and directional composite."""

    _name = "estimate_weekly_move"
    _description = (
        "Given spot price, ATM IV (optional), ATR14 (optional), and composite score, "
        "compute weekly 1-sigma move, bias-shifted point estimate, and price bands."
    )
    _allowed_agents = frozenset({"ForecastAgent"})

    def run(
        self,
        spot: float,
        atm_iv: Optional[float] = None,
        atr14: Optional[float] = None,
        composite: float = 0.0,
        **_: Any,
    ) -> ToolResult:
        def _compute():
            import math

            s = spot if spot else 100.0

            if atm_iv:
                weekly_1s = s * atm_iv * math.sqrt(5 / 252)
                iv_based = True
            elif atr14:
                weekly_1s = atr14 * math.sqrt(5)
                iv_based = False
            else:
                weekly_1s = s * 0.04
                iv_based = False

            bias_shift = composite * weekly_1s * 0.3
            point = round(s + bias_shift, 2)

            return {
                "weekly_1sigma": weekly_1s,
                "point_estimate": point,
                "range_1sigma_low": round(s - weekly_1s, 2),
                "range_1sigma_high": round(s + weekly_1s, 2),
                "range_2sigma_low": round(s - 2 * weekly_1s, 2),
                "range_2sigma_high": round(s + 2 * weekly_1s, 2),
                "bull_invalidation": round(s - 1.5 * weekly_1s, 2),
                "bear_invalidation": round(s + 1.5 * weekly_1s, 2),
                "iv_based": iv_based,
            }

        return self._timed(_compute)


class AssessDataQualityTool(BaseTool):
    """Assess OHLCV and options chain data quality based on threshold heuristics."""

    _name = "assess_data_quality"
    _description = (
        "Given a list of OHLCV bar dicts and an options chain dict, "
        "return quality labels ('good'|'partial'|'poor') and counts."
    )
    _allowed_agents = frozenset({"MarketDataAgent"})

    def run(self, bars: list, chain_data: dict, **_: Any) -> ToolResult:
        def _compute():
            ohlcv_bars_count = len(bars) if bars else 0
            options_expirations = 0
            options_contracts = 0

            if chain_data and isinstance(chain_data, dict):
                contracts_by_exp = chain_data.get("contracts_by_expiration", {})
                options_expirations = len(contracts_by_exp)
                for contracts in contracts_by_exp.values():
                    if isinstance(contracts, list):
                        options_contracts += len(contracts)

            ohlcv_ok = ohlcv_bars_count >= 30
            options_ok = options_contracts >= 20

            return {
                "ohlcv_bars_count": ohlcv_bars_count,
                "ohlcv_quality": (
                    "good" if ohlcv_bars_count >= 60 else ("partial" if ohlcv_ok else "poor")
                ),
                "options_expirations": options_expirations,
                "options_contracts": options_contracts,
                "options_quality": "good" if options_ok else "poor",
                "risk_free_rate_available": True,
            }

        return self._timed(_compute)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _chain_from_dict(data: dict):
    """Reconstruct an OptionsChain from a serialised dict (FetchChainTool format).

    FetchChainTool serialises as:
      { symbol, spot_price, expirations: [str], contracts_by_expiration: {exp: [contract_dict]} }

    OptionsChain requires:
      { symbol, as_of: datetime, underlying_price, contracts: [OptionContract], expirations: [date] }
    """
    from datetime import date, datetime, timezone

    from nvda_agent.schemas import OptionContract, OptionsChain, OptionType

    # If already an OptionsChain, return as-is
    if isinstance(data, OptionsChain):
        return data

    # Handle the serialized format from FetchChainTool
    if "contracts_by_expiration" in data:
        try:
            underlying_price = data.get("underlying_price") or data.get("spot_price", 0.0)
            as_of_raw = data.get("as_of")
            if isinstance(as_of_raw, datetime):
                as_of = as_of_raw
            elif isinstance(as_of_raw, str):
                as_of = datetime.fromisoformat(as_of_raw)
            else:
                as_of = datetime.now(tz=timezone.utc)

            # Parse expirations list
            expirations: list[date] = []
            for e in data.get("expirations", []):
                if isinstance(e, date) and not isinstance(e, datetime):
                    expirations.append(e)
                elif isinstance(e, str):
                    expirations.append(date.fromisoformat(e[:10]))

            # Flatten contracts_by_expiration → list[OptionContract]
            contracts: list[OptionContract] = []
            for exp_key, contract_dicts in data.get("contracts_by_expiration", {}).items():
                exp_date = date.fromisoformat(exp_key[:10]) if isinstance(exp_key, str) else exp_key
                for cd in contract_dicts:
                    otype_str = (cd.get("option_type") or "call").lower()
                    otype = OptionType.CALL if otype_str in ("call", "c") else OptionType.PUT
                    last = float(cd.get("last_price") or cd.get("last") or 0.0)
                    contracts.append(OptionContract(
                        strike=float(cd["strike"]),
                        expiration=exp_date,
                        option_type=otype,
                        bid=float(cd.get("bid") or last * 0.98),
                        ask=float(cd.get("ask") or last * 1.02),
                        last=last,
                        volume=int(cd.get("volume") or 0),
                        open_interest=int(cd.get("open_interest") or 0),
                        iv=float(cd.get("iv") or 0.0),
                        underlying_price=underlying_price,
                    ))

            return OptionsChain(
                symbol=data.get("symbol", ""),
                as_of=as_of,
                underlying_price=underlying_price,
                contracts=contracts,
                expirations=expirations,
            )
        except Exception:
            pass

    # Fallback: direct construction (may fail on missing required fields)
    try:
        return OptionsChain(**data)
    except Exception:
        class _DictChain:
            def __init__(self, d: dict) -> None:
                self.__dict__.update(d)

        return _DictChain(data)


def _pick_expiration(chain, requested: Optional[str]):
    """Return the first expiration as a date object; parse string if provided."""
    from datetime import date

    if requested:
        if isinstance(requested, str):
            return date.fromisoformat(requested[:10])
        return requested
    exps = getattr(chain, "expirations", [])
    if exps:
        exp = exps[0]
        if isinstance(exp, date):
            return exp
        if isinstance(exp, str):
            return date.fromisoformat(exp[:10])
    return None
