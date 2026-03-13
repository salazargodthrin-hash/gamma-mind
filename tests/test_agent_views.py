"""Tests for agent Pydantic schemas (views.py)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nvda_agent.agent.views import (
    AnalystView,
    DebateRecord,
    ResearchNote,
    UncertaintyLevel,
)


class TestUncertaintyLevel:
    def test_all_values_exist(self):
        assert UncertaintyLevel.LOW == "LOW"
        assert UncertaintyLevel.MODERATE == "MODERATE"
        assert UncertaintyLevel.HIGH == "HIGH"
        assert UncertaintyLevel.VERY_HIGH == "VERY_HIGH"

    def test_is_str_enum(self):
        assert isinstance(UncertaintyLevel.HIGH, str)


class TestAnalystView:
    def _minimal(self, **kwargs) -> dict:
        return {
            "analyst_type": "technical",
            "bias": "bullish",
            "confidence": 0.70,
            **kwargs,
        }

    def test_valid_minimal(self):
        view = AnalystView(**self._minimal())
        assert view.analyst_type == "technical"
        assert view.bias == "bullish"
        assert view.confidence == 0.70
        assert view.headline == ""
        assert view.key_findings == []

    def test_confidence_bounds_valid(self):
        for conf in [0.0, 0.5, 1.0]:
            v = AnalystView(**self._minimal(confidence=conf))
            assert v.confidence == conf

    def test_confidence_below_zero_rejected(self):
        with pytest.raises(ValidationError):
            AnalystView(**self._minimal(confidence=-0.01))

    def test_confidence_above_one_rejected(self):
        with pytest.raises(ValidationError):
            AnalystView(**self._minimal(confidence=1.01))

    def test_full_fields(self):
        view = AnalystView(
            analyst_type="options",
            bias="bearish",
            confidence=0.65,
            headline="GEX negative; put walls dominate",
            key_findings=["Net GEX negative", "Put wall at $120"],
            contradicting_evidence=["Call OI skew slightly positive"],
            uncertainty_flags=["gamma_availability=partial"],
            data_quality_notes=["yfinance options data may be stale"],
            price_target=118.0,
            support_level=115.0,
            resistance_level=125.0,
            tools_called=["fetch_options_chain", "compute_gex"],
            reasoning_steps=["Checked GEX", "Identified walls"],
        )
        assert view.price_target == 118.0
        assert len(view.tools_called) == 2

    def test_optional_price_fields_default_none(self):
        view = AnalystView(**self._minimal())
        assert view.price_target is None
        assert view.support_level is None
        assert view.resistance_level is None

    def test_all_bias_values(self):
        for bias in ["bullish", "bearish", "neutral"]:
            view = AnalystView(**self._minimal(bias=bias))
            assert view.bias == bias


class TestDebateRecord:
    def test_defaults(self):
        rec = DebateRecord(resolution="Views are aligned")
        assert rec.resolution == "Views are aligned"
        assert rec.confidence_adjustment == 0.0
        assert rec.debate_rounds == 1
        assert rec.contradictions_identified == []

    def test_full_record(self):
        rec = DebateRecord(
            views_presented=["Technical: bullish 70%", "Options: bearish 60%"],
            contradictions_identified=["TA bullish vs OA bearish"],
            resolution="Options view preferred due to GEX data quality",
            confidence_adjustment=-0.15,
            debate_rounds=1,
        )
        assert rec.confidence_adjustment == -0.15
        assert len(rec.views_presented) == 2


class TestResearchNote:
    def _minimal(self, **kwargs) -> dict:
        return {
            "symbol": "NVDA",
            "consensus_bias": "bullish",
            "confidence": 0.65,
            **kwargs,
        }

    def test_valid_minimal(self):
        note = ResearchNote(**self._minimal())
        assert note.symbol == "NVDA"
        assert note.consensus_bias == "bullish"
        assert note.uncertainty_level == UncertaintyLevel.MODERATE
        assert note.debate is None
        assert note.total_tool_calls == 0

    def test_confidence_bounds(self):
        with pytest.raises(ValidationError):
            ResearchNote(**self._minimal(confidence=1.5))

    def test_with_views(self):
        ta = AnalystView(analyst_type="technical", bias="bullish", confidence=0.70)
        oa = AnalystView(analyst_type="options", bias="neutral", confidence=0.55)
        note = ResearchNote(
            **self._minimal(
                technical_view=ta,
                options_view=oa,
                uncertainty_level=UncertaintyLevel.MODERATE,
            )
        )
        assert note.technical_view is not None
        assert note.options_view is not None
        assert note.macro_view is None

    def test_with_debate(self):
        debate = DebateRecord(resolution="Resolved in favour of bullish", confidence_adjustment=-0.10)
        note = ResearchNote(**self._minimal(debate=debate))
        assert note.debate is not None
        assert note.debate.confidence_adjustment == -0.10

    def test_strategy_suggestions_as_dicts(self):
        note = ResearchNote(
            **self._minimal(
                strategy_suggestions=[
                    {"strategy_type": "long_stock", "conviction": 0.65, "avoid": False}
                ]
            )
        )
        assert len(note.strategy_suggestions) == 1
        assert note.strategy_suggestions[0]["strategy_type"] == "long_stock"

    def test_all_uncertainty_levels(self):
        for level in UncertaintyLevel:
            note = ResearchNote(**self._minimal(uncertainty_level=level))
            assert note.uncertainty_level == level

    def test_serialise_roundtrip(self):
        ta = AnalystView(analyst_type="technical", bias="bullish", confidence=0.70)
        note = ResearchNote(**self._minimal(technical_view=ta))
        data = note.model_dump()
        note2 = ResearchNote(**data)
        assert note2.consensus_bias == note.consensus_bias
        assert note2.technical_view is not None
