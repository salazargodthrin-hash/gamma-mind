"""Tests for disclaimer and wording controls."""

from __future__ import annotations

from gamma_mind.agent.views import DebateRecord, ResearchNote
from gamma_mind.compliance import RESEARCH_DISCLAIMER, STRATEGY_DISCLAIMER, neutralize_marketing_language
from gamma_mind.schemas import StrategyProposal, StrategyType


class TestComplianceHelpers:
    def test_research_disclaimer_mentions_non_recommendation(self):
        text = RESEARCH_DISCLAIMER.lower()
        assert "not personalized investment" in text
        assert "not a recommendation or solicitation" in text

    def test_strategy_disclaimer_mentions_licensed_adviser(self):
        text = STRATEGY_DISCLAIMER.lower()
        assert "licensed financial adviser" in text
        assert "not personalized investment advice" in text

    def test_neutralize_marketing_language_replaces_promotional_terms(self):
        cleaned = neutralize_marketing_language("Strong buy. Buy now. Guaranteed upside.")
        assert "strong buy" not in cleaned.lower()
        assert "buy now" not in cleaned.lower()
        assert "guaranteed" not in cleaned.lower()


class TestModelSanitizers:
    def test_research_note_sets_default_disclaimers(self):
        note = ResearchNote(symbol="NVDA", consensus_bias="bullish", confidence=0.6)
        assert note.disclaimer == RESEARCH_DISCLAIMER
        assert note.strategy_disclaimer == STRATEGY_DISCLAIMER

    def test_analyst_view_and_debate_text_are_sanitized(self):
        note = ResearchNote(
            symbol="NVDA",
            consensus_bias="bullish",
            confidence=0.6,
            technical_view={
                "analyst_type": "technical",
                "bias": "bullish",
                "confidence": 0.7,
                "headline": "Strong buy setup",
                "key_findings": ["Buy now"],
            },
            debate=DebateRecord(
                resolution="Guaranteed upside from the options view",
                contradictions_identified=["Strong buy disagreement"],
            ),
        )
        assert "strong buy" not in note.technical_view.headline.lower()
        assert "buy now" not in note.technical_view.key_findings[0].lower()
        assert "guaranteed" not in note.debate.resolution.lower()
        assert "strong buy" not in note.debate.contradictions_identified[0].lower()

    def test_research_note_sanitizes_narrative_and_summary(self):
        note = ResearchNote(
            symbol="NVDA",
            consensus_bias="bullish",
            confidence=0.6,
            synthesis_narrative="Strong buy. Buy now.",
            executive_summary=["Guaranteed upside"],
        )
        assert "strong buy" not in note.synthesis_narrative.lower()
        assert "buy now" not in note.synthesis_narrative.lower()
        assert "guaranteed" not in note.executive_summary[0].lower()

    def test_research_note_sanitizes_strategy_suggestions(self):
        note = ResearchNote(
            symbol="NVDA",
            consensus_bias="bullish",
            confidence=0.6,
            strategy_suggestions=[{"strategy_type": "bull_call_spread", "rationale": "Buy now. Strong buy."}],
        )
        assert "buy now" not in note.strategy_suggestions[0]["rationale"].lower()
        assert note.strategy_suggestions[0]["disclaimer"] == STRATEGY_DISCLAIMER

    def test_strategy_proposal_sanitizes_rationale(self):
        proposal = StrategyProposal(
            strategy_type=StrategyType.BULL_CALL_SPREAD,
            rationale="Buy 100C / Sell 110C. Strong buy.",
        )
        assert "strong buy" not in proposal.rationale.lower()
        assert "illustrative" in proposal.rationale.lower() or "long" in proposal.rationale.lower()
        assert proposal.disclaimer == STRATEGY_DISCLAIMER
