"""Compliance helpers for public-facing research output.

These helpers keep user-facing text in an impersonal research style:
they attach mandatory disclaimers and strip overtly promotional or
instructional phrasing from generated output.
"""

from __future__ import annotations

import re

RESEARCH_DISCLAIMER = (
    "NOT FINANCIAL ADVICE. Educational and research use only. This output is "
    "impersonal market commentary. It does not constitute financial advice, is not "
    "personalized investment, legal, or tax advice, and is not a recommendation or "
    "solicitation to buy, sell, or hold any security. Review the analysis independently "
    "and consult a licensed financial adviser before acting. Trading and investing involve "
    "risk of loss, including possible loss of principal."
)

STRATEGY_DISCLAIMER = (
    "NOT FINANCIAL ADVICE. Educational and research use only. These strategy illustrations "
    "are impersonal and for further research only; they are not personalized investment "
    "advice and not a recommendation or solicitation to buy, sell, or hold any security or "
    "option. Review independently and consult a licensed financial adviser before acting. "
    "Options and equities involve substantial risk of loss."
)

_PROMOTIONAL_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bstrong buy\b", re.IGNORECASE), "bullish research view"),
    (re.compile(r"\bstrong sell\b", re.IGNORECASE), "bearish research view"),
    (re.compile(r"\bbuy now\b", re.IGNORECASE), "supports a bullish thesis"),
    (re.compile(r"\bsell now\b", re.IGNORECASE), "supports a bearish thesis"),
    (re.compile(r"\bmust buy\b", re.IGNORECASE), "fits the bullish setup"),
    (re.compile(r"\bmust sell\b", re.IGNORECASE), "fits the bearish setup"),
    (re.compile(r"\bguaranteed\b", re.IGNORECASE), "subject to market risk"),
    (re.compile(r"\bsurefire\b", re.IGNORECASE), "high-conviction"),
    (re.compile(r"\bcan(?:no)?t miss\b", re.IGNORECASE), "worth further review"),
    (re.compile(r"\bno-brainer\b", re.IGNORECASE), "illustrative setup"),
    (re.compile(r"\bsafe bet\b", re.IGNORECASE), "lower-risk setup"),
    (re.compile(r"\bback up the truck\b", re.IGNORECASE), "raise conviction only after independent review"),
    (re.compile(r"\btop pick\b", re.IGNORECASE), "higher-conviction setup"),
    (re.compile(r"\bbest idea\b", re.IGNORECASE), "preferred setup"),
    (re.compile(r"\bprimary recommendation\b", re.IGNORECASE), "focus setup"),
    (re.compile(r"\brecommended position size\b", re.IGNORECASE), "illustrative risk budget"),
)

_IMPERATIVE_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\bBuy\s+\$?([0-9]+(?:\.[0-9]+)?)C\s*/\s*Sell\s+\$?([0-9]+(?:\.[0-9]+)?)C\b",
            re.IGNORECASE,
        ),
        r"Illustrative call spread structure: long \1C / short \2C",
    ),
    (
        re.compile(
            r"\bBuy\s+\$?([0-9]+(?:\.[0-9]+)?)P\s*/\s*Sell\s+\$?([0-9]+(?:\.[0-9]+)?)P\b",
            re.IGNORECASE,
        ),
        r"Illustrative put spread structure: long \1P / short \2P",
    ),
    (
        re.compile(r"(^|[.!?:;\n]\s*)Buy\b", re.IGNORECASE),
        r"\1Illustrative long",
    ),
    (
        re.compile(r"(^|[.!?:;\n]\s*)Sell\b", re.IGNORECASE),
        r"\1Illustrative short",
    ),
)


def neutralize_marketing_language(text: str) -> str:
    """Return text with promotional or executable phrasing softened."""
    cleaned = text.strip()
    for pattern, replacement in _PROMOTIONAL_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)
    for pattern, replacement in _IMPERATIVE_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def markdown_disclaimer(disclaimer: str, *, title: str = "DISCLAIMER") -> str:
    """Render a disclaimer as a Markdown blockquote."""
    return f"> **{title}**: {disclaimer}"
