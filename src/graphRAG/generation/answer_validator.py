"""Cheap post-checks on a parsed answer. They produce warnings, never rewrite the answer.

Catches: no citations, invalid labels, uncited factual sentences, and numbers / years / tickers
that appear in the answer but nowhere in the evidence the model was shown."""

from __future__ import annotations

import re
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation

from pydantic import BaseModel, Field

from graphRAG.generation.citation_parser import MARKER, ParsedAnswer
from graphRAG.retrieval.base import QuerySpec
from graphRAG.retrieval.evidence import LabeledContext

_MARKER_ANY = re.compile(r"\[[EP]\d+\]")
_NUM = re.compile(r"(?<![\w.])\$?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)%?")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_TICKER = re.compile(r"\b[A-Z]{1,5}\b")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[\"(])|\n+")
_LIST_PREFIX = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")

_DEFAULT_ABSTAIN = (
    "does not contain", "do not contain", "no evidence", "not found in", "insufficient",
    "cannot be determined", "not specified", "not mentioned", "does not say", "does not state",
    "there is no", "no information", "not provided", "unable to find", "could not find",
)


class ValidatorConfig(BaseModel):
    min_checked_value: float = 10.0   # whole numbers <= this are never flagged ("three basins")
    min_sentence_words: int = 5       # shorter lines (headings, labels) are not treated as claims
    max_reported: int = 5
    abstain_phrases: tuple[str, ...] = _DEFAULT_ABSTAIN
    known_tickers: frozenset[str] = frozenset()

    @classmethod
    def from_settings(cls, settings: Mapping) -> ValidatorConfig:
        raw = dict(settings.get("generation", {}).get("validator", {}))
        tickers = {str(c["ticker"]).upper() for c in settings.get("universe", []) if c.get("ticker")}
        raw.setdefault("known_tickers", tickers)
        return cls(**raw)


class ValidationReport(BaseModel):
    warnings: list[str] = Field(default_factory=list)   # machine-readable codes
    unverified: bool = False                            # factual claims but zero valid citations
    uncited_sentences: list[str] = Field(default_factory=list)
    stats: dict[str, float] = Field(default_factory=dict)


def _numbers(text: str) -> dict[Decimal, str]:
    """Numeric value -> first token seen. Plain 4-digit years are handled by _YEAR instead."""
    found: dict[Decimal, str] = {}
    for m in _NUM.finditer(text):
        token = m.group(1)
        plain = token.replace(",", "")
        if "," not in token and "." not in token and _YEAR.fullmatch(plain):
            continue
        try:
            found.setdefault(Decimal(plain), token)
        except InvalidOperation:
            continue
    return found


class AnswerValidator:
    def __init__(self, config: ValidatorConfig | None = None) -> None:
        self.config = config or ValidatorConfig()

    def validate(self, parsed: ParsedAnswer, labeled: LabeledContext, spec: QuerySpec) -> ValidationReport:
        cfg = self.config
        warnings: list[str] = []

        sentences = self._factual_sentences(parsed.text)
        uncited = [s for s in sentences if not MARKER.search(s)]
        unverified = parsed.mention_count == 0 and bool(sentences)
        if unverified:
            warnings.append("no_citations")
        if parsed.invalid_labels:
            warnings.append("invalid_labels:" + ",".join(parsed.invalid_labels))
        if uncited and not unverified:
            warnings.append(f"uncited_sentences:{len(uncited)}")

        ground = " ".join([
            _MARKER_ANY.sub(" ", labeled.text), spec.raw_query,
            " ".join(spec.tickers), " ".join(str(y) for y in spec.fiscal_years),
        ])
        answer = _MARKER_ANY.sub(" ", parsed.text)

        evidence_values = set(_numbers(ground))
        bad_numbers = [
            token for value, token in _numbers(answer).items()
            if not (value == value.to_integral_value() and value <= Decimal(str(cfg.min_checked_value)))
            and value not in evidence_values
        ]
        evidence_years = {int(y) for y in _YEAR.findall(ground)}
        bad_years = [y for y in dict.fromkeys(_YEAR.findall(answer)) if int(y) not in evidence_years]
        known = cfg.known_tickers
        bad_tickers = [
            t for t in dict.fromkeys(_TICKER.findall(answer))
            if t in known and t not in set(_TICKER.findall(ground))
        ]
        for code, items in (("unsupported_number", bad_numbers), ("unsupported_year", bad_years),
                            ("unsupported_ticker", bad_tickers)):
            warnings += [f"{code}:{item}" for item in items[: cfg.max_reported]]

        cited_n = len(sentences) - len(uncited)
        return ValidationReport(
            warnings=warnings,
            unverified=unverified,
            uncited_sentences=[s[:160] for s in uncited[: cfg.max_reported]],
            stats={
                "factual_sentences": float(len(sentences)),
                "cited_sentences": float(cited_n),
                "citation_coverage": cited_n / len(sentences) if sentences else 1.0,
            },
        )

    def _factual_sentences(self, text: str) -> list[str]:
        cfg = self.config
        # "claim. [E1]" -> "claim [E1]." so a citation placed after the period still counts
        normalized = re.sub(r"([.!?])\s*((?:\[[EP]\d+\])+)", r" \2\1", text)
        out: list[str] = []
        for part in _SENTENCE_SPLIT.split(normalized):
            s = _LIST_PREFIX.sub("", part).strip().strip("*_# ")
            if not s or s.endswith(":"):
                continue
            if len(_MARKER_ANY.sub("", s).split()) < cfg.min_sentence_words:
                continue
            low = s.lower()
            if any(p in low for p in cfg.abstain_phrases):
                continue
            out.append(s)
        return out