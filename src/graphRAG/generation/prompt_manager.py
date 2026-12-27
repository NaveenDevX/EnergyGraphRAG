"""Load versioned prompt files and assemble messages. Prompts live in files, not code."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from string import Template

from pydantic import BaseModel, Field

from graphRAG.generation.models import GateReason, Message
from graphRAG.retrieval.base import QuerySpec
from graphRAG.retrieval.evidence import LabeledContext

REQUIRED_FILES = (
    "system.txt", "task_lookup.txt", "task_relational.txt", "task_comparison.txt",
    "task_summary.txt", "abstain.txt", "clarify.txt",
)

# Contract 1: every retrieval intent maps to a template. A test asserts full coverage of QueryIntent.
INTENT_TEMPLATE: dict[str, str] = {
    "lookup": "task_lookup.txt",
    "semantic": "task_lookup.txt",
    "relational": "task_relational.txt",
    "comparison": "task_comparison.txt",
    "summary": "task_summary.txt",
}
_FALLBACK_TEMPLATE = "task_lookup.txt"

_ABSTAIN_DETAIL: dict[str, str] = {
    "no_relevant_evidence": "The search did not return anything relevant enough to answer from, so I won't guess.",
    "empty_after_budget": "The relevant passages could not be fit into the context for this question.",
}
_MISSING: dict[str, tuple[str, str]] = {
    "company": (
        "which company (or companies) you mean",
        "Without one, evidence from different companies would be mixed, which can make a comparison misleading.",
    ),
}

_DELIMITER_TAGS = re.compile(r"<(\s*/?\s*)(evidence|question|task|known_gaps|filters)\b", re.IGNORECASE)


def _defang(text: str) -> str:
    """Stop evidence or question text from closing or opening our delimiter tags."""
    return _DELIMITER_TAGS.sub(r"‹\1\2", text)


def _gap_text(gap: str) -> str:
    kind, _, value = gap.partition(":")
    if kind == "fiscal_year":
        return f"No evidence was retrieved for fiscal year {value}."
    if kind == "ticker":
        return f"No evidence was retrieved for company {value}."
    return gap


def scope_text(spec: QuerySpec) -> str:
    bits = []
    if spec.tickers:
        bits.append(", ".join(spec.tickers))
    if spec.fiscal_years:
        bits.append("fiscal year " + ", ".join(str(y) for y in spec.fiscal_years))
    if spec.item:
        bits.append(f"Item {spec.item}")
    return "; ".join(bits) or "all indexed filings"


class PromptBundle(BaseModel):
    messages: list[Message]
    intent_used: str
    template: str
    version: str
    prompt_hash: str
    warnings: list[str] = Field(default_factory=list)


class PromptManager:
    def __init__(self, root: str | Path, version: str = "v1") -> None:
        self.version = version
        directory = Path(root) / version
        missing = [name for name in REQUIRED_FILES if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Prompt files missing in {directory}: {', '.join(missing)}")
        self._text = {name: (directory / name).read_text(encoding="utf-8-sig").strip() for name in REQUIRED_FILES}
        digest = hashlib.sha256()
        for name in sorted(self._text):
            digest.update(name.encode())
            digest.update(self._text[name].encode())
        self.prompt_hash = digest.hexdigest()[:12]  # stamped on every answer

    def build_messages(
        self, spec: QuerySpec, labeled: LabeledContext, gaps: list[str] | tuple[str, ...] = ()
    ) -> PromptBundle:
        warnings: list[str] = []
        template = INTENT_TEMPLATE.get(spec.intent)
        if template is None:
            warnings.append(f"unknown_intent:{spec.intent}")
            template = _FALLBACK_TEMPLATE

        sections = [f"<task>\n{self._text[template]}\n</task>"]
        filters = []
        if spec.tickers:
            filters.append("Company: " + ", ".join(spec.tickers))
        if spec.fiscal_years:
            filters.append("Fiscal years: " + ", ".join(str(y) for y in spec.fiscal_years))
        if spec.item:
            filters.append(f"10-K item: {spec.item}")
        if filters:
            sections.append("<filters>\nRequested by the user:\n" + "\n".join(filters) + "\n</filters>")
        if gaps:
            sections.append("<known_gaps>\n" + "\n".join(_gap_text(g) for g in gaps) + "\n</known_gaps>")
        sections.append(f"<evidence>\n{_defang(labeled.text)}\n</evidence>")
        sections.append(f"<question>\n{_defang(spec.raw_query)}\n</question>")

        return PromptBundle(
            messages=[
                Message(role="system", content=self._text["system.txt"]),
                Message(role="user", content="\n\n".join(sections)),
            ],
            intent_used=spec.intent if spec.intent in INTENT_TEMPLATE else "lookup",
            template=template,
            version=self.version,
            prompt_hash=self.prompt_hash,
            warnings=warnings,
        )

    # --- fixed-wording responses that never reach the LLM ---
    def render_abstain(self, spec: QuerySpec, reason: GateReason = "no_relevant_evidence") -> str:
        detail = _ABSTAIN_DETAIL.get(reason, _ABSTAIN_DETAIL["no_relevant_evidence"])
        return Template(self._text["abstain.txt"]).substitute(scope=scope_text(spec), detail=detail)

    def render_clarify(self, missing: list[str]) -> str:
        slots = [m for m in missing if m in _MISSING] or ["company"]
        what = " and ".join(_MISSING[s][0] for s in slots)
        why = " ".join(_MISSING[s][1] for s in slots)
        return Template(self._text["clarify.txt"]).substitute(missing_text=what, why=why)