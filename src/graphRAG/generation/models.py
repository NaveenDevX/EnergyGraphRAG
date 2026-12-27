"""Generation contracts: one Answer shape for the CLI, the API and the eval harness."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from graphRAG.retrieval.base import QueryIntent, QueryRoute, RetrievalResult
from graphRAG.retrieval.evidence import EvidenceMap

AnswerStatus = Literal[
    "answered", "partial", "abstained", "needs_clarification", "error", "interrupted"
]
GateAction = Literal["proceed", "abstain", "clarify", "error"]
GateReason = Literal[
    "ok", "no_relevant_evidence", "missing_company", "retrieval_failed", "empty_after_budget"
]


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str


class Attempt(BaseModel):
    """One provider call. Fallbacks and retries each produce an Attempt."""

    model: str
    outcome: Literal["ok", "error", "timeout", "interrupted"]
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    streamed: bool = False
    error: str | None = None


class Usage(BaseModel):
    attempts: list[Attempt] = Field(default_factory=list)

    @property
    def input_tokens(self) -> int:
        return sum(a.input_tokens for a in self.attempts)

    @property
    def output_tokens(self) -> int:
        return sum(a.output_tokens for a in self.attempts)

    @property
    def final_model(self) -> str | None:
        ok = [a.model for a in self.attempts if a.outcome == "ok"]
        return ok[-1] if ok else None


class Citation(BaseModel):
    """A validated label expanded into something a reader can follow."""

    model_config = ConfigDict(frozen=True)

    label: str
    kind: Literal["chunk", "path"]
    chunk_ids: tuple[str, ...] = ()         # the chunk itself, or a path's supporting chunks
    ticker: str | None = None
    fiscal_year: int | None = None
    item: str | None = None
    section_path: str | None = None
    source_url: str | None = None
    relation_text: str | None = None        # paths only
    quotes: tuple[str, ...] = ()            # paths only
    confidence: float | None = None         # paths only: weakest edge


class GateDecision(BaseModel):
    action: GateAction
    reason: GateReason
    result: RetrievalResult | None = None   # filtered evidence; set only when action == "proceed"
    gaps: list[str] = Field(default_factory=list)      # e.g. ["fiscal_year:2024"]
    missing: list[str] = Field(default_factory=list)   # clarify slots, e.g. ["company"]
    warnings: list[str] = Field(default_factory=list)  # retrieval warnings carried through
    stats: dict[str, int] = Field(default_factory=dict)


class Answer(BaseModel):
    question: str
    status: AnswerStatus
    text: str = ""
    citations: list[Citation] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)            # validator/citation warnings
    retrieval_warnings: list[str] = Field(default_factory=list)  # degraded retrievers etc.
    gate_reason: GateReason = "ok"
    intent: QueryIntent | None = None
    route: QueryRoute | None = None
    evidence: EvidenceMap | None = None   # stored so any answer can be replayed and audited
    usage: Usage = Field(default_factory=Usage)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    versions: dict[str, str] = Field(default_factory=dict)       # prompt_version, prompt_hash, model


class StreamEvent(BaseModel):
    """status -> delta* -> citations -> done, or error. After the first delta (the commit
    point) a provider failure ends in `error`; it is never retried or mixed into the stream."""

    type: Literal["status", "delta", "citations", "done", "error"]
    text: str | None = None
    citations: list[Citation] | None = None
    answer: Answer | None = None