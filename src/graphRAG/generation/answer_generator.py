"""Orchestrate gate, context assembly, prompt building, LLM call, parsing, and validation."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Protocol

from graphRAG.generation.answer_validator import AnswerValidator
from graphRAG.generation.citation_parser import parse_citations
from graphRAG.generation.evidence_gate import EvidenceGate
from graphRAG.generation.llm_client import LLMClient, LLMUnavailable
from graphRAG.generation.models import Answer, AnswerStatus, GateDecision, StreamEvent, Usage
from graphRAG.generation.prompt_manager import PromptBundle, PromptManager
from graphRAG.retrieval.base import QuerySpec, RetrievalResult
from graphRAG.retrieval.evidence import LabeledContext


class ContextFn(Protocol):
    """e.g. lambda r: ContextBuilder().build_labeled(r, token_budget=3500)"""

    def __call__(self, result: RetrievalResult) -> LabeledContext: ...


class AnswerGenerator:
    def __init__(
        self,
        *,
        gate: EvidenceGate,
        prompts: PromptManager,
        llm: LLMClient,
        validator: AnswerValidator,
        build_context: ContextFn,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.gate = gate
        self.prompts = prompts
        self.llm = llm
        self.validator = validator
        self.build_context = build_context
        self._clock = clock

    def precheck(self, spec: QuerySpec) -> GateDecision | None:
        return self.gate.precheck(spec)

    def generate(self, result: RetrievalResult) -> Answer:
        t0 = self._clock()
        spec = result.query
        timings: dict[str, float] = {}

        t_gate = self._clock()
        decision = self.gate.decide(result)
        timings["gate_ms"] = self._ms(t_gate)

        if decision.action != "proceed" or decision.result is None:
            return self.answer_for_decision(spec, decision, timings, t0)

        t_ctx = self._clock()
        labeled = self.build_context(decision.result)
        timings["context_ms"] = self._ms(t_ctx)

        recheck = self.gate.recheck(labeled)
        if recheck is not None:
            return self.answer_for_decision(
                spec,
                recheck.model_copy(update={"warnings": decision.warnings}),
                timings,
                t0,
            )

        bundle = self.prompts.build_messages(spec, labeled, gaps=decision.gaps)

        t_llm = self._clock()
        try:
            completion = self.llm.complete(bundle.messages)
        except LLMUnavailable as exc:
            timings["llm_ms"] = self._ms(t_llm)
            timings["total_ms"] = self._ms(t0)
            return Answer(
                question=spec.raw_query,
                status="error",
                text="",
                gaps=decision.gaps,
                warnings=[*bundle.warnings, str(exc)],
                retrieval_warnings=decision.warnings,
                gate_reason=decision.reason,
                intent=spec.intent,
                route=spec.route,
                evidence=labeled.evidence,
                usage=exc.usage,
                timings_ms=timings,
                versions=self._versions(bundle, exc.usage),
            )
        timings["llm_ms"] = self._ms(t_llm)

        return self._finalize(
            spec=spec,
            decision=decision,
            labeled=labeled,
            bundle=bundle,
            raw_text=completion.text,
            usage=completion.usage,
            timings=timings,
            t0=t0,
        )

    def stream(self, result: RetrievalResult) -> Iterator[StreamEvent]:
        t0 = self._clock()
        spec = result.query
        timings: dict[str, float] = {}

        yield StreamEvent(type="status", text="checking_evidence")
        t_gate = self._clock()
        decision = self.gate.decide(result)
        timings["gate_ms"] = self._ms(t_gate)

        if decision.action != "proceed" or decision.result is None:
            answer = self.answer_for_decision(spec, decision, timings, t0)
            yield from self._terminal(answer)
            return

        t_ctx = self._clock()
        labeled = self.build_context(decision.result)
        timings["context_ms"] = self._ms(t_ctx)

        recheck = self.gate.recheck(labeled)
        if recheck is not None:
            answer = self.answer_for_decision(
                spec,
                recheck.model_copy(update={"warnings": decision.warnings}),
                timings,
                t0,
            )
            yield from self._terminal(answer)
            return

        bundle = self.prompts.build_messages(spec, labeled, gaps=decision.gaps)

        yield StreamEvent(type="status", text="generating")
        t_llm = self._clock()
        final_text = ""
        usage = Usage()
        stream_committed = False

        for event in self.llm.stream(bundle.messages):
            if event.type == "delta":
                stream_committed = True
                yield StreamEvent(type="delta", text=event.text)
            elif event.type == "error":
                timings["llm_ms"] = self._ms(t_llm)
                timings["total_ms"] = self._ms(t0)
                usage = event.usage or Usage()
                committed = event.committed or stream_committed
                status: AnswerStatus = "interrupted" if committed else "error"
                answer = Answer(
                    question=spec.raw_query,
                    status=status,
                    text=event.full_text,
                    gaps=decision.gaps,
                    warnings=[*bundle.warnings, event.error or "stream_error"],
                    retrieval_warnings=decision.warnings,
                    gate_reason=decision.reason,
                    intent=spec.intent,
                    route=spec.route,
                    evidence=labeled.evidence,
                    usage=usage,
                    timings_ms=timings,
                    versions=self._versions(bundle, usage),
                )
                yield StreamEvent(type="error", text=event.error, answer=answer)
                return
            elif event.type == "done":
                final_text = event.full_text
                usage = event.usage or Usage()

        timings["llm_ms"] = self._ms(t_llm)
        if not final_text.strip():
            timings["total_ms"] = self._ms(t0)
            answer = Answer(
                question=spec.raw_query,
                status="error",
                text="",
                gaps=decision.gaps,
                warnings=[*bundle.warnings, "empty_stream"],
                retrieval_warnings=decision.warnings,
                gate_reason=decision.reason,
                intent=spec.intent,
                route=spec.route,
                evidence=labeled.evidence,
                usage=usage,
                timings_ms=timings,
                versions=self._versions(bundle, usage),
            )
            yield StreamEvent(type="error", text="empty_stream", answer=answer)
            return
        answer = self._finalize(
            spec=spec,
            decision=decision,
            labeled=labeled,
            bundle=bundle,
            raw_text=final_text,
            usage=usage,
            timings=timings,
            t0=t0,
        )
        yield StreamEvent(type="citations", citations=answer.citations)
        yield StreamEvent(type="done", answer=answer)

    @staticmethod
    def _terminal(answer: Answer) -> Iterator[StreamEvent]:
        """Gate outcomes never reach the LLM; stream their text so delta-only clients still see it."""
        if answer.status == "error":
            yield StreamEvent(type="error", text=answer.warnings[0] if answer.warnings else "error", answer=answer)
            return
        if answer.text:
            yield StreamEvent(type="delta", text=answer.text)
        yield StreamEvent(type="done", answer=answer)

    def _finalize(
        self,
        *,
        spec: QuerySpec,
        decision: GateDecision,
        labeled: LabeledContext,
        bundle: PromptBundle,
        raw_text: str,
        usage: Usage,
        timings: dict[str, float],
        t0: float,
    ) -> Answer:
        t_val = self._clock()
        parsed = parse_citations(raw_text, labeled.evidence)
        report = self.validator.validate(parsed, labeled, spec)
        timings["validate_ms"] = self._ms(t_val)
        timings["total_ms"] = self._ms(t0)

        status: AnswerStatus = "partial" if (decision.gaps or report.unverified) else "answered"
        return Answer(
            question=spec.raw_query,
            status=status,
            text=parsed.text,
            citations=parsed.citations,
            gaps=decision.gaps,
            warnings=self._dedupe([*bundle.warnings, *report.warnings]),
            retrieval_warnings=decision.warnings,
            gate_reason=decision.reason,
            intent=spec.intent,
            route=spec.route,
            evidence=labeled.evidence,
            usage=usage,
            timings_ms=timings,
            versions=self._versions(bundle, usage),
        )

    def answer_for_decision(
        self,
        spec: QuerySpec,
        decision: GateDecision,
        timings: dict[str, float] | None = None,
        t0: float | None = None,
    ) -> Answer:
        timings = {} if timings is None else timings
        if t0 is not None:
            timings["total_ms"] = self._ms(t0)
        if decision.action == "abstain":
            text = self.prompts.render_abstain(spec, reason=decision.reason)
            status: AnswerStatus = "abstained"
            warnings: list[str] = []
        elif decision.action == "clarify":
            text = self.prompts.render_clarify(decision.missing)
            status = "needs_clarification"
            warnings = [f"missing:{slot}" for slot in decision.missing]
        else:
            text = ""
            status = "error"
            warnings = [f"gate:{decision.reason}"]

        return Answer(
            question=spec.raw_query,
            status=status,
            text=text,
            gaps=decision.gaps,
            warnings=warnings,
            retrieval_warnings=decision.warnings,
            gate_reason=decision.reason,
            intent=spec.intent,
            route=spec.route,
            timings_ms=timings,
            versions={"prompt_version": self.prompts.version, "prompt_hash": self.prompts.prompt_hash},
        )

    @staticmethod
    def _versions(bundle: PromptBundle, usage: Usage) -> dict[str, str]:
        versions = {
            "prompt_version": bundle.version,
            "prompt_hash": bundle.prompt_hash,
        }
        if usage.final_model:
            versions["model"] = usage.final_model
        return versions

    @staticmethod
    def _dedupe(items: list[str]) -> list[str]:
        return list(dict.fromkeys(item for item in items if item))

    def _ms(self, start: float) -> float:
        return (self._clock() - start) * 1000.0