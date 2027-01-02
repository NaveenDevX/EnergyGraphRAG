import pytest

from graphRAG.generation.answer_generator import AnswerGenerator
from graphRAG.generation.answer_validator import AnswerValidator
from graphRAG.generation.evidence_gate import EvidenceGate, GateConfig
from graphRAG.generation.llm_client import (
    LLMClient, LLMClientConfig, PermanentLLMError, TransientLLMError,
)
from graphRAG.generation.prompt_manager import PromptManager
from graphRAG.generation.providers.fake import FakeProvider, Step
from graphRAG.retrieval.context_builder import ContextBuilder

GOOD = "COP operates in the Permian Basin as described in the passage [E1]."


def make_gen(prompt_root, *providers, gate=None, budget=3500, llm=None):
    cb = ContextBuilder()
    client = llm or LLMClient(list(providers), LLMClientConfig(),
                              sleep=lambda s: None, jitter=lambda d: d)
    return AnswerGenerator(
        gate=gate or EvidenceGate(), prompts=PromptManager(prompt_root, "v1"), llm=client,
        validator=AnswerValidator(),
        build_context=lambda r: cb.build_labeled(r, token_budget=budget),
    )


def sent_prompt(provider) -> str:
    return provider.requests[0][0][1].content


# ------------------------------------------------------------------ generate()
def test_happy_path(prompt_root, make_result, make_chunk):
    p = FakeProvider("m1", [GOOD])
    r = make_result(chunks=[make_chunk(1)])
    a = make_gen(prompt_root, p).generate(r)
    assert (a.status, a.text, a.warnings, a.gaps) == ("answered", GOOD, [], [])
    assert [c.label for c in a.citations] == ["E1"] and a.citations[0].ticker == "COP"
    assert a.evidence is not None and "E1" in a.evidence.chunks
    assert (a.intent, a.route, a.gate_reason) == ("lookup", "BOTH", "ok")
    assert a.versions["model"] == "m1" and a.versions["prompt_version"] == "v1" and a.versions["prompt_hash"]
    assert {"gate_ms", "context_ms", "llm_ms", "validate_ms", "total_ms"} <= set(a.timings_ms)
    assert a.usage.final_model == "m1" and p.calls == 1


def test_chunk_and_path_cited_together_expand_to_both_kinds(prompt_root, make_result, make_chunk, make_path):
    p = FakeProvider("m1", ["ConocoPhillips operates in Basin 1 as described in the filing [E1, P1]."])
    a = make_gen(prompt_root, p).generate(make_result(chunks=[make_chunk(1)], paths=[make_path(1)]))
    assert a.text.endswith("[E1][P1].") and a.status == "answered" and a.warnings == []
    chunk_c, path_c = a.citations
    assert (chunk_c.kind, chunk_c.ticker, chunk_c.fiscal_year) == ("chunk", "COP", 2025)
    assert path_c.kind == "path" and path_c.relation_text == "ConocoPhillips -[OPERATES_IN]-> Basin 1"
    assert path_c.quotes and path_c.chunk_ids == ("c1",) and path_c.confidence == 0.9
    assert "[P1] ConocoPhillips -[OPERATES_IN]-> Basin 1" in sent_prompt(p)


def test_prompt_contains_labeled_evidence_and_no_raw_ids(prompt_root, make_result, make_chunk):
    p = FakeProvider("m1", [GOOD])
    c = make_chunk(1, text="The Permian Basin is a core asset.")
    make_gen(prompt_root, p).generate(make_result(chunks=[c]))
    user = sent_prompt(p)
    assert "[E1] (COP, FY2025, Item 1A, Risk Factors)" in user and "The Permian Basin is a core asset." in user
    assert c.chunk_id not in user and "Which basins does COP operate in?" in user


def test_intent_selects_task_template(prompt_root, make_result, make_chunk):
    p = FakeProvider("m1", [GOOD])
    make_gen(prompt_root, p).generate(make_result(chunks=[make_chunk(1)], intent="comparison"))
    assert "Compare the items the question asks about" in sent_prompt(p)


def test_gap_gives_partial_status_and_reaches_the_prompt(prompt_root, make_result, make_chunk):
    p = FakeProvider("m1", [GOOD])
    r = make_result(chunks=[make_chunk(1, fiscal_year=2025)], years=(2024, 2025), intent="lookup")
    a = make_gen(prompt_root, p).generate(r)
    assert a.status == "partial" and a.gaps == ["fiscal_year:2024"]
    assert "No evidence was retrieved for fiscal year 2024." in sent_prompt(p)


def test_gate_filtering_is_applied_before_the_prompt_is_built(prompt_root, make_result, make_chunk):
    p = FakeProvider("m1", [GOOD])
    weak = make_chunk(1, text="WEAK-MARKER text", vector_score=0.4)
    strong = make_chunk(2, text="STRONG-MARKER text", vector_score=0.9)
    gen = make_gen(prompt_root, p, gate=EvidenceGate(GateConfig(min_vector_similarity=0.7)))
    gen.generate(make_result(chunks=[weak, strong]))
    assert "STRONG-MARKER" in sent_prompt(p) and "WEAK-MARKER" not in sent_prompt(p)


def test_abstain_makes_no_llm_call(prompt_root, make_result):
    p = FakeProvider("m1", [GOOD])
    a = make_gen(prompt_root, p).generate(make_result())
    assert a.status == "abstained" and "couldn't find" in a.text and p.calls == 0
    assert a.gate_reason == "no_relevant_evidence" and a.evidence is None and a.citations == []


def test_clarify_makes_no_llm_call(prompt_root, make_result, make_chunk):
    p = FakeProvider("m1", [GOOD])
    r = make_result(chunks=[make_chunk(1)], intent="comparison", tickers=())
    a = make_gen(prompt_root, p).generate(r)
    assert a.status == "needs_clarification" and "which company" in a.text and p.calls == 0
    assert "missing:company" in a.warnings


def test_retrieval_failure_is_an_error_without_llm_call(prompt_root, make_result):
    p = FakeProvider("m1", [GOOD])
    a = make_gen(prompt_root, p).generate(make_result(warnings=["vector:error"]))
    assert a.status == "error" and a.gate_reason == "retrieval_failed" and p.calls == 0
    assert a.retrieval_warnings == ["vector:error"] and a.warnings == ["gate:retrieval_failed"]


def test_budget_too_small_abstains_and_keeps_retrieval_warnings(prompt_root, make_result, make_chunk):
    p = FakeProvider("m1", [GOOD])
    r = make_result(chunks=[make_chunk(1)], warnings=["graph:error"])
    a = make_gen(prompt_root, p, budget=5).generate(r)
    assert a.status == "abstained" and a.gate_reason == "empty_after_budget" and p.calls == 0
    assert a.retrieval_warnings == ["graph:error"]


def test_llm_unavailable_becomes_error_answer_with_attempts(prompt_root, make_result, make_chunk):
    p = FakeProvider("m1", [PermanentLLMError("blocked")])
    a = make_gen(prompt_root, p).generate(make_result(chunks=[make_chunk(1)]))
    assert a.status == "error" and a.text == "" and a.evidence is not None
    assert [x.outcome for x in a.usage.attempts] == ["error"] and "all models failed" in a.warnings[0]


def test_fallback_model_is_recorded_in_versions(prompt_root, make_result, make_chunk):
    big = FakeProvider("big", [TransientLLMError("x")] * 3)
    small = FakeProvider("small", [GOOD])
    a = make_gen(prompt_root, big, small).generate(make_result(chunks=[make_chunk(1)]))
    assert a.status == "answered" and a.versions["model"] == "small" and len(a.usage.attempts) == 4


def test_invalid_labels_are_stripped_and_warned(prompt_root, make_result, make_chunk):
    p = FakeProvider("m1", ["COP operates in the Permian Basin as described [E1][E99]."])
    a = make_gen(prompt_root, p).generate(make_result(chunks=[make_chunk(1)]))
    assert "[E99]" not in a.text and "invalid_labels:E99" in a.warnings and a.status == "answered"


def test_answer_without_citations_is_flagged(prompt_root, make_result, make_chunk):
    p = FakeProvider("m1", ["COP operates in the Permian Basin and has done so for years."])
    a = make_gen(prompt_root, p).generate(make_result(chunks=[make_chunk(1)]))
    assert "no_citations" in a.warnings and a.citations == []
    assert a.status == "partial"     # current behavior: unverified answers share the "partial" status


def test_degraded_retrieval_is_reported_but_still_answers(prompt_root, make_result, make_chunk):
    p = FakeProvider("m1", [GOOD])
    a = make_gen(prompt_root, p).generate(make_result(chunks=[make_chunk(1)], warnings=["graph:error"]))
    assert a.status == "answered" and a.retrieval_warnings == ["graph:error"]


def test_precheck_decision_can_be_turned_into_an_answer(prompt_root, make_result):
    gen = make_gen(prompt_root, FakeProvider("m1", [GOOD]))
    spec = make_result(intent="comparison", tickers=()).query
    decision = gen.precheck(spec)
    a = gen.answer_for_decision(spec, decision)
    assert a.status == "needs_clarification" and "which company" in a.text


# ------------------------------------------------------------------ stream()
def kinds(events):
    return [e.type for e in events]


def test_stream_happy_path(prompt_root, make_result, make_chunk):
    p = FakeProvider("m1", [GOOD + " [E99]"], chunk_size=10)
    events = list(make_gen(prompt_root, p).stream(make_result(chunks=[make_chunk(1)])))
    assert kinds(events)[:2] == ["status", "status"] and kinds(events)[-2:] == ["citations", "done"]
    streamed = "".join(e.text for e in events if e.type == "delta")
    assert "[E99]" in streamed                                  # raw text streams as written...
    final = events[-1].answer
    assert "[E99]" not in final.text and "invalid_labels:E99" in final.warnings   # ...the final answer is clean
    assert events[-2].citations == final.citations and final.status == "answered"


def test_stream_abstain_delivers_its_text_as_a_delta(prompt_root, make_result):
    p = FakeProvider("m1", [GOOD])
    events = list(make_gen(prompt_root, p).stream(make_result()))
    done = events[-1].answer
    assert events[-1].type == "done" and done.status == "abstained" and p.calls == 0
    assert "".join(e.text for e in events if e.type == "delta") == done.text


def test_stream_clarify_delivers_its_text_as_a_delta(prompt_root, make_result, make_chunk):
    r = make_result(chunks=[make_chunk(1)], intent="comparison", tickers=())
    events = list(make_gen(prompt_root, FakeProvider("m1", [GOOD])).stream(r))
    assert events[-1].answer.status == "needs_clarification"
    assert "which company" in "".join(e.text for e in events if e.type == "delta")


def test_stream_gate_error_ends_with_an_error_event(prompt_root, make_result):
    events = list(make_gen(prompt_root, FakeProvider("m1", [GOOD])).stream(make_result(warnings=["graph:error"])))
    assert events[-1].type == "error" and events[-1].answer.status == "error"


def test_stream_failure_after_commit_is_interrupted(prompt_root, make_result, make_chunk):
    text = "COP operates in the Permian Basin as described in the passage [E1]."
    p = FakeProvider("big", [Step(text=text, error=TransientLLMError("drop"), fail_after_chars=24)])
    backup = FakeProvider("small", [GOOD])
    events = list(make_gen(prompt_root, p, backup).stream(make_result(chunks=[make_chunk(1)])))
    last = events[-1]
    assert last.type == "error" and last.answer.status == "interrupted" and "citations" not in kinds(events)
    assert last.answer.text == text[:24] == "".join(e.text for e in events if e.type == "delta")
    assert backup.calls == 0 and last.answer.citations == []


def test_stream_total_failure_before_output_is_an_error(prompt_root, make_result, make_chunk):
    p = FakeProvider("m1", [PermanentLLMError("blocked")])
    events = list(make_gen(prompt_root, p).stream(make_result(chunks=[make_chunk(1)])))
    assert events[-1].type == "error" and events[-1].answer.status == "error"
    assert "delta" not in kinds(events)


def test_stream_that_yields_nothing_is_an_error_not_an_empty_answer(prompt_root, make_result, make_chunk):
    class Silent:
        def stream(self, messages):
            return iter(())

    events = list(make_gen(prompt_root, llm=Silent()).stream(make_result(chunks=[make_chunk(1)])))
    assert events[-1].type == "error" and events[-1].answer.status == "error"
    assert "empty_stream" in events[-1].answer.warnings