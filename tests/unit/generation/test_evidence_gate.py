from graphRAG.generation.evidence_gate import EvidenceGate, GateConfig
from graphRAG.retrieval.evidence import EvidenceMap, LabeledContext


def test_empty_without_errors_abstains(make_result):
    d = EvidenceGate().decide(make_result())
    assert (d.action, d.reason) == ("abstain", "no_relevant_evidence") and d.result is None


def test_empty_with_retriever_error_is_error_not_abstain(make_result):
    d = EvidenceGate().decide(make_result(warnings=["vector:error"]))
    assert (d.action, d.reason) == ("error", "retrieval_failed")


def test_low_similarity_chunks_dropped_and_all_dropped_abstains(make_result, make_chunk):
    gate = EvidenceGate(GateConfig(min_vector_similarity=0.7))
    d = gate.decide(make_result(chunks=[make_chunk(1, vector_score=0.55), make_chunk(2, vector_score=0.6)]))
    assert d.action == "abstain" and d.stats["chunks_in"] == 2 and d.stats["chunks_kept"] == 0
    d = gate.decide(make_result(chunks=[make_chunk(1, vector_score=0.55), make_chunk(2, vector_score=0.9)]))
    assert d.action == "proceed" and [c.chunk_id for c in d.result.chunks] == [make_chunk(2).chunk_id]


def test_graph_sourced_chunk_kept_without_similarity(make_result, make_chunk):
    gate = EvidenceGate(GateConfig(min_vector_similarity=0.9))
    c = make_chunk(1, vector_score=None, sources=["graph"])
    assert gate.decide(make_result(chunks=[c])).action == "proceed"


def test_chunk_found_by_both_is_kept_via_graph_even_if_similarity_low(make_result, make_chunk):
    gate = EvidenceGate(GateConfig(min_vector_similarity=0.9))
    c = make_chunk(1, vector_score=0.5, sources=["vector", "graph"])
    assert gate.decide(make_result(chunks=[c])).action == "proceed"


def test_low_confidence_and_ungrounded_paths_dropped(make_result, make_path):
    gate = EvidenceGate(GateConfig(min_path_confidence=0.6))
    weak = make_path(1, conf=0.4)
    ungrounded = make_path(2, evidence=(), chunk_ids=())
    good = make_path(3, conf=0.8)
    d = gate.decide(make_result(paths=[weak, ungrounded, good]))
    assert d.action == "proceed" and len(d.result.paths) == 1 and d.stats["paths_in"] == 3


def test_only_bad_paths_abstains(make_result, make_path):
    d = EvidenceGate(GateConfig(min_path_confidence=0.9)).decide(make_result(paths=[make_path(1, conf=0.3)]))
    assert d.action == "abstain"


def test_comparison_without_company_asks_to_clarify(make_result, make_chunk):
    r = make_result(chunks=[make_chunk(1)], intent="comparison", tickers=(), years=(2024, 2025))
    d = EvidenceGate().decide(r)
    assert (d.action, d.reason, d.missing) == ("clarify", "missing_company", ["company"])


def test_comparison_with_company_proceeds(make_result, make_chunk):
    r = make_result(chunks=[make_chunk(1)], intent="comparison", tickers=("COP",))
    assert EvidenceGate().decide(r).action == "proceed"


def test_clarify_rule_is_configurable_and_lookup_never_clarifies(make_result, make_chunk):
    r = make_result(chunks=[make_chunk(1)], intent="comparison", tickers=())
    assert EvidenceGate(GateConfig(clarify_intents=())).decide(r).action == "proceed"
    r = make_result(chunks=[make_chunk(1)], intent="lookup", tickers=())
    assert EvidenceGate().decide(r).action == "proceed"


def test_precheck_runs_on_spec_alone(make_result):
    r = make_result(intent="comparison", tickers=())
    assert EvidenceGate().precheck(r.query).action == "clarify"
    assert EvidenceGate().precheck(make_result(intent="lookup").query) is None


def test_missing_year_becomes_gap_not_failure(make_result, make_chunk):
    r = make_result(chunks=[make_chunk(1, fiscal_year=2025)], intent="comparison", years=(2024, 2025))
    d = EvidenceGate().decide(r)
    assert d.action == "proceed" and d.gaps == ["fiscal_year:2024"]


def test_missing_ticker_becomes_gap(make_result, make_chunk):
    r = make_result(chunks=[make_chunk(1, ticker="COP")], intent="comparison", tickers=("COP", "XOM"))
    assert EvidenceGate().decide(r).gaps == ["ticker:XOM"]


def test_no_gap_when_chunks_carry_no_year(make_result, make_chunk, make_path):
    r = make_result(chunks=[make_chunk(1, fiscal_year=None)], paths=[make_path()], years=(2024,))
    assert EvidenceGate().decide(r).gaps == []


def test_partial_failure_proceeds_and_carries_warning(make_result, make_chunk):
    d = EvidenceGate().decide(make_result(chunks=[make_chunk(1)], warnings=["graph:error"]))
    assert d.action == "proceed" and "graph:error" in d.warnings


def test_decide_does_not_mutate_input(make_result, make_chunk):
    gate = EvidenceGate(GateConfig(min_vector_similarity=0.7))
    r = make_result(chunks=[make_chunk(1, vector_score=0.1), make_chunk(2, vector_score=0.9)])
    gate.decide(r)
    assert len(r.chunks) == 2


def test_recheck_blocks_empty_labeled_context():
    empty = LabeledContext(text="", evidence=EvidenceMap())
    assert EvidenceGate().recheck(empty).reason == "empty_after_budget"


def test_config_from_settings():
    cfg = GateConfig.from_settings({"generation": {"gate": {"min_vector_similarity": 0.66,
                                                            "clarify_intents": ["comparison", "summary"]}}})
    assert cfg.min_vector_similarity == 0.66 and "summary" in cfg.clarify_intents
    assert GateConfig.from_settings({}).min_path_confidence == 0.5