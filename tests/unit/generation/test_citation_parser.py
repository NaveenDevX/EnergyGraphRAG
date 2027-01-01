import pytest

from graphRAG.generation.citation_parser import parse_citations
from graphRAG.retrieval.evidence import ChunkEvidence, EvidenceMap, PathEvidence

CHUNK_ID = "a1b2c3d4e5f60718293a4b5c6d7e8f90"


@pytest.fixture
def ev():
    return EvidenceMap(
        chunks={
            "E1": ChunkEvidence(label="E1", chunk_id=CHUNK_ID, ticker="COP", fiscal_year=2025,
                                item="1A", section_path="Risk Factors", source_url="https://sec.gov/x"),
            "E2": ChunkEvidence(label="E2", chunk_id="c2", ticker="COP", fiscal_year=2024),
            "E3": ChunkEvidence(label="E3", chunk_id="c3"),
        },
        paths={"P1": PathEvidence(label="P1", relation_text="COP -[OPERATES_IN]-> Permian",
                                  node_names=("COP (Company)", "Permian (Basin)"),
                                  quotes=("COP operates in the Permian.",), confidence=0.9,
                                  chunk_ids=("c1", "c2"))},
    )


def test_single_label_expands_to_source_fields(ev):
    p = parse_citations("COP operates in the Permian [E1].", ev)
    assert p.text == "COP operates in the Permian [E1]." and p.mention_count == 1
    c = p.citations[0]
    assert (c.label, c.kind, c.chunk_ids, c.ticker, c.fiscal_year, c.item, c.source_url) == (
        "E1", "chunk", (CHUNK_ID,), "COP", 2025, "1A", "https://sec.gov/x")


def test_path_label_expands_to_relationship(ev):
    c = parse_citations("It operates there [P1].", ev).citations[0]
    assert c.kind == "path" and c.relation_text.startswith("COP -[OPERATES_IN]")
    assert c.chunk_ids == ("c1", "c2") and c.confidence == 0.9 and c.quotes


@pytest.mark.parametrize("raw", ["[E1, P1]", "[E1,P1]", "[E1; P1]", "[E1 P1]", "[e1, p1]", "[E1 and P1]", "[E1][P1]"])
def test_grouped_forms_normalize_to_separate_brackets(ev, raw):
    p = parse_citations(f"Claim {raw}.", ev)
    assert p.text == "Claim [E1][P1]." and [c.label for c in p.citations] == ["E1", "P1"]


def test_unknown_label_is_stripped_and_reported(ev):
    p = parse_citations("It grew [E99].", ev)
    assert p.text == "It grew." and p.invalid_labels == ["E99"] and p.citations == []


def test_mixed_group_keeps_valid_drops_invalid(ev):
    p = parse_citations("Claim [E1, E99].", ev)
    assert p.text == "Claim [E1]." and p.invalid_labels == ["E99"] and len(p.citations) == 1


def test_label_not_in_this_requests_map_is_invalid(ev):
    assert parse_citations("x [E4]", ev).invalid_labels == ["E4"]
    p = parse_citations("x [E1]", EvidenceMap())
    assert p.invalid_labels == ["E1"] and p.text == "x"


def test_raw_chunk_id_is_rejected(ev):
    p = parse_citations(f"It grew [{CHUNK_ID}].", ev)
    assert p.text == "It grew." and p.invalid_labels == ["raw_id"] and p.citations == []


@pytest.mark.parametrize("raw", ["[E1-E3]", "[E1 and Item 1A]", "[P1 revenue]"])
def test_malformed_groups_are_stripped(ev, raw):
    p = parse_citations(f"Claim {raw}.", ev)
    assert p.text == "Claim." and p.invalid_labels == ["malformed"] and p.citations == []


@pytest.mark.parametrize("keep", ["[sic]", "[1]", "[Item 1A]", "[P&L]", "[E1A]"])
def test_non_citation_brackets_left_alone(ev, keep):
    text = f"Text {keep} more."
    p = parse_citations(text, ev)
    assert p.text == text and p.invalid_labels == [] and p.mention_count == 0


def test_citations_unique_and_in_order_of_first_appearance(ev):
    p = parse_citations("A [E2]. B [E1]. C [E2][P1]. D [E1].", ev)
    assert [c.label for c in p.citations] == ["E2", "E1", "P1"] and p.mention_count == 5


def test_adjacent_duplicates_collapse(ev):
    assert parse_citations("A [E1][E1].", ev).text == "A [E1]."
    assert parse_citations("A [E1, E1].", ev).text == "A [E1]."


def test_removal_leaves_no_double_spaces(ev):
    assert parse_citations("one [E99] two", ev).text == "one two"
    assert parse_citations("[E99] starts here", ev).text == "starts here"


def test_no_citations_and_empty_input(ev):
    assert parse_citations("Plain answer.", ev).citations == []
    p = parse_citations("", ev)
    assert p.text == "" and p.mention_count == 0 and p.invalid_labels == []


def test_citation_after_period_is_kept(ev):
    assert parse_citations("Claim. [E1]", ev).text == "Claim. [E1]"