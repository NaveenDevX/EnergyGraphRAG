import pytest

from graphRAG.generation.answer_validator import AnswerValidator, ValidatorConfig
from graphRAG.generation.citation_parser import ParsedAnswer, parse_citations
from graphRAG.retrieval.base import QuerySpec
from graphRAG.retrieval.evidence import ChunkEvidence, EvidenceMap, LabeledContext

EVIDENCE_TEXT = (
    "Source passages:\n\n"
    "[E1] (COP, FY2025, Item 1A, Risk Factors)\n"
    "COP produced 1,234.5 thousand barrels per day, up 12%. Capital spending was $5.2 billion.\n\n"
    "[E12] (COP, FY2024, Item 1)\nOperations in the Permian Basin."
)


@pytest.fixture
def labeled():
    ev = EvidenceMap(chunks={"E1": ChunkEvidence(label="E1", chunk_id="c1"),
                             "E12": ChunkEvidence(label="E12", chunk_id="c12")})
    return LabeledContext(text=EVIDENCE_TEXT, evidence=ev)


@pytest.fixture
def spec():
    return QuerySpec(raw_query="How much did COP produce in 2025?", normalized_query="x",
                     tickers=["COP"], fiscal_years=[2025])


def run(text, labeled, spec, **cfg):
    parsed = parse_citations(text, labeled.evidence)
    return AnswerValidator(ValidatorConfig(**cfg)).validate(parsed, labeled, spec)


def test_clean_answer_has_no_warnings(labeled, spec):
    r = run("COP produced 1,234.5 thousand barrels per day in fiscal year 2025 [E1].", labeled, spec)
    assert r.warnings == [] and not r.unverified and r.stats["citation_coverage"] == 1.0


def test_number_formats_match_by_value(labeled, spec):
    assert run("Production was 1234.50 thousand barrels per day [E1].", labeled, spec).warnings == []
    assert run("Spending was 5.2 billion dollars in the filing, up 12 percent [E1].", labeled, spec).warnings == []


def test_unsupported_number_is_flagged(labeled, spec):
    r = run("COP produced 1,500 thousand barrels per day [E1].", labeled, spec)
    assert r.warnings == ["unsupported_number:1,500"]


def test_small_whole_numbers_are_ignored_but_decimals_are_checked(labeled, spec):
    assert run("COP reports three basins and 4 segments in this section [E1].", labeled, spec).warnings == []
    assert run("The ratio is 0.37 according to the passage text [E1].", labeled, spec).warnings == ["unsupported_number:0.37"]


def test_label_digits_never_count_as_numbers():
    # the only "12" in this evidence is inside the label [E12]; it must not support an answer's "12"
    ev = EvidenceMap(chunks={"E12": ChunkEvidence(label="E12", chunk_id="c12")})
    lab = LabeledContext(text="[E12] (COP, FY2024, Item 1)\nOperations in the Permian Basin.", evidence=ev)
    spec = QuerySpec(raw_query="Where does COP operate?", normalized_query="x", tickers=["COP"])
    r = run("COP drilled 12 new wells in the basin during the year [E12].", lab, spec)
    assert r.warnings == ["unsupported_number:12"]


def test_year_checks(labeled, spec):
    assert run("In FY2024 COP operated in the Permian Basin as described [E12].", labeled, spec).warnings == []
    r = run("In 2019 COP operated in the Permian Basin as described [E12].", labeled, spec)
    assert r.warnings == ["unsupported_year:2019"]


def test_question_numbers_and_years_are_allowed_to_be_echoed(labeled):
    spec = QuerySpec(raw_query="Did COP spend 99 million in 2030?", normalized_query="x", tickers=["COP"])
    r = run("The passages do not show spending of 99 million in 2030 for COP [E1].", labeled, spec)
    assert r.warnings == []


def test_ticker_not_in_evidence_is_flagged(labeled, spec):
    r = run("XOM operates in the Permian Basin as described in the passage [E12].", labeled, spec,
            known_tickers=frozenset({"COP", "XOM"}))
    assert r.warnings == ["unsupported_ticker:XOM"]
    r = run("COP operates in the Permian Basin as described in the passage [E12].", labeled, spec,
            known_tickers=frozenset({"COP", "XOM"}))
    assert r.warnings == []


def test_no_citations_means_unverified(labeled, spec):
    r = run("COP operates in the Permian Basin and has done so for years.", labeled, spec)
    assert r.unverified and r.warnings[0] == "no_citations"


def test_abstention_without_citations_is_not_unverified(labeled, spec):
    r = run("The evidence does not contain COP's drilling plans for fiscal year 2025.", labeled, spec)
    assert not r.unverified and r.warnings == []


def test_uncited_sentences_reported_with_coverage(labeled, spec):
    text = ("COP operates in the Permian Basin as described [E12]. "
            "It also reports significant exposure to regulatory change.")
    r = run(text, labeled, spec)
    assert r.warnings == ["uncited_sentences:1"] and not r.unverified
    assert r.stats["factual_sentences"] == 2 and r.stats["citation_coverage"] == 0.5
    assert r.uncited_sentences[0].startswith("It also reports")


def test_headings_intros_and_bullets(labeled, spec):
    text = ("Permian Basin\n"
            "Key facts from the filing:\n"
            "- COP operates in the Permian Basin as described [E12]\n"
            "- Production figures were reported in the passage [E1]")
    r = run(text, labeled, spec)
    assert r.warnings == [] and r.stats["factual_sentences"] == 2


def test_citation_after_period_counts_as_cited(labeled, spec):
    r = run("COP operates in the Permian Basin as described in the passage. [E12]", labeled, spec)
    assert r.warnings == []


def test_invalid_labels_surface_as_warning(labeled, spec):
    r = run("COP operates in the Permian Basin as described [E12][E99].", labeled, spec)
    assert r.warnings == ["invalid_labels:E99"]


def test_empty_answer_is_clean(labeled, spec):
    r = AnswerValidator().validate(ParsedAnswer(text=""), labeled, spec)
    assert r.warnings == [] and not r.unverified


def test_config_from_settings():
    cfg = ValidatorConfig.from_settings({"universe": [{"ticker": "cop"}, {"ticker": "XOM"}, {}],
                                         "generation": {"validator": {"max_reported": 2}}})
    assert cfg.known_tickers == {"COP", "XOM"} and cfg.max_reported == 2