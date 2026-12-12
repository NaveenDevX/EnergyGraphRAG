from __future__ import annotations

import re
from collections.abc import Mapping

from graphRAG.config import schema_yaml, settings_yaml
from graphRAG.retrieval.base import QueryIntent, QueryRoute, QuerySpec

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_ITEM_RE = re.compile(r"\bitem\s+(1a|1|2|7|8)\b", re.IGNORECASE)
_TICKER_RE = re.compile(r"\b[A-Z][A-Z0-9]{0,4}\b")
_PROPER_PHRASE_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9&'.-]*(?:\s+[A-Z][A-Za-z0-9&'.-]*){0,3}\b"
)
_STOP_PHRASES = {
    "which company", "which companies", "what company", "what companies",
    "tell me", "show me", "how does", "what are", "what is", "who is",
    "which assets", "what assets", "which basin", "what basin", "item 1a",
}
_STOP_WORDS = {
    "a", "an", "and", "are", "can", "compare", "does", "for", "from", "how",
    "is", "it", "item", "me", "of", "on", "or", "tell", "the", "their", "them",
    "this", "to", "was", "what", "when", "where", "which", "who", "why",
}


def _contains_phrase(haystack: str, phrase: str) -> bool:
    if not phrase:
        return False
    return re.search(rf"(?<!\w){re.escape(phrase.casefold())}(?!\w)", haystack) is not None


class QueryProcessor:
    def __init__(
        self,
        config: Mapping | None = None,
        schema: Mapping | None = None,
    ) -> None:
        self.config = dict(config or settings_yaml())
        self.schema = dict(schema or schema_yaml())
        self.universe = self.config.get("universe", [])
        self.known_tickers = {
            str(company.get("ticker", "")).upper()
            for company in self.universe
            if company.get("ticker")
        }
        router_cfg = self.config.get("router", {})
        self.graph_keywords = list(
            dict.fromkeys(
                [str(word).casefold() for word in router_cfg.get("graph_keywords", [])]
                + [
                    "acquired", "acquisition", "owns", "owned", "operates", "operates in",
                    "subsidiary", "subsidiaries", "joint venture", "partner with", "holds interest",
                    "produces", "produce", "transports via", "subject to", "exposed to",
                    "executive of", "ceo", "services", "competes with",
                ]
            )
        )
        self.vector_keywords = [
            str(word).casefold()
            for word in router_cfg.get("vector_keywords", [])
        ]
        retrieval_cfg = self.config.get("retrieval", {})
        graph_cfg = self.config.get("graph", {})
        self.default_top_k = int(retrieval_cfg.get("top_k", 8))
        self.default_max_hops = int(graph_cfg.get("max_hops", 3))
        self._ontology_terms = self._collect_ontology_terms()

    def _collect_ontology_terms(self) -> list[str]:
        terms: list[str] = []
        closed = self.schema.get("closed_vocabularies", {})
        for vocab in closed.values():
            if isinstance(vocab, Mapping):
                for canonical, aliases in vocab.items():
                    if canonical:
                        terms.append(str(canonical))
                    if isinstance(aliases, list):
                        terms.extend(str(a) for a in aliases if a)

        seeds = self.schema.get("seeds", {})
        basins = seeds.get("Basin", {})
        if isinstance(basins, Mapping):
            for basin_name, meta in basins.items():
                if basin_name:
                    terms.append(str(basin_name))
                if isinstance(meta, Mapping) and isinstance(meta.get("aliases"), list):
                    terms.extend(str(a) for a in meta["aliases"] if a)

        return list(dict.fromkeys(t.strip() for t in terms if t and t.strip()))

    def process(self, raw_query: str, *, top_k: int | None = None) -> QuerySpec:
        if not isinstance(raw_query, str) or not raw_query.strip():
            raise ValueError("Query must be non-empty text")

        normalized = " ".join(raw_query.split())
        folded = normalized.casefold()

        uppercase_tickers = {value.upper() for value in _TICKER_RE.findall(normalized)}
        matched_known_tickers = {
            ticker for ticker in self.known_tickers if _contains_phrase(folded, ticker)
        }
        tickers = sorted((uppercase_tickers & self.known_tickers) | matched_known_tickers)
        years = sorted({int(value) for value in _YEAR_RE.findall(normalized)})

        mentions: list[str] = []
        company_tickers: set[str] = set()
        for company in self.universe:
            canonical = str(company.get("name", "")).strip()
            aliases = [canonical, *(str(a) for a in company.get("aliases", []))]
            if any(alias and _contains_phrase(folded, alias) for alias in aliases):
                if canonical:
                    mentions.append(canonical)
                if company.get("ticker"):
                    company_tickers.add(str(company["ticker"]).upper())

        for term in self._ontology_terms:
            if _contains_phrase(folded, term):
                mentions.append(term)

        for phrase in _PROPER_PHRASE_RE.findall(normalized):
            first_word = phrase.casefold().split()[0]
            if (
                phrase.casefold() not in _STOP_PHRASES
                and first_word not in _STOP_WORDS
                and phrase.upper() not in self.known_tickers
            ):
                mentions.append(phrase)
        mentions = list(dict.fromkeys(mentions))[:8]
        tickers = sorted(set(tickers) | company_tickers)

        item_match = _ITEM_RE.search(normalized)
        item = item_match.group(1).upper() if item_match else None

        graph_hit = any(_contains_phrase(folded, keyword) for keyword in self.graph_keywords)
        vector_hit = any(_contains_phrase(folded, keyword) for keyword in self.vector_keywords)
        summary_hit = any(
            _contains_phrase(folded, word)
            for word in ("overview", "summarize", "summary", "across all", "overall")
        )
        comparison_hit = any(
            _contains_phrase(folded, word)
            for word in ("compare", "versus", "vs", "difference between")
        )

        if summary_hit:
            intent: QueryIntent = "summary"
            route: QueryRoute = "BOTH"
        elif comparison_hit:
            intent = "comparison"
            route = "BOTH"
        elif graph_hit:
            intent = "relational"
            route = "BOTH" if vector_hit else "GRAPH"
        elif tickers or years or item or mentions:
            intent = "lookup"
            route = "BOTH" if vector_hit else "VECTOR"
        else:
            intent = "semantic"
            route = "VECTOR"

        return QuerySpec(
            raw_query=raw_query.strip(),
            normalized_query=normalized,
            tickers=tickers,
            fiscal_years=years,
            entity_mentions=mentions,
            item=item,
            intent=intent,
            route=route,
            top_k=top_k or self.default_top_k,
            max_hops=max(1, min(self.default_max_hops, 3)),
        )