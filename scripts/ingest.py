"""Download configured SEC 10-Ks, chunk them, extract facts, and write to Neo4j.

Start with a small pilot:
    python scripts/ingest.py --ticker COP --max-chunks 3
"""

from __future__ import annotations

import argparse
import logging

from graphRAG.config import settings_yaml
from graphRAG.db.neo4j_client import Neo4jClient
from graphRAG.ingestion.chunking import chunk_document
from graphRAG.ingestion.extractor import QuotaExhausted, extract_chunk
from graphRAG.ingestion.graph_builder import write_chunk_extraction
from graphRAG.ingestion.loaders import SourceDocument, load_sec_10k_documents


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest SEC 10-K filings into the knowledge graph"
    )
    parser.add_argument(
        "--ticker",
        action="append",
        help="Ticker from config/settings.yaml; repeat to select multiple",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        help="Limit processing for a small pilot run",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Download, parse, and count chunks without calling an LLM or Neo4j",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.max_chunks is not None and args.max_chunks < 1:
        parser.error("--max-chunks must be at least 1")

    sec_cfg = settings_yaml().get("sec", {})
    documents = list(
        load_sec_10k_documents(
            tickers=args.ticker,
            filings_per_company=int(sec_cfg.get("filings_per_company", 1)),
        )
    )

    chunk_pairs: list[tuple[SourceDocument, object]] = []
    chunking_failures = 0
    for document in documents:
        try:
            for chunk in chunk_document(document):
                chunk_pairs.append((document, chunk))
        except Exception as exc:
            chunking_failures += 1
            logging.exception(
                "Failed chunking document %s (%s)",
                document.doc_id,
                type(exc).__name__,
            )

    if args.max_chunks:
        chunk_pairs = chunk_pairs[: args.max_chunks]

    print(f"Loaded {len(documents)} filing(s); selected {len(chunk_pairs)} chunk(s).")
    if args.dry_run:
        for document in documents:
            count = sum(1 for doc, _ in chunk_pairs if doc.doc_id == document.doc_id)
            print(
                f"{document.ticker} {document.fiscal_year} {document.doc_id}: {count} chunk(s)"
            )
        if chunking_failures:
            raise SystemExit(1)
        return

    totals = {"chunks": 0, "entities": 0, "relationships": 0}
    failures = chunking_failures
    with Neo4jClient() as db:
        db.wait_until_ready()
        for _document, chunk in chunk_pairs:
            try:
                extraction = extract_chunk(chunk)
                result = write_chunk_extraction(db, chunk, extraction)
                for key, value in result.items():
                    totals[key] += value
                print(
                    f"[{chunk.ticker}] chunk {chunk.idx + 1}: {len(extraction.relationships)} relationship(s)"
                )
            except QuotaExhausted as exc:
                failures += 1
                logging.error("Stopping ingestion cleanly: %s", exc)
                break
            except Exception as exc:
                failures += 1
                logging.exception(
                    "Failed chunk %s (%s)", chunk.chunk_id, type(exc).__name__
                )

    print(
        f"Done: {totals['chunks']} chunks, {totals['entities']} entity writes, "
        f"{totals['relationships']} relationship writes, {failures} failed item(s)."
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()