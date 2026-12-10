<div align="center">
  <img src="assets/banner.svg" alt="EnergyGraphRAG" width="100%">
</div>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="Neo4j" src="https://img.shields.io/badge/Graph%20DB-Neo4j-008CC1?style=flat-square&logo=neo4j&logoColor=white">
  <img alt="Embeddings" src="https://img.shields.io/badge/Embeddings-Qwen3--0.6B-8A63D2?style=flat-square">
  <img alt="LLM" src="https://img.shields.io/badge/LLM-Groq%20%2B%20Gemini-F55036?style=flat-square">
  <img alt="Data" src="https://img.shields.io/badge/Data-SEC%20EDGAR%2010--K-1F6FEB?style=flat-square">
  <img alt="Status" src="https://img.shields.io/badge/Retrieval-in%20development-F59E0B?style=flat-square">
</p>

<h4 align="center">
  <a href="#-quickstart">Quickstart</a> |
  <a href="#-architecture">Architecture</a> |
  <a href="#-knowledge-graph-schema">Schema</a> |
  <a href="#-llm-routing-and-fault-tolerance">Fault Tolerance</a> |
  <a href="#-roadmap">Roadmap</a>
</h4>

<table align="center">
  <tr>
    <td align="center"><b>2,010</b><br><sub>chunk nodes</sub></td>
    <td align="center"><b>531</b><br><sub>entity nodes</sub></td>
    <td align="center"><b>1,024-d</b><br><sub>normalized embeddings</sub></td>
    <td align="center"><b>5 + 5</b><br><sub>entity and relationship types</sub></td>
  </tr>
</table>
<p align="center"><sub>Graph snapshot at time of writing. Counts grow as more tickers are ingested.</sub></p>

<details open>
<summary><b>📕 Table of Contents</b></summary>

- 💡 [What is EnergyGraphRAG?](#-what-is-energygraphrag)
- ✨ [Key Features](#-key-features)
- 🚦 [Project Status](#-project-status)
- 🔎 [Architecture](#-architecture)
- 🧠 [Knowledge Graph Schema](#-knowledge-graph-schema)
- 🚀 [Quickstart](#-quickstart)
- 🧯 [LLM Routing and Fault Tolerance](#-llm-routing-and-fault-tolerance)
- 🧩 [Repository Structure](#-repository-structure)
- 🧰 [Troubleshooting](#-troubleshooting)
- 🧭 [Roadmap](#-roadmap)
- 📜 [Disclaimer](#-disclaimer)

</details>

## 💡 What is EnergyGraphRAG?

EnergyGraphRAG answers questions about upstream oil and gas companies from their public SEC 10-K filings. It combines a **knowledge graph** (who owns, operates, acquired, or leads what) with **vector search** over the filing text, so questions that span several related entities can be answered with a citation back to the source passage.

**Questions it is built for**

- Which subsidiaries does ConocoPhillips report, and which assets do they operate?
- Who is the CEO of a company that acquired a given operator?
- Which companies hold an interest in the same joint venture?

> [!IMPORTANT]
> Ingestion, the Neo4j schema, and chunk embeddings are complete. The retrieval and generation layers are **in development**. No accuracy or latency benchmarks have been run yet, so none are claimed here.

## ✨ Key Features

- **Grounded extraction.** Every relationship carries a supporting quote that must appear in its source chunk before it is written to the graph.
- **One database for graph and vectors.** Neo4j holds `:Entity` relationships and `:Chunk` embeddings, linked by chunk id.
- **Free local embeddings.** `Qwen/Qwen3-Embedding-0.6B` runs on your machine with no API cost.
- **Fault-tolerant extraction.** Groq is primary with automatic Gemini fallback, cooldown handling, and an on-disk cache so interrupted runs resume.
- **Schema-driven.** One ontology file validates every extraction.
- **Modular retrieval design.** Vector, keyword, graph, and text-to-Cypher retrievers with rank fusion, re-ranking, and citation-preserving context assembly (in development).

## 🚦 Project Status

| Component | Status |
|---|---|
| Ingestion: SEC 10-K to chunks to validated extraction to Neo4j | ✅ Complete |
| Neo4j schema, constraints and init script | ✅ Complete |
| Chunk embeddings and vector index `chunk_embedding_idx` | ✅ Complete |
| Retrieval layer (`src/graphRAG/retrieval/`) | 🚧 In development |
| Generation and citations (`src/graphRAG/generation/`) | 🚧 In development |
| Application layer (`app/`) | 🗓 Planned |
| Evaluation against a vector-only baseline | 🗓 Planned |

## 🔎 Architecture

```mermaid
flowchart LR
    subgraph ING["Ingestion (complete)"]
        direction TB
        A["SEC EDGAR<br/>10-K filings"] --> B["Section-aware chunker<br/>stable chunk ids"]
        B --> C["LLM extraction<br/>Groq, Gemini fallback"]
        C --> D{"Schema +<br/>evidence check"}
        B --> E["Qwen3-Embedding-0.6B<br/>1,024-d vectors"]
    end

    subgraph NEO["Neo4j (Docker Compose)"]
        direction TB
        F[("Entity graph<br/>nodes + relationships")]
        G[("Chunk nodes<br/>vector index")]
        F <-->|chunk_id| G
    end

    subgraph RAG["Retrieval and generation (in development)"]
        direction TB
        H["Query processor"] --> I["Vector / keyword /<br/>graph retrievers"]
        I --> J["Rank fusion + rerank"]
        J --> K["Context builder<br/>citations kept"]
        K --> L["LLM answer<br/>with citations"]
    end

    D --> F
    E --> G
    F -.-> I
    G -.-> I

    classDef done fill:#0f766e,stroke:#34d399,color:#ecfdf5
    classDef store fill:#3730a3,stroke:#818cf8,color:#eef2ff
    classDef dev fill:#374151,stroke:#9ca3af,color:#f3f4f6,stroke-dasharray:5 4
    class A,B,C,D,E done
    class F,G store
    class H,I,J,K,L dev
```

<details>
<summary><b>Ingestion in detail</b></summary>

1. **Load and chunk.** 10-K filings are fetched from SEC EDGAR, converted to text, and split by filing item. Each chunk carries `id`, `ticker`, `fiscal_year`, `item`, and `section_path`.
2. **Extract.** An LLM returns entities and relationships as structured output, validated against the Pydantic `Extraction` model.
3. **Ground.** Each relationship includes a supporting quote. If the quote is not found in the source chunk, the relationship is rejected before it reaches Neo4j.
4. **Cache.** Validated extractions are stored in `data/processed/extraction_cache/`, so reruns do not repeat paid calls.
5. **Embed.** `scripts/build_embeddings.py` embeds chunks with `Qwen/Qwen3-Embedding-0.6B` and stores normalized 1,024-dimensional vectors on `:Chunk` nodes.

</details>

<details>
<summary><b>Retrieval modules (in development)</b></summary>

| Module | Role |
|---|---|
| `base.py` | Shared retriever interface |
| `query_processor.py` | Query analysis: entities and ticker / fiscal-year filters |
| `vector_retriever.py` | Semantic search over `chunk_embedding_idx` |
| `keyword_retriever.py` | Lexical search |
| `graph_retriever.py` | Bounded multi-hop path traversal |
| `text2cypher.py` | Natural-language-to-Cypher retrieval |
| `global_retriever.py` | Corpus-level retrieval |
| `hybrid_retriever.py` | Rank fusion across retrievers |
| `reranker.py` | Re-ranking of fused candidates |
| `context_builder.py` | Citation-preserving context assembly |

</details>

## 🧠 Knowledge Graph Schema

The source of truth is `src/config/schema.yaml`. Ingestion validates every extraction against it.

<table>
<tr><th>Entity types</th><th>Relationship types</th></tr>
<tr valign="top"><td>

| Type | Meaning |
|---|---|
| `Company` | Operator, service company, or midstream firm |
| `Person` | Executive or officer |
| `Subsidiary` | Company controlled by a parent |
| `Joint Venture` | Jointly owned venture |
| `Asset` | Named field, block, or facility |

</td><td>

| Type | Typical pattern |
|---|---|
| `SUBSIDIARY_OF` | `Subsidiary → Company` |
| `OWNS_INTEREST_IN` | `Company → Asset / JV` |
| `OPERATES` | `Company → Asset` |
| `ACQUIRED` | `Company → Company / Asset` |
| `CEO_OF` | `Person → Company` |

</td></tr>
</table>

Patterns show typical direction. Exact allowed endpoints are defined in `schema.yaml`.

**`:Chunk` properties**

| Property | Description |
|---|---|
| `id` | Stable chunk identifier |
| `ticker` | Company ticker |
| `fiscal_year` | Fiscal year of the filing |
| `item` | 10-K item the chunk comes from |
| `section_path` | Section hierarchy within the filing |
| `embedding` | Normalized 1,024-dimensional vector (`Qwen/Qwen3-Embedding-0.6B`) |

**Vector index:** `chunk_embedding_idx` on `:Chunk.embedding`, 1,024 dimensions. Requires a Neo4j release with vector index support (5.11 or newer).

## 🚀 Quickstart

Windows PowerShell with a `.venv`.

> [!NOTE]
> **Prerequisites:** Python 3.10 or newer, Docker Desktop, a Groq API key, a Gemini API key, and a contact string for SEC requests (your name and email). The first embedding run downloads the Qwen3 model (about 1.2 GB) from Hugging Face.

**1. Clone and create the environment**

```powershell
git clone https://github.com/<your-username>/EnergyGraphRAG.git
cd EnergyGraphRAG
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**2. Configure `.env`**

```powershell
Copy-Item env.example .env
notepad .env
```

<details>
<summary><b>Environment variables</b></summary>

| Variable | Purpose |
|---|---|
| `SEC_USER_AGENT` | Required by SEC EDGAR, for example `Jane Doe jane@example.com` |
| `NEO4J_URI` | Bolt URI, for example `bolt://localhost:7687` |
| `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` | Neo4j credentials and database name |
| `GROQ_API_KEY` | Primary extraction provider |
| `GEMINI_FALLBACK_API_KEY` | Fallback extraction provider |
| `GROQ_MODEL` | Default `openai/gpt-oss-120b` |
| `GEMINI_MODEL` | Default `gemini-3.5-flash-lite` |

</details>

> [!WARNING]
> `.env` is ignored by Git. Never commit API keys.

**3. Install**

```powershell
python -m pip install -e .
```

**4. Start Neo4j and initialize the schema**

```powershell
docker compose up -d neo4j
python scripts/init_db.py
```

`init_db.py` creates constraints and indexes and is safe to rerun. `python scripts/init_db.py --reset` deletes all data and asks you to type `yes` first.

**5. Ingest** (dry run, then a small pilot, before spending quota on a full company)

```powershell
python scripts/ingest.py --ticker COP --max-chunks 3 --dry-run
python scripts/ingest.py --ticker COP --max-chunks 3
python scripts/ingest.py --ticker COP
```

> [!TIP]
> Use `python scripts/inspect_chunks.py` to inspect chunking output before ingesting (see `--help` for options).

**6. Verify the graph** in the Neo4j Browser at `http://localhost:7474`

```cypher
MATCH (c:Chunk)  RETURN count(c) AS chunks;
MATCH (e:Entity) RETURN count(e) AS entities;
MATCH (c:Chunk) WHERE c.embedding IS NOT NULL RETURN count(c) AS embedded;
SHOW VECTOR INDEXES YIELD name, state, populationPercent;
```

**7. Build embeddings**

```powershell
python scripts/build_embeddings.py
```

Embedding runs locally on CPU with no API cost, so expect it to take a while on large corpora. Rerun it after ingesting more tickers to sync new chunks.

## 🧯 LLM Routing and Fault Tolerance

Extraction is entered through `graphRAG.ingestion.extractor.extract_chunk(chunk)`, which returns a validated `Extraction` model.

| Situation | Behavior |
|---|---|
| Groq returns valid output | Used and cached |
| Groq output fails `Extraction` validation | The chunk falls back to Gemini |
| Groq returns `429` | The active chunk falls back to Gemini. Later chunks honor Groq's cooldown headers before trying Groq again |
| Groq daily request quota exhausted | Groq is bypassed for the rest of the run; Gemini handles the remainder |
| Evidence quote not found in the source chunk | The relationship is rejected before upsert |
| Rerun after an interruption | Cached extractions are reused, so finished chunks are not paid for twice |

- **Explicit attempt counts.** Groq SDK hidden retries are disabled, so every attempt is visible and counted.
- **Pinned Gemini API version.** Gemini requests use API version `v1` instead of SDK or environment defaults.
- **Grounding before storage.** Nothing reaches Neo4j without passing schema validation and the evidence check.
- **Free-tier reality.** Daily provider quotas are the main throughput limit. Ingest a few tickers per day; the cache keeps progress.

Model names, retry settings, and chunking parameters live in `src/config/settings.yaml`. Prompts live in `src/config/prompts/`.

## 🧩 Repository Structure

```text
EnergyGraphRAG/
├── app/                      # Application layer
├── data/
│   ├── raw/                  # Downloaded filings
│   ├── processed/            # Chunks, extraction cache (extraction_cache/)
│   └── samples/              # Small sample data
├── docs/
├── evaluation/               # Benchmark questions and runners
├── logs/                     # Ignored by Git
├── notebooks/
├── scripts/
│   ├── init_db.py            # Constraints and indexes (--reset to wipe)
│   ├── ingest.py             # Load, chunk, extract, write to Neo4j
│   ├── build_embeddings.py   # Embed chunks, sync the vector index
│   └── inspect_chunks.py     # Inspect chunking output
├── src/
│   ├── config/
│   │   ├── prompts/
│   │   ├── schema.yaml       # Ontology (source of truth)
│   │   └── settings.yaml     # Runtime settings
│   └── graphRAG/
│       ├── db/               # Neo4j client and queries
│       ├── embeddings/       # Embedding model wrapper, vector index
│       ├── ingestion/        # Loaders, chunking, extractor, graph writes
│       ├── retrieval/        # Retrievers, fusion, reranker, context builder
│       └── generation/       # Answer generation and citations
├── assets/                   # README banner
├── Makefile
├── docker-compose.yml        # Neo4j
├── env.example
├── pyproject.toml
└── README.md
```

| Entry point | Purpose |
|---|---|
| `scripts/init_db.py` | Create constraints and indexes |
| `scripts/ingest.py` | Run the ingestion pipeline per ticker |
| `scripts/build_embeddings.py` | Generate and index chunk embeddings |
| `graphRAG.ingestion.extractor.extract_chunk` | Extract one chunk to a validated `Extraction` |

## 🧰 Troubleshooting

<details>
<summary><b>Common problems and fixes</b></summary>

| Symptom | Fix |
|---|---|
| `ServiceUnavailable` or `WinError 10061` | Neo4j is not running. Run `docker compose up -d neo4j`, wait for it to become healthy, then retry |
| `Activate.ps1` is blocked | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again |
| Many Groq `429` messages | Expected on free tiers. The pipeline falls back to Gemini and honors cooldowns |
| All providers out of quota | Stop and rerun later. Cached work is kept |
| YAML parse error on startup | Check `settings.yaml` and `schema.yaml` for tab characters, list indentation, and missing brackets |
| SEC returns `403` | Set `SEC_USER_AGENT` to a real name and email |

</details>

## 🧭 Roadmap

- [x] Ingestion pipeline with grounded extraction and provider fallback
- [x] Neo4j schema, constraints, and chunk embeddings
- [ ] Retrieval layer: evaluate vector, keyword, graph, and hybrid retrieval separately
- [ ] Generation with per-claim citations that must resolve to retrieved chunks
- [ ] Guardrails for `text2cypher`, such as read-only execution and query validation
- [ ] Labeled question set stratified by hop count, compared against a vector-only baseline
- [ ] Application layer under `app/`

## 📜 Disclaimer

This project is for research and engineering demonstration and is not investment advice. Filing data is public and sourced from SEC EDGAR. Extraction is LLM-based and can be wrong; verify important facts against the cited filing text.

**License:** add a `LICENSE` file and name it here before publishing.
