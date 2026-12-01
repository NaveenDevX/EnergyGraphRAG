# EnergyGraphRAG

Hybrid graph and vector retrieval over public oil and gas filings.

## LLM providers

Extraction uses Groq first and automatically tries Gemini if the Groq request
fails or its response does not validate against the extraction schema. Configure
one or both keys in the ignored `.env` file:

```dotenv
GROQ_API_KEY=...
GEMINI_FALLBACK_API_KEY=...
GROQ_MODEL=openai/gpt-oss-120b
GEMINI_MODEL=gemini-3.5-flash-lite
```

Keep keys out of source control. If only one key is configured, only that
provider is used. Provider/model IDs and free-tier quotas can change; check each
provider's console before running a corpus ingestion.

## Install

From the project root, with the virtual environment activated:

```powershell
python -m pip install -e .
```

The extraction entry point is `graphRAG.ingestion.extractor.extract_chunk(chunk)`.
It returns a validated `Extraction` Pydantic model.
# EnergyGraphRAG

Hybrid knowledge graph and vector retrieval over oil and gas SEC filings.

## Ingestion pilot

The first ingestion path handles SEC 10-K HTML. It downloads and caches filings,
keeps configured Item sections, creates deterministic chunk IDs and hashes,
extracts ontology relationships with Groq followed by Gemini fallback, checks
that each evidence quote occurs in its chunk, then upserts chunks and facts into
Neo4j. Extraction results are cached under `data/processed/extraction_cache/`.

1. Copy `env.example` to `.env`; set `SEC_USER_AGENT` to a real contact identity,
   set `NEO4J_PASSWORD`, and add `GROQ_API_KEY` and
   `GEMINI_FALLBACK_API_KEY`.
2. From the project root with `.venv` active, install dependencies:

   ```powershell
   python -m pip install -e .
   ```

3. Start Neo4j and initialize its constraints:

   ```powershell
   docker compose up -d neo4j
   python scripts/init_db.py
   ```

4. Start with one company and three chunks:

   ```powershell
   python scripts/ingest.py --ticker COP --max-chunks 3
   ```

   Add `--dry-run` first to download, parse, and count chunks without calling an
   LLM or connecting to Neo4j. Remove `--max-chunks` to process all configured
   filings. The script processes sequentially to stay within provider quotas.

API keys belong only in `.env`, which is ignored by Git. Groq is tried first;
Gemini is used if Groq fails or returns invalid output. Both services receive
the chunk text. Model IDs and free-tier quotas can change, so check provider
console limits before scaling beyond the pilot.

## Provider error handling

Gemini is pinned to API version `v1`; its default is no longer allowed to vary
with the installed SDK or machine environment. Use `gemini-3.5-flash-lite` as
the fallback model; the older 2.5 model IDs can return 404 for projects without
prior usage. Groq SDK retries are disabled so configured attempts are not
multiplied by hidden retries. On a Groq 429 the current chunk falls back to
Gemini, later chunks honor Groq's cooldown headers, and Groq is skipped for the
rest of the run if its daily request quota is exhausted.
