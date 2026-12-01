# CorpCheck

[English](README.md) · [简体中文](README.zh-CN.md) · [Live Evidence Console](https://corpcheck.liangyue.site/)

Audit-grade fundamental research over SEC filings. Generic RAG treats a 10-K like flat prose—ignoring filing amendments (`10-K/A` supersedes amended items while unchanged sections stay in the original 10-K) and answering even when retrieval misses.

Three rules govern the system:
1. **Deterministic IR evaluation**: retrieval is measured with `Recall@k`, `Hit@k`, and `MRR@10` against FinanceBench gold spans, with zero gold metadata leaked to the retriever.
2. **Strict provenance and revision control**: every chunk traces to a filing accession, and provenance is checked before content overlap counts.
3. **Abstain beats hallucinate**: below a retrieval-confidence floor, `/answerability` refuses deterministically without calling an LLM.

## Quick start

```bash
# 1. Install (base serves queries; add [ingestion,mcp,dev] for full stack)
python3 -m venv .venv && .venv/bin/pip install -e ".[ingestion,mcp,dev]"
cp .env.example .env

# 2. Run API + Postgres/pgvector + static Evidence Console via Docker
#    (supply validated corpus at docker/financial_rag.dump first)
docker compose -f docker/docker-compose.yml up --build

# Or run the FastAPI server and local console directly
.venv/bin/uvicorn corpcheck.api.main:app --reload --port 8000
python3 -m http.server 4173 --directory landing
```

- `/answerability` and `/retrieve` require only Postgres + pgvector (embedding model preloads at startup, never calls an LLM). `/chat` additionally requires `SGLANG_BASE_URL` pointing at an OpenAI-compatible endpoint.
- Bounded read-only claim verification runs through `POST /agent/claim-check` with replayable receipts at `GET /agent/runs/{run_id}`.
- Optional on-demand SEC expansion (`SEC_ON_DEMAND_ENABLED=true`, bounded to 10-K/10-Q and ≤ 2 fiscal years) and fail-open Langfuse v4 tracing (`LANGFUSE_ENABLED=true`, prompt/completion masked before export) are configured via `.env`. See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Evaluation & honest limits

All offline IR benchmarks call `corpcheck.retrieval.pipeline.retrieve()` in-process—the exact same entry point used by the HTTP API and MCP server.

| Experiment / Gate | Result | Scope & verdict |
| --- | --- | --- |
| Metadata coverage gate (9-record seed) | **9/9** correct answerability (up from 7/9) | Refuses missing issuer and FY2099; narrow regression seed |
| Pre-repair FinanceBench baseline (34 usable records, local Qwen2.5-7B / 8K) | 33/34 answerability, 1/34 final answer, 22/34 valid citation indices | Confirms retrieval is the bottleneck: 19/30 reachable strict misses are table-retrieval failures |
| Rejected arm: table row-child indexing (130,084 children) | Loose Recall@10 `0.4714 → 0.5143`; strict unchanged at `0.1429`; p95 `461 → 2,374 ms` | Disabled by default; retained for reproducibility |
| Rejected arm: hard company/year/form pre-filter | Strict Recall@10 unchanged (`0.1429`); warm p95 `280 → 1,198 ms` | Rejected and not retained in production code |
| Rejected arm: filing-local disjunctive sparse | Strict Recall@10 `0.1429 → 0.2000` (below 0.25 gate); loose fell `0.4714 → 0.4429` | Not shipped |

```bash
.venv/bin/python -m evaluation.ir_eval --label baseline
.venv/bin/python -m evaluation.oracle   # upper-bound ceiling for current chunking
```

**Measured limitations**:
- **Revision coverage**: the revision filter is wired into API and MCP tools and verified on a real GameStop March 2024 `10-K`/`10-K/A` fixture (Item 5 amended while financial statements remain from the original), but the currently loaded 1,662-filing corpus contains `0` amended (`/A`) filings.
- **Model boundary**: embeddings currently use public [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2); CorpCheck owns ingestion, hybrid retrieval, revision governance, confidence gating, API/MCP adapters, and evaluation—not self-trained weights.

## MCP server

Exposes `check_answerable`, `search_filings`, and `get_filing_context` over stdio so Claude Code, Claude Desktop, or custom agents can query filings directly:

```bash
claude mcp add corpcheck -- /abs/path/to/corpcheck/.venv/bin/corpcheck-mcp
```

Full tool schemas, JSON client config, and a sample session transcript live in [docs/EVALUATION_AND_MCP.md](docs/EVALUATION_AND_MCP.md).

## Layout

```text
src/corpcheck/
├── settings.py            Service-layer config (DB, embeddings, LLM, API)
├── models.py              Pydantic request/response contracts
├── db/                    asyncpg pool, pgvector registration, schema.sql (v_retrieval_chunks)
├── ingestion/             EDGAR download -> clean -> chunk -> embed -> Postgres + on-demand expansion
├── retrieval/             Single retrieve() entry point: query_parse, dense+sparse search, fusion, rerank
├── llm/chat.py            Grounded answer generation (OpenAI-compatible endpoint)
├── agent/                 Replayable run state, typed tool registry, approval gate
├── api/main.py            FastAPI: /answerability, /retrieve, /chat, /agent/claim-check, /health
└── mcp/                   Stdio MCP server + accession provenance governance
evaluation/                Offline IR + oracle + answer evaluation harness
landing/                   Bilingual Evidence Console & Agent Lab (corpcheck.liangyue.site)
tests/                     Unit and workflow tests
```

## Documentation

- **MCP reference, sample session & experiment log**: [docs/EVALUATION_AND_MCP.md](docs/EVALUATION_AND_MCP.md)
- **Deployment & safety gates**: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
- **Interview demo runbook**: [docs/INTERVIEW_DEMO.md](docs/INTERVIEW_DEMO.md)
- **AuditOps agent roadmap**: [docs/AUDITOPS_AGENT_ROADMAP.md](docs/AUDITOPS_AGENT_ROADMAP.md)
- **Upgrade & Hugging Face release plans**: [docs/CORPCHECK_UPGRADE_PLAN.md](docs/CORPCHECK_UPGRADE_PLAN.md) · [docs/HUGGING_FACE_RELEASE.md](docs/HUGGING_FACE_RELEASE.md)
