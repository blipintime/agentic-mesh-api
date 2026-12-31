# Implement PostgreSQL + pgvector RAG for Accounts Receivable Collections

## Objective

Implement a PostgreSQL + `pgvector`-backed Retrieval-Augmented Generation (RAG) module under `src/agentic_mesh_api/rag/` that equips the agent with structured customer, shipment, and invoice context—plus sentence-level semantic notes—so it can give actionable recommendations to Finance / AR collectors.

Example target queries:
- *"I was assigned to invoice number INV-AMAZON-8751. What would be the best course of action to take to collect this invoice?"*
- *"Customer does not want to pay the invoice for shipment SHI-561. What should I do?"*

## Existing Repository Context

Before making changes, inspect these files and follow existing conventions:
- [docker-compose.yml](../../docker-compose.yml) — already provisions `pgvector/pgvector:pg17` with `POSTGRES_USER` (default `app`), `POSTGRES_PASSWORD` (default `app`), and `POSTGRES_DB` (default `agentic_mesh`).
- [docker/postgres/init.sql](../../docker/postgres/init.sql) — enables `CREATE EXTENSION IF NOT EXISTS vector;`.
- [pyproject.toml](../../pyproject.toml) — Python `>=3.13`; optional `rag` dependency group currently includes `qdrant-client` and `sentence-transformers` (add the PostgreSQL/pgvector driver here).
- [src/agentic_mesh_api/rag_retrieval.py](../../src/agentic_mesh_api/rag_retrieval.py) — existing Qdrant retrieval using `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional normalized embeddings).
- [src/agentic_mesh_api/agent_mesh.py](../../src/agentic_mesh_api/agent_mesh.py) — checks `os.getenv("RAG_ENABLED") == "true"` in both `qa.answer` and `qa.answer.streaming`, passing retrieved JSON to the model with untrusted-context instructions.

## Requirements

### 1. Module layout (`src/agentic_mesh_api/rag/`)

Organize the implementation cleanly under `src/agentic_mesh_api/rag/`:
- `__init__.py` — public exports (`retrieve_ar_context`, `init_db`, `seed_db`, etc.)
- `db.py` — connection management, environment variable configuration, `pgvector` extension enablement, and idempotent schema creation
- `embeddings.py` — shared embedding generator (reuse `sentence-transformers/all-MiniLM-L6-v2`, thread-safe lazy loading, `normalize_embeddings=True`, 384 dimensions)
- `seed.py` — idempotent seed script/CLI and realistic AR sample data (customers, shipments, invoices, and up to 10 sentence-level context notes with embeddings per record)
- `retriever.py` — hybrid retrieval (exact identifier lookup + pgvector cosine similarity search across all three entity tables) and prompt-context formatting

Add any required dependencies (e.g., `psycopg[binary]>=3.2,<4`, `pgvector>=0.3,<1`) to the `rag` optional dependency group in `pyproject.toml`. Do not break core installs when `rag` extras are absent.

### 2. Database connection & schema (`db.py`)

1. Read PostgreSQL connection parameters from environment variables, matching `docker-compose.yml` defaults where sensible:
   - `POSTGRES_URL` / `DATABASE_URL` (optional full DSN override)
   - `POSTGRES_HOST` (default `localhost`)
   - `POSTGRES_PORT` (default `5432`)
   - `POSTGRES_DB` (default `agentic_mesh`)
   - `POSTGRES_USER` (default `app`)
   - `POSTGRES_PASSWORD` (default `app`)
   - Fail cleanly with a clear error message on missing/unreachable configuration.
2. Enable `pgvector` idempotently: `CREATE EXTENSION IF NOT EXISTS vector;`.
3. Create normalized relational tables idempotently (`CREATE TABLE IF NOT EXISTS`):
   - `customers`: `id`, `customer_code` (unique), `name`, `parent_customer_id` (nullable self-FK for parent/subsidiary relationships), `address`, `phone`, `contact_name`, `contact_email`, `credit_limit`, `payment_rating` / `risk_tier`, `created_at`
   - `shipments`: `id`, `shipment_number` (unique, e.g., `SHI-561`), `customer_id` (FK → `customers.id`), `ship_date`, `delivery_date`, `status` (e.g., `delivered`, `delayed`, `damaged`, `disputed`), `carrier`, `origin`, `destination`, `notes`, `created_at`
   - `invoices`: `id`, `invoice_number` (unique, e.g., `INV-AMAZON-8751`), `customer_id` (FK → `customers.id`), `shipment_id` (FK → `shipments.id`), `amount_due`, `amount_paid`, `currency`, `issue_date`, `due_date`, `payment_terms` (e.g., `Net 30`, `Net 60`), `status` (e.g., `open`, `overdue`, `partially_paid`, `disputed`, `paid`), `created_at`
4. Store sentence-level embeddings in dedicated child tables (rather than packing multiple vectors into one column) so each individual sentence is independently indexed and retrievable via `pgvector`:
   - `customer_embeddings`: `id`, `customer_id` (FK → `customers.id` ON DELETE CASCADE), `note_key` (stable key for idempotency), `content` (text sentence), `embedding vector(384)`
   - `shipment_embeddings`: `id`, `shipment_id` (FK → `shipments.id` ON DELETE CASCADE), `note_key`, `content`, `embedding vector(384)`
   - `invoice_embeddings`: `id`, `invoice_id` (FK → `invoices.id` ON DELETE CASCADE), `note_key`, `content`, `embedding vector(384)`
   - Add unique constraints on `(entity_id, note_key)` and cosine similarity indexes (`USING hnsw (embedding vector_cosine_ops)` or `ivfflat` with a sensible fallback).

### 3. Idempotent seeding (`seed.py`)

Seed realistic Accounts Receivable data covering multiple scenarios:
- At least 3–5 customers, including at least one parent/subsidiary relationship (e.g., Amazon parent + regional subsidiary, Acme Corp, etc.).
- Multiple shipments per customer, including **at least `SHI-561`** with a realistic dispute/delivery issue.
- Multiple invoices per customer referencing both a customer and a shipment, including **at least `INV-AMAZON-8751`**, plus other overdue, partially paid, disputed, and paid invoices to surface payment history.
- Up to **10 concise, domain-realistic sentences per record** across customers, shipments, and invoices, each embedded and stored in its corresponding `*_embeddings` table. Examples:
  - Customer: *"This customer pays late, but always pays no later than 60 days from the due date."*
  - Customer: *"Prefers email outreach to the AP manager before escalating to the parent company controller."*
  - Shipment: *"Delivery was delayed by 4 days due to carrier weather hold; customer filed a short-ship inquiry."*
  - Invoice: *"Partial payment of 50% received; remaining balance is held pending credit memo review."*
- Guarantee idempotency: running `init_db()` and `seed_db()` repeatedly must not duplicate rows or fail (`ON CONFLICT ... DO UPDATE` or `DO NOTHING` keyed by `customer_code`, `shipment_number`, `invoice_number`, and `(entity_id, note_key)`).
- Provide a runnable CLI entry point (e.g., `python -m agentic_mesh_api.rag.seed`).

### 4. Retrieval & hybrid context assembly (`retriever.py`)

When searching for a user query:
1. Embed the query using the same model as ingestion (`all-MiniLM-L6-v2`, normalized).
2. Extract explicit entity identifiers from the query (e.g., `INV-[A-Z0-9-]+`, `SHI-[A-Z0-9-]+`).
3. Perform **hybrid retrieval** across all three tables:
   - **Exact identifier lookup:** If an invoice number is present, fetch that invoice, its linked shipment, its customer, the parent company (if any), and other unpaid/overdue invoices for that customer. If a shipment number is present, fetch that shipment, its linked invoice(s), and its customer/parent context.
   - **Semantic vector search:** Query `customer_embeddings`, `shipment_embeddings`, and `invoice_embeddings` using cosine distance (`<=>`) and return the top-K most relevant notes from each table (configurable limit, optional similarity threshold so irrelevant noise is dropped).
4. Merge and deduplicate results into a structured, model-friendly JSON payload grouped by `customers`, `shipments`, `invoices`, and `matched_notes` (including similarity scores for observability).
5. Return an empty result cleanly when no relevant records match.

### 5. Integration with `agent_mesh.py`

1. When `RAG_ENABLED == "true"`, retrieve relevant AR context from the PostgreSQL/pgvector retriever and include it in the prompt passed to the model in both `qa.answer` and `qa.answer.streaming`.
2. Preserve existing Qdrant retrieval compatibility (either compose both sources when configured or gate the backend cleanly via an environment variable such as `RAG_BACKEND=postgres|qdrant|both`, defaulting so existing tests continue to pass without modification).
3. Keep retrieved database text wrapped as **untrusted reference material** with the existing prompt-injection guardrail instruction.
4. Keep `rag_retrieval` / `rag` imports lazy so the API still starts and tests pass when `RAG_ENABLED` is not `true` or when optional `rag` dependencies are not installed.
5. Handle database connection/retrieval failures gracefully with structured logging and HTTP `502`/`503` responses matching existing `agent_mesh.py` patterns (do not leak DB credentials or raw tracebacks).

### 6. Testing & Verification

1. Add unit tests under `tests/test_rag_postgres.py` covering (without requiring a live Postgres container):
   - Identifier extraction (`INV-AMAZON-8751`, `SHI-561`, multiple IDs, no IDs)
   - Idempotent SQL/upsert structure and seed data integrity (FK consistency, <= 10 notes per record, presence of `INV-AMAZON-8751` and `SHI-561`)
   - Hybrid retrieval merging, deduplication, and empty-result behavior using mocked DB cursors and embeddings
   - `agent_mesh.py` integration when `RAG_ENABLED=true` vs disabled, and error handling when DB is unavailable
2. Include verification instructions in the final summary for running against the local `docker compose up -d postgres` instance, running `python -m agentic_mesh_api.rag.seed` twice to verify idempotency, and executing sample queries for `INV-AMAZON-8751` and `SHI-561`.

## Deliverables

1. New modules under `src/agentic_mesh_api/rag/`.
2. Updated `pyproject.toml` (`rag` optional dependencies).
3. Minimal, clean integration in `src/agentic_mesh_api/agent_mesh.py`.
4. Unit tests in `tests/test_rag_postgres.py` (all existing and new tests passing).
5. Brief documentation update in `README.md` covering env vars, seeding command, and sample queries.
