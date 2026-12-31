"""PostgreSQL connection management and idempotent pgvector schema setup."""

from __future__ import annotations

import os
from collections.abc import Generator
from contextlib import contextmanager
from urllib.parse import quote_plus

from agentic_mesh_api.rag.embeddings import EMBEDDING_DIM

SCHEMA_STATEMENTS: tuple[str, ...] = (
    "CREATE EXTENSION IF NOT EXISTS vector;",
    """
    CREATE TABLE IF NOT EXISTS customers (
        id BIGSERIAL PRIMARY KEY,
        customer_code TEXT NOT NULL UNIQUE,
        name TEXT NOT NULL,
        parent_customer_id BIGINT REFERENCES customers(id) ON DELETE SET NULL,
        address TEXT NOT NULL,
        phone TEXT NOT NULL,
        contact_name TEXT NOT NULL,
        contact_email TEXT,
        credit_limit NUMERIC(14, 2) NOT NULL DEFAULT 0,
        payment_rating TEXT NOT NULL DEFAULT 'standard',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS shipments (
        id BIGSERIAL PRIMARY KEY,
        shipment_number TEXT NOT NULL UNIQUE,
        customer_id BIGINT NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
        ship_date DATE NOT NULL,
        delivery_date DATE,
        status TEXT NOT NULL,
        carrier TEXT,
        origin TEXT,
        destination TEXT,
        notes TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS invoices (
        id BIGSERIAL PRIMARY KEY,
        invoice_number TEXT NOT NULL UNIQUE,
        customer_id BIGINT NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
        shipment_id BIGINT NOT NULL REFERENCES shipments(id) ON DELETE RESTRICT,
        amount_due NUMERIC(14, 2) NOT NULL,
        amount_paid NUMERIC(14, 2) NOT NULL DEFAULT 0,
        currency TEXT NOT NULL DEFAULT 'USD',
        issue_date DATE NOT NULL,
        due_date DATE NOT NULL,
        payment_terms TEXT NOT NULL,
        status TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );
    """,
    f"""
    CREATE TABLE IF NOT EXISTS customer_embeddings (
        id BIGSERIAL PRIMARY KEY,
        customer_id BIGINT NOT NULL REFERENCES customers(id) ON DELETE CASCADE,
        note_key TEXT NOT NULL,
        content TEXT NOT NULL,
        embedding vector({EMBEDDING_DIM}) NOT NULL,
        UNIQUE (customer_id, note_key)
    );
    """,
    f"""
    CREATE TABLE IF NOT EXISTS shipment_embeddings (
        id BIGSERIAL PRIMARY KEY,
        shipment_id BIGINT NOT NULL REFERENCES shipments(id) ON DELETE CASCADE,
        note_key TEXT NOT NULL,
        content TEXT NOT NULL,
        embedding vector({EMBEDDING_DIM}) NOT NULL,
        UNIQUE (shipment_id, note_key)
    );
    """,
    f"""
    CREATE TABLE IF NOT EXISTS invoice_embeddings (
        id BIGSERIAL PRIMARY KEY,
        invoice_id BIGINT NOT NULL REFERENCES invoices(id) ON DELETE CASCADE,
        note_key TEXT NOT NULL,
        content TEXT NOT NULL,
        embedding vector({EMBEDDING_DIM}) NOT NULL,
        UNIQUE (invoice_id, note_key)
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_customer_embeddings_cosine
        ON customer_embeddings USING hnsw (embedding vector_cosine_ops);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_shipment_embeddings_cosine
        ON shipment_embeddings USING hnsw (embedding vector_cosine_ops);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_invoice_embeddings_cosine
        ON invoice_embeddings USING hnsw (embedding vector_cosine_ops);
    """,
)


def get_dsn() -> str:
    """Build a PostgreSQL DSN from environment variables."""
    dsn = (os.getenv("POSTGRES_URL") or os.getenv("DATABASE_URL") or "").strip()
    if dsn:
        return dsn

    host = os.getenv("POSTGRES_HOST", "localhost").strip() or "localhost"
    port_raw = os.getenv("POSTGRES_PORT", "5432").strip() or "5432"
    try:
        port = int(port_raw)
    except ValueError as exc:
        raise ValueError("POSTGRES_PORT must be a valid integer") from exc

    db = os.getenv("POSTGRES_DB", "agentic_mesh").strip() or "agentic_mesh"
    user = os.getenv("POSTGRES_USER", "app").strip() or "app"
    password = os.getenv("POSTGRES_PASSWORD", "app")

    return (
        f"postgresql://{quote_plus(user)}:{quote_plus(password)}"
        f"@{host}:{port}/{quote_plus(db)}"
    )


@contextmanager
def get_connection(*, register_vec: bool = True) -> Generator[object]:
    """Open a PostgreSQL connection using psycopg and optionally register pgvector."""
    import psycopg
    from psycopg.rows import dict_row

    dsn = get_dsn()
    connect_timeout = int(os.getenv("POSTGRES_CONNECT_TIMEOUT", "10"))
    with psycopg.connect(dsn, connect_timeout=connect_timeout, row_factory=dict_row) as conn:
        if register_vec:
            from pgvector.psycopg import register_vector

            register_vector(conn)
        yield conn


def init_db(conn: object | None = None) -> None:
    """Idempotently enable pgvector and create AR tables and vector indexes."""
    if conn is not None:
        _apply_schema(conn)
        return

    with get_connection(register_vec=False) as managed_conn:
        _apply_schema(managed_conn)


def _apply_schema(conn: object) -> None:
    with conn.cursor() as cur:
        for statement in SCHEMA_STATEMENTS:
            cur.execute(statement)
    conn.commit()
