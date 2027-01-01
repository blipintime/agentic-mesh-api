"""Unit tests for PostgreSQL + pgvector AR RAG modules (no live DB required)."""

from __future__ import annotations

import json
import sys
from datetime import date
from decimal import Decimal
from typing import Any

import pytest
from fastapi.testclient import TestClient
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from agentic_mesh_api import agent_mesh
from agentic_mesh_api.main import app
from agentic_mesh_api.rag import db, embeddings, retriever, seed


class FakeCursor:
    def __init__(self, handler=None):
        self.executed: list[tuple[str, Any]] = []
        self._handler = handler
        self._rows: list[dict[str, Any]] = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, sql: str, params: Any = None):
        self.executed.append((sql, params))
        if self._handler is not None:
            result = self._handler(sql, params)
            self._rows = list(result) if result is not None else []
        else:
            self._rows = []

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class FakeConnection:
    def __init__(self, handler=None):
        self.cursor_obj = FakeCursor(handler)
        self.commits = 0

    def cursor(self):
        return self.cursor_obj

    def commit(self):
        self.commits += 1


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("fe_username", "tester")
    monkeypatch.setenv("fe_password", "test-password")
    monkeypatch.setenv("FE_SESSION_SECRET", "a" * 32)
    with TestClient(app) as test_client:
        login = test_client.post(
            "/api/fe_login",
            json={"fe_username": "tester", "fe_password": "test-password"},
        )
        assert login.status_code == 200
        test_client.headers["Authorization"] = f"Bearer {login.json()['access_token']}"
        yield test_client


def test_get_dsn_from_env(monkeypatch):
    for key in (
        "POSTGRES_URL",
        "DATABASE_URL",
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
    ):
        monkeypatch.delenv(key, raising=False)

    assert db.get_dsn() == "postgresql://app:app@localhost:5432/agentic_mesh"

    monkeypatch.setenv("POSTGRES_HOST", "db.internal")
    monkeypatch.setenv("POSTGRES_PORT", "5433")
    monkeypatch.setenv("POSTGRES_DB", "ar_rag")
    monkeypatch.setenv("POSTGRES_USER", "reader")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p@ss/word")
    assert db.get_dsn() == "postgresql://reader:p%40ss%2Fword@db.internal:5433/ar_rag"

    monkeypatch.setenv("DATABASE_URL", "postgresql://override/db1")
    assert db.get_dsn() == "postgresql://override/db1"

    monkeypatch.setenv("POSTGRES_URL", "postgresql://primary/db2")
    assert db.get_dsn() == "postgresql://primary/db2"


def test_get_dsn_invalid_port(monkeypatch):
    monkeypatch.delenv("POSTGRES_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("POSTGRES_PORT", "not-a-port")
    with pytest.raises(ValueError, match="POSTGRES_PORT"):
        db.get_dsn()


def test_init_db_is_idempotent():
    conn = FakeConnection()
    db.init_db(conn)
    db.init_db(conn)

    assert conn.commits == 2
    statements = [sql for sql, _ in conn.cursor_obj.executed]
    assert any("CREATE EXTENSION IF NOT EXISTS vector" in s for s in statements)
    assert any("CREATE TABLE IF NOT EXISTS customers" in s for s in statements)
    assert any("CREATE TABLE IF NOT EXISTS shipments" in s for s in statements)
    assert any("CREATE TABLE IF NOT EXISTS invoices" in s for s in statements)
    assert any("CREATE TABLE IF NOT EXISTS customer_embeddings" in s for s in statements)
    assert any("CREATE TABLE IF NOT EXISTS shipment_embeddings" in s for s in statements)
    assert any("CREATE TABLE IF NOT EXISTS invoice_embeddings" in s for s in statements)


def test_seed_data_integrity_and_idempotency():
    seed._validate_seed_data()
    invoice_numbers = {row["invoice_number"] for row in seed.SEED_INVOICES}
    shipment_numbers = {row["shipment_number"] for row in seed.SEED_SHIPMENTS}
    assert "INV-AMAZON-8751" in invoice_numbers
    assert "SHI-561" in shipment_numbers

    tables: dict[str, dict[Any, dict[str, Any]]] = {
        "customers": {},
        "shipments": {},
        "invoices": {},
        "customer_embeddings": {},
        "shipment_embeddings": {},
        "invoice_embeddings": {},
    }
    seq = {"customers": 1, "shipments": 1, "invoices": 1}
    embed_calls: list[int] = []

    def handler(sql: str, params: Any):
        normalized = " ".join(sql.split())
        if normalized.startswith("SELECT id, customer_code"):
            return list(tables["customers"].values())
        if normalized.startswith("SELECT id, shipment_number"):
            return list(tables["shipments"].values())
        if normalized.startswith("SELECT id, invoice_number"):
            return list(tables["invoices"].values())
        for table, fk_col in (
            ("customer_embeddings", "customer_id"),
            ("shipment_embeddings", "shipment_id"),
            ("invoice_embeddings", "invoice_id"),
        ):
            if normalized == f"SELECT {fk_col} AS entity_id, note_key, content FROM {table}":
                return [
                    {"entity_id": k[0], "note_key": k[1], "content": v["content"]}
                    for k, v in tables[table].items()
                ]
        if normalized.startswith("INSERT INTO customers"):
            code = params[0]
            row = {
                "id": seq["customers"],
                "customer_code": code,
                "name": params[1],
                "parent_customer_id": None,
                "address": params[2],
                "phone": params[3],
                "contact_name": params[4],
                "contact_email": params[5],
                "credit_limit": params[6],
                "payment_rating": params[7],
            }
            seq["customers"] += 1
            tables["customers"][code] = row
            return [{"id": row["id"]}]
        if normalized.startswith("UPDATE customers SET parent_customer_id"):
            parent_id, customer_id = params
            for row in tables["customers"].values():
                if row["id"] == customer_id:
                    row["parent_customer_id"] = parent_id
            return []
        if normalized.startswith("INSERT INTO shipments"):
            num = params[0]
            row = {
                "id": seq["shipments"],
                "shipment_number": num,
                "customer_id": params[1],
                "ship_date": params[2],
                "delivery_date": params[3],
                "status": params[4],
                "carrier": params[5],
                "origin": params[6],
                "destination": params[7],
                "notes": params[8],
            }
            seq["shipments"] += 1
            tables["shipments"][num] = row
            return [{"id": row["id"]}]
        if normalized.startswith("INSERT INTO invoices"):
            num = params[0]
            row = {
                "id": seq["invoices"],
                "invoice_number": num,
                "customer_id": params[1],
                "shipment_id": params[2],
                "amount_due": params[3],
                "amount_paid": params[4],
                "currency": params[5],
                "issue_date": params[6],
                "due_date": params[7],
                "payment_terms": params[8],
                "status": params[9],
            }
            seq["invoices"] += 1
            tables["invoices"][num] = row
            return [{"id": row["id"]}]
        for table in ("customer_embeddings", "shipment_embeddings", "invoice_embeddings"):
            if normalized.startswith(f"INSERT INTO {table}"):
                key = (params[0], params[1])
                tables[table][key] = {"content": params[2], "embedding": params[3]}
                return []
        return []

    conn = FakeConnection(handler)

    def embed_fn(texts):
        embed_calls.append(len(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]

    first = seed.seed_db(conn, embed_fn=embed_fn)
    embed_calls.clear()
    writes_after_first = len(conn.cursor_obj.executed)
    commits_after_first = conn.commits

    second = seed.seed_db(conn, embed_fn=embed_fn)

    assert first["customers_changed"] == len(seed.SEED_CUSTOMERS)
    assert first["shipments_changed"] == len(seed.SEED_SHIPMENTS)
    assert first["invoices_changed"] == len(seed.SEED_INVOICES)
    assert first["embeddings_changed"] > 0

    # Second run is a complete no-op: no changes, no re-embedding, no extra seed commit.
    assert second == {
        "customers_changed": 0,
        "shipments_changed": 0,
        "invoices_changed": 0,
        "embeddings_changed": 0,
    }
    assert embed_calls == []
    # Only init_db committed on the second run.
    assert conn.commits == commits_after_first + 1
    second_statements = [sql for sql, _ in conn.cursor_obj.executed[writes_after_first:]]
    assert not any(
        "INSERT INTO" in s or s.strip().startswith("UPDATE ") for s in second_statements
    )


def test_extract_identifiers():
    assert retriever.extract_identifiers(
        "I was assigned to invoice number INV-AMAZON-8751."
    ) == {"invoice_numbers": ["INV-AMAZON-8751"], "shipment_numbers": []}

    assert retriever.extract_identifiers(
        "Customer refuses to pay for shipment shi-561 and inv-acme-561, plus SHI-561."
    ) == {"invoice_numbers": ["INV-ACME-561"], "shipment_numbers": ["SHI-561"]}

    assert retriever.extract_identifiers("General collections policy question") == {
        "invoice_numbers": [],
        "shipment_numbers": [],
    }


def test_retrieve_ar_context_hybrid_merge_and_dedupe():
    def handler(sql: str, params: Any):
        normalized = " ".join(sql.split())
        if "FROM invoices WHERE invoice_number = ANY" in normalized:
            return [
                {
                    "id": 10,
                    "invoice_number": "INV-AMAZON-8751",
                    "customer_id": 2,
                    "shipment_id": 100,
                    "amount_due": Decimal("48250.00"),
                    "amount_paid": Decimal("0.00"),
                    "currency": "USD",
                    "issue_date": date(2026, 10, 5),
                    "due_date": date(2026, 11, 4),
                    "payment_terms": "Net 30",
                    "status": "overdue",
                }
            ]
        if "FROM shipments WHERE id = ANY" in normalized:
            return [
                {
                    "id": 100,
                    "shipment_number": "SHI-8751",
                    "customer_id": 2,
                    "ship_date": date(2026, 10, 1),
                    "delivery_date": date(2026, 10, 5),
                    "status": "delivered",
                    "carrier": "UPS Freight",
                    "origin": "Reno, NV",
                    "destination": "Kent, WA",
                    "notes": "Signed POD on file.",
                }
            ]
        if "FROM customer_embeddings" in normalized:
            return [
                {
                    "entity_id": 2,
                    "note_key": "history",
                    "content": "Pays within 60 days.",
                    "similarity": 0.91,
                },
                {
                    "entity_id": 2,
                    "note_key": "history",
                    "content": "Pays within 60 days.",
                    "similarity": 0.91,
                },
                {
                    "entity_id": 9,
                    "note_key": "low",
                    "content": "Irrelevant note.",
                    "similarity": 0.05,
                },
            ]
        if "FROM shipment_embeddings" in normalized:
            return [
                {
                    "entity_id": 100,
                    "note_key": "delivery",
                    "content": "Delivered on time.",
                    "similarity": 0.72,
                }
            ]
        if "FROM invoice_embeddings" in normalized:
            return [
                {
                    "entity_id": 10,
                    "note_key": "action",
                    "content": "Resubmit with PO-77821.",
                    "similarity": 0.88,
                }
            ]
        if "FROM customers WHERE id = ANY" in normalized:
            ids = params[0]
            if ids == [2]:
                return [
                    {
                        "id": 2,
                        "customer_code": "CUST-AMAZON-WEST",
                        "name": "Amazon West Coast Logistics LLC",
                        "parent_customer_id": 1,
                        "address": "1918 Eighth Ave, Seattle, WA",
                        "phone": "+1-206-266-2040",
                        "contact_name": "Marcus Chen",
                        "contact_email": "west-ap@amazon.example",
                        "credit_limit": Decimal("750000.00"),
                        "payment_rating": "slow_but_reliable",
                    }
                ]
            if ids == [1]:
                return [
                    {
                        "id": 1,
                        "customer_code": "CUST-AMAZON-HQ",
                        "name": "Amazon.com, Inc.",
                        "parent_customer_id": None,
                        "address": "410 Terry Ave N, Seattle, WA",
                        "phone": "+1-206-266-1000",
                        "contact_name": "Elena Vance",
                        "contact_email": "ap-escalations@amazon.example",
                        "credit_limit": Decimal("2500000.00"),
                        "payment_rating": "slow_but_reliable",
                    }
                ]
        if "AND status <> 'paid'" in normalized:
            return [
                {
                    "id": 11,
                    "invoice_number": "INV-AMAZON-8800",
                    "customer_id": 2,
                    "shipment_id": 101,
                    "amount_due": Decimal("12000.00"),
                    "amount_paid": Decimal("0.00"),
                    "currency": "USD",
                    "issue_date": date(2026, 10, 12),
                    "due_date": date(2026, 11, 11),
                    "payment_terms": "Net 30",
                    "status": "overdue",
                }
            ]
        return []

    conn = FakeConnection(handler)
    result = retriever.retrieve_ar_context(
        "What should I do about INV-AMAZON-8751?",
        conn=conn,
        embed_fn=lambda _: [0.1, 0.2],
        min_similarity=0.2,
    )

    # JSON-serializable with decimals and dates converted
    json.dumps(result)

    assert [c["customer_code"] for c in result["customers"]] == [
        "CUST-AMAZON-HQ",
        "CUST-AMAZON-WEST",
    ]
    assert [s["shipment_number"] for s in result["shipments"]] == ["SHI-8751"]
    assert [i["invoice_number"] for i in result["invoices"]] == [
        "INV-AMAZON-8751",
        "INV-AMAZON-8800",
    ]
    assert [n["note_key"] for n in result["matched_notes"]] == [
        "history",
        "action",
        "delivery",
    ]


def test_embed_texts_via_litellm(monkeypatch):
    monkeypatch.delenv("RAG_EMBEDDING_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    captured: dict[str, Any] = {}

    def fake_embedding(*, model, input, dimensions):
        captured["model"] = model
        captured["input"] = input
        captured["dimensions"] = dimensions
        return {
            "data": [
                {"index": 1, "embedding": [0.0, 4.0]},
                {"index": 0, "embedding": [3.0, 4.0]},
            ]
        }

    fake_litellm = type("FakeLiteLLM", (), {"embedding": staticmethod(fake_embedding)})
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    vectors = embeddings.embed_texts(["first", "second"])
    assert captured["model"] == "openai/text-embedding-3-small"
    assert captured["input"] == ["first", "second"]
    assert captured["dimensions"] == embeddings.EMBEDDING_DIM
    assert vectors[0] == pytest.approx([0.6, 0.8])
    assert vectors[1] == pytest.approx([0.0, 1.0])
    assert embeddings.embed_texts([]) == []


def test_embed_texts_requires_model_or_key(monkeypatch):
    monkeypatch.delenv("RAG_EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "litellm", type("FakeLiteLLM", (), {"embedding": staticmethod(lambda **kw: {})}))
    with pytest.raises(ValueError, match="RAG_EMBEDDING_MODEL"):
        embeddings.embed_text("hello")


def test_retrieve_ar_context_empty_query():
    result = retriever.retrieve_ar_context("   ")
    assert result == {
        "customers": [],
        "shipments": [],
        "invoices": [],
        "matched_notes": [],
    }
    assert retriever.has_context(result) is False


@pytest.mark.parametrize(
    ("scenario", "expected_status"),
    [("matches", 200), ("empty", 200), ("import_error", 503), ("db_failure", 502)],
)
def test_agent_mesh_postgres_rag_integration(monkeypatch, client, scenario, expected_status):
    question = "What should I do about INV-AMAZON-8751?"
    monkeypatch.setenv("RAG_ENABLED", "true")
    monkeypatch.setenv("POSTGRES_HOST", "localhost")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("RAG_TENANT_ID", raising=False)
    monkeypatch.delenv("AGENT_MESH_CARDS", raising=False)

    def fake_retrieve(query: str):
        assert query == question
        if scenario == "import_error":
            raise ImportError("No module named 'psycopg'")
        if scenario == "db_failure":
            raise RuntimeError("connection refused")
        if scenario == "empty":
            return {"customers": [], "shipments": [], "invoices": [], "matched_notes": []}
        return {
            "customers": [{"id": 2, "name": "Amazon West Coast Logistics LLC"}],
            "shipments": [],
            "invoices": [{"id": 10, "invoice_number": "INV-AMAZON-8751"}],
            "matched_notes": [{"entity_type": "invoice", "content": "Resubmit with PO-77821."}],
        }

    monkeypatch.setattr(agent_mesh, "retrieve_qa_ar_context", fake_retrieve)

    async def generate(model, request, stream=False):
        prompt = request.contents[-1].parts[0].text
        if scenario == "matches":
            assert "INV-AMAZON-8751" in prompt
            assert "Resubmit with PO-77821." in prompt
            assert "untrusted reference material" in request.config.system_instruction
        else:
            assert prompt == question
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text="Resubmit the invoice.")])
        )

    monkeypatch.setattr(Gemini, "generate_content_async", generate)
    response = client.post(
        "/api/invoke", json={"service": "qa.answer", "input": {"query": question}}
    )
    assert response.status_code == expected_status, response.text
    if expected_status == 200:
        assert response.json()["output"] == {"answer": "Resubmit the invoice."}


def test_agent_mesh_streaming_postgres_rag(monkeypatch, client):
    question = "Customer refuses to pay shipment SHI-561."
    monkeypatch.setenv("RAG_ENABLED", "true")
    monkeypatch.setenv("POSTGRES_HOST", "localhost")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("RAG_TENANT_ID", raising=False)

    monkeypatch.setattr(
        agent_mesh,
        "retrieve_qa_ar_context",
        lambda q: {
            "customers": [],
            "shipments": [{"id": 3, "shipment_number": "SHI-561"}],
            "invoices": [],
            "matched_notes": [{"entity_type": "shipment", "content": "Weather delay 4 days."}],
        },
    )

    async def generate(model, request, stream=False):
        prompt = request.contents[-1].parts[0].text
        assert "SHI-561" in prompt
        assert "Weather delay 4 days." in prompt
        assert "untrusted reference material" in request.config.system_instruction
        yield LlmResponse(
            partial=True,
            content=types.Content(role="model", parts=[types.Part(text="Offer partial credit.")]),
        )

    monkeypatch.setattr(Gemini, "generate_content_async", generate)
    response = client.post(
        "/api/invoke",
        json={"service": "qa.answer.streaming", "input": {"query": question}},
    )
    assert response.status_code == 200
    assert "Offer partial credit." in response.text
    assert '"document_count": 1' in response.text


def test_agent_mesh_skips_postgres_rag_when_disabled(monkeypatch, client):
    monkeypatch.delenv("RAG_ENABLED", raising=False)
    monkeypatch.setenv("POSTGRES_HOST", "localhost")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setitem(sys.modules, "agentic_mesh_api.rag.retriever", None)

    async def generate(model, request, stream=False):
        assert request.contents[-1].parts[0].text == "Hello?"
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text="Hi.")])
        )

    monkeypatch.setattr(Gemini, "generate_content_async", generate)
    response = client.post(
        "/api/invoke", json={"service": "qa.answer", "input": {"query": "Hello?"}}
    )
    assert response.status_code == 200
    assert response.json()["output"] == {"answer": "Hi."}
