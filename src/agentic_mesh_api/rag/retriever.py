"""Hybrid AR context retrieval using exact ID lookup and pgvector cosine search."""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from agentic_mesh_api.rag.db import get_connection
from agentic_mesh_api.rag.embeddings import embed_text

INVOICE_ID_PATTERN = re.compile(r"\bINV-[A-Z0-9]+(?:-[A-Z0-9]+)*\b", re.IGNORECASE)
SHIPMENT_ID_PATTERN = re.compile(r"\bSHI-[A-Z0-9]+(?:-[A-Z0-9]+)*\b", re.IGNORECASE)


def extract_identifiers(question: str) -> dict[str, list[str]]:
    """Extract normalized invoice and shipment identifiers from a natural-language query."""
    invoices = sorted({m.group(0).upper() for m in INVOICE_ID_PATTERN.finditer(question)})
    shipments = sorted({m.group(0).upper() for m in SHIPMENT_ID_PATTERN.finditer(question)})
    return {"invoice_numbers": invoices, "shipment_numbers": shipments}


def _json_safe(row: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, (date, datetime)):
            cleaned[key] = value.isoformat()
        elif isinstance(value, Decimal):
            cleaned[key] = float(value)
        else:
            cleaned[key] = value
    return cleaned


def retrieve_ar_context(
    question: str,
    *,
    top_k_per_table: int = 4,
    min_similarity: float = 0.2,
    conn: object | None = None,
    embed_fn: Any = None,
) -> dict[str, Any]:
    """Retrieve structured customer, shipment, invoice, and semantic note context for a query."""
    if not question or not question.strip():
        return _empty_context()

    if embed_fn is None:
        embed_fn = embed_text
    query_vector = embed_fn(question)
    identifiers = extract_identifiers(question)

    if conn is not None:
        return _query_context(
            conn,
            query_vector=query_vector,
            identifiers=identifiers,
            top_k_per_table=top_k_per_table,
            min_similarity=min_similarity,
        )

    with get_connection(register_vec=True) as managed_conn:
        return _query_context(
            managed_conn,
            query_vector=query_vector,
            identifiers=identifiers,
            top_k_per_table=top_k_per_table,
            min_similarity=min_similarity,
        )


def _empty_context() -> dict[str, Any]:
    return {
        "customers": [],
        "shipments": [],
        "invoices": [],
        "matched_notes": [],
    }


def _query_context(
    conn: object,
    *,
    query_vector: list[float],
    identifiers: dict[str, list[str]],
    top_k_per_table: int,
    min_similarity: float,
) -> dict[str, Any]:
    customers_by_id: dict[int, dict[str, Any]] = {}
    shipments_by_id: dict[int, dict[str, Any]] = {}
    invoices_by_id: dict[int, dict[str, Any]] = {}
    matched_notes: list[dict[str, Any]] = []
    seen_notes: set[tuple[str, int, str]] = set()

    with conn.cursor() as cur:
        # 1. Exact identifier lookups
        if identifiers["invoice_numbers"]:
            cur.execute(
                """
                SELECT id, invoice_number, customer_id, shipment_id, amount_due, amount_paid,
                       currency, issue_date, due_date, payment_terms, status
                FROM invoices
                WHERE invoice_number = ANY(%s)
                """,
                (identifiers["invoice_numbers"],),
            )
            for row in cur.fetchall():
                invoices_by_id[row["id"]] = _json_safe(row)

        if identifiers["shipment_numbers"]:
            cur.execute(
                """
                SELECT id, shipment_number, customer_id, ship_date, delivery_date,
                       status, carrier, origin, destination, notes
                FROM shipments
                WHERE shipment_number = ANY(%s)
                """,
                (identifiers["shipment_numbers"],),
            )
            for row in cur.fetchall():
                shipments_by_id[row["id"]] = _json_safe(row)

        # Expand invoice <-> shipment links
        linked_shipment_ids = {
            inv["shipment_id"] for inv in invoices_by_id.values() if inv.get("shipment_id")
        } - set(shipments_by_id)
        if linked_shipment_ids:
            cur.execute(
                """
                SELECT id, shipment_number, customer_id, ship_date, delivery_date,
                       status, carrier, origin, destination, notes
                FROM shipments
                WHERE id = ANY(%s)
                """,
                (sorted(linked_shipment_ids),),
            )
            for row in cur.fetchall():
                shipments_by_id[row["id"]] = _json_safe(row)

        if shipments_by_id:
            cur.execute(
                """
                SELECT id, invoice_number, customer_id, shipment_id, amount_due, amount_paid,
                       currency, issue_date, due_date, payment_terms, status
                FROM invoices
                WHERE shipment_id = ANY(%s)
                """,
                (sorted(shipments_by_id),),
            )
            for row in cur.fetchall():
                invoices_by_id.setdefault(row["id"], _json_safe(row))

        # 2. Semantic vector search across all three embedding tables
        vector_queries = (
            (
                "customer",
                """
                SELECT ce.customer_id AS entity_id, ce.note_key, ce.content,
                       1 - (ce.embedding <=> %s::vector) AS similarity
                FROM customer_embeddings ce
                ORDER BY ce.embedding <=> %s::vector
                LIMIT %s
                """,
            ),
            (
                "shipment",
                """
                SELECT se.shipment_id AS entity_id, se.note_key, se.content,
                       1 - (se.embedding <=> %s::vector) AS similarity
                FROM shipment_embeddings se
                ORDER BY se.embedding <=> %s::vector
                LIMIT %s
                """,
            ),
            (
                "invoice",
                """
                SELECT ie.invoice_id AS entity_id, ie.note_key, ie.content,
                       1 - (ie.embedding <=> %s::vector) AS similarity
                FROM invoice_embeddings ie
                ORDER BY ie.embedding <=> %s::vector
                LIMIT %s
                """,
            ),
        )

        semantic_customer_ids: set[int] = set()
        semantic_shipment_ids: set[int] = set()
        semantic_invoice_ids: set[int] = set()

        for entity_type, sql in vector_queries:
            cur.execute(sql, (query_vector, query_vector, top_k_per_table))
            for row in cur.fetchall():
                similarity = float(row["similarity"])
                if similarity < min_similarity:
                    continue
                entity_id = int(row["entity_id"])
                dedupe_key = (entity_type, entity_id, row["note_key"])
                if dedupe_key in seen_notes:
                    continue
                seen_notes.add(dedupe_key)
                matched_notes.append(
                    {
                        "entity_type": entity_type,
                        "entity_id": entity_id,
                        "note_key": row["note_key"],
                        "content": row["content"],
                        "similarity": round(similarity, 4),
                    }
                )
                if entity_type == "customer":
                    semantic_customer_ids.add(entity_id)
                elif entity_type == "shipment":
                    semantic_shipment_ids.add(entity_id)
                elif entity_type == "invoice":
                    semantic_invoice_ids.add(entity_id)

        # Fetch any entities surfaced only via semantic search
        missing_invoices = sorted(semantic_invoice_ids - set(invoices_by_id))
        if missing_invoices:
            cur.execute(
                """
                SELECT id, invoice_number, customer_id, shipment_id, amount_due, amount_paid,
                       currency, issue_date, due_date, payment_terms, status
                FROM invoices
                WHERE id = ANY(%s)
                """,
                (missing_invoices,),
            )
            for row in cur.fetchall():
                invoices_by_id[row["id"]] = _json_safe(row)

        missing_shipments = sorted(semantic_shipment_ids - set(shipments_by_id))
        if missing_shipments:
            cur.execute(
                """
                SELECT id, shipment_number, customer_id, ship_date, delivery_date,
                       status, carrier, origin, destination, notes
                FROM shipments
                WHERE id = ANY(%s)
                """,
                (missing_shipments,),
            )
            for row in cur.fetchall():
                shipments_by_id[row["id"]] = _json_safe(row)

        # Gather all referenced customers + parent companies + sibling unpaid invoices
        referenced_customer_ids = set(semantic_customer_ids)
        referenced_customer_ids.update(
            row["customer_id"] for row in invoices_by_id.values() if row.get("customer_id")
        )
        referenced_customer_ids.update(
            row["customer_id"] for row in shipments_by_id.values() if row.get("customer_id")
        )

        if referenced_customer_ids:
            cur.execute(
                """
                SELECT id, customer_code, name, parent_customer_id, address, phone,
                       contact_name, contact_email, credit_limit, payment_rating
                FROM customers
                WHERE id = ANY(%s)
                """,
                (sorted(referenced_customer_ids),),
            )
            for row in cur.fetchall():
                customers_by_id[row["id"]] = _json_safe(row)

            parent_ids = sorted(
                {
                    row["parent_customer_id"]
                    for row in customers_by_id.values()
                    if row.get("parent_customer_id") and row["parent_customer_id"] not in customers_by_id
                }
            )
            if parent_ids:
                cur.execute(
                    """
                    SELECT id, customer_code, name, parent_customer_id, address, phone,
                           contact_name, contact_email, credit_limit, payment_rating
                    FROM customers
                    WHERE id = ANY(%s)
                    """,
                    (parent_ids,),
                )
                for row in cur.fetchall():
                    customers_by_id[row["id"]] = _json_safe(row)

            # Include other unpaid/overdue invoices for exact-matched customers
            exact_customer_ids = sorted(
                {
                    inv["customer_id"]
                    for inv in invoices_by_id.values()
                    if inv.get("invoice_number") in identifiers["invoice_numbers"]
                }
                | {
                    shp["customer_id"]
                    for shp in shipments_by_id.values()
                    if shp.get("shipment_number") in identifiers["shipment_numbers"]
                }
            )
            if exact_customer_ids:
                cur.execute(
                    """
                    SELECT id, invoice_number, customer_id, shipment_id, amount_due, amount_paid,
                           currency, issue_date, due_date, payment_terms, status
                    FROM invoices
                    WHERE customer_id = ANY(%s) AND status <> 'paid'
                    """,
                    (exact_customer_ids,),
                )
                for row in cur.fetchall():
                    invoices_by_id.setdefault(row["id"], _json_safe(row))

    matched_notes.sort(key=lambda item: item["similarity"], reverse=True)
    return {
        "customers": sorted(customers_by_id.values(), key=lambda r: r["id"]),
        "shipments": sorted(shipments_by_id.values(), key=lambda r: r["id"]),
        "invoices": sorted(invoices_by_id.values(), key=lambda r: r["id"]),
        "matched_notes": matched_notes,
    }


def has_context(context: dict[str, Any]) -> bool:
    """Return True when the AR retrieval payload contains any records or notes."""
    return any(bool(context.get(key)) for key in ("customers", "shipments", "invoices", "matched_notes"))
