"""Idempotent AR seed data (customers, shipments, invoices, and embeddings)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import logging
from typing import Any

from agentic_mesh_api.rag.db import get_connection, init_db
from agentic_mesh_api.rag.embeddings import embed_texts

logger = logging.getLogger("mywebsite_api")

MAX_NOTES_PER_RECORD = 10

SEED_CUSTOMERS: tuple[dict[str, Any], ...] = (
    {
        "customer_code": "CUST-AMAZON-HQ",
        "name": "Amazon.com, Inc.",
        "parent_customer_code": None,
        "address": "410 Terry Ave N, Seattle, WA 98109",
        "phone": "+1-206-266-1000",
        "contact_name": "Elena Vance",
        "contact_email": "ap-escalations@amazon.example",
        "credit_limit": 2500000.00,
        "payment_rating": "slow_but_reliable",
        "notes": (
            ("pay_pattern", "This customer pays late, but always pays no later than 60 days from the due date."),
            ("escalation", "Prefers email outreach to the AP manager before escalating to the parent company controller."),
            ("portal", "All invoices above $10,000 must be uploaded to the vendor portal with a matching PO number."),
            ("settlement", "Historically resolves short-pay disputes within 15 business days once proof of delivery is attached."),
        ),
    },
    {
        "customer_code": "CUST-AMAZON-WEST",
        "name": "Amazon West Coast Logistics LLC",
        "parent_customer_code": "CUST-AMAZON-HQ",
        "address": "1918 Eighth Ave, Seattle, WA 98101",
        "phone": "+1-206-266-2040",
        "contact_name": "Marcus Chen",
        "contact_email": "west-ap@amazon.example",
        "credit_limit": 750000.00,
        "payment_rating": "slow_but_reliable",
        "notes": (
            ("parent_link", "Subsidiary of Amazon.com, Inc.; invoices over 45 days past due can be copied to parent AP escalations."),
            ("batch_runs", "Processes ACH payment batches every Tuesday and Friday; cutoff is Wednesday at 5 PM PT."),
            ("contacts", "Primary collector contact Marcus Chen responds fastest to concise email summaries with invoice PDFs."),
            ("history", "Has paid 11 of the last 12 invoices in full, averaging 14 days past due."),
        ),
    },
    {
        "customer_code": "CUST-ACME",
        "name": "Acme Industrial Corp",
        "parent_customer_code": None,
        "address": "1200 Market St, Suite 400, Philadelphia, PA 19107",
        "phone": "+1-215-555-0148",
        "contact_name": "Sarah Jenkins",
        "contact_email": "s.jenkins@acme.example",
        "credit_limit": 300000.00,
        "payment_rating": "good",
        "notes": (
            ("pay_pattern", "Typically pays within Net 30 terms via wire transfer."),
            ("disputes", "Occasionally withholds payment on damaged or delayed shipments until a credit memo is agreed."),
            ("contacts", "Controller Sarah Jenkins requires signed bill of lading before releasing disputed balances."),
            ("credit_hold", "Finance policy allows placing new shipments on hold if undisputed balance exceeds 60 days past due."),
        ),
    },
    {
        "customer_code": "CUST-NORTHSTAR",
        "name": "Northstar Retail Group",
        "parent_customer_code": None,
        "address": "500 Boylston St, Boston, MA 02116",
        "phone": "+1-617-555-0192",
        "contact_name": "David Morales",
        "contact_email": "ap@northstar.example",
        "credit_limit": 180000.00,
        "payment_rating": "watch",
        "notes": (
            ("pay_pattern", "Often requests 15-day grace extensions near quarter end."),
            ("partial_pay", "Frequently sends partial payments of 50% while reviewing line-item pricing variances."),
            ("risk", "Currently on credit watch list due to two consecutive invoices exceeding 45 days past due."),
            ("contacts", "David Morales prefers a phone call followed by a written payment schedule confirmation."),
        ),
    },
)

SEED_SHIPMENTS: tuple[dict[str, Any], ...] = (
    {
        "shipment_number": "SHI-8751",
        "customer_code": "CUST-AMAZON-WEST",
        "ship_date": "2026-10-01",
        "delivery_date": "2026-10-05",
        "status": "delivered",
        "carrier": "UPS Freight",
        "origin": "Reno, NV",
        "destination": "Kent, WA",
        "notes": "Delivered on schedule; signed POD received by dock supervisor.",
        "embedding_notes": (
            ("delivery", "Shipment SHI-8751 was delivered on time with signed proof of delivery on file."),
            ("inspection", "No damage or shortage exceptions were logged at the Kent receiving dock."),
        ),
    },
    {
        "shipment_number": "SHI-8710",
        "customer_code": "CUST-AMAZON-WEST",
        "ship_date": "2026-09-10",
        "delivery_date": "2026-09-14",
        "status": "delivered",
        "carrier": "FedEx Freight",
        "origin": "Reno, NV",
        "destination": "Kent, WA",
        "notes": "Standard replenishment shipment.",
        "embedding_notes": (
            ("delivery", "Shipment SHI-8710 completed cleanly with no receiving discrepancies."),
        ),
    },
    {
        "shipment_number": "SHI-561",
        "customer_code": "CUST-ACME",
        "ship_date": "2026-10-12",
        "delivery_date": "2026-10-19",
        "status": "disputed",
        "carrier": "XPO Logistics",
        "origin": "Chicago, IL",
        "destination": "Philadelphia, PA",
        "notes": "Delayed 4 days due to weather hold; 2 pallets flagged for minor outer-box damage.",
        "embedding_notes": (
            ("delay", "Delivery was delayed by 4 days due to a carrier weather hold in Ohio."),
            ("damage", "Customer reported minor outer-box damage on 2 pallets and refused to pay until inspected."),
            ("evidence", "Warehouse photos show interior goods were intact, supporting a partial rather than full credit."),
            ("claim", "Carrier damage claim reference is pending final receiving tally from Acme."),
        ),
    },
    {
        "shipment_number": "SHI-520",
        "customer_code": "CUST-ACME",
        "ship_date": "2026-09-01",
        "delivery_date": "2026-09-04",
        "status": "delivered",
        "carrier": "XPO Logistics",
        "origin": "Chicago, IL",
        "destination": "Philadelphia, PA",
        "notes": "Completed without issue.",
        "embedding_notes": (
            ("delivery", "Shipment SHI-520 was accepted in full and invoiced under standard Net 30 terms."),
        ),
    },
    {
        "shipment_number": "SHI-904",
        "customer_code": "CUST-NORTHSTAR",
        "ship_date": "2026-10-20",
        "delivery_date": "2026-10-23",
        "status": "delivered",
        "carrier": "Old Dominion",
        "origin": "Newark, NJ",
        "destination": "Boston, MA",
        "notes": "Delivered complete; customer requested revised unit pricing sheet.",
        "embedding_notes": (
            ("delivery", "Shipment SHI-904 arrived complete and undamaged in Boston."),
            ("pricing", "Customer questioned unit pricing variance on SKU-442 after delivery."),
        ),
    },
)

SEED_INVOICES: tuple[dict[str, Any], ...] = (
    {
        "invoice_number": "INV-AMAZON-8751",
        "customer_code": "CUST-AMAZON-WEST",
        "shipment_number": "SHI-8751",
        "amount_due": 48250.00,
        "amount_paid": 0.00,
        "currency": "USD",
        "issue_date": "2026-10-05",
        "due_date": "2026-11-04",
        "payment_terms": "Net 30",
        "status": "overdue",
        "notes": (
            ("overdue", "Invoice INV-AMAZON-8751 is past due because the vendor portal upload initially missed the PO attachment."),
            ("action", "Resubmit the invoice with PO-77821 and signed POD to Marcus Chen before escalating to Amazon HQ."),
            ("pattern", "Expected collection window is within 60 days of due date based on subsidiary payment behavior."),
        ),
    },
    {
        "invoice_number": "INV-AMAZON-8710",
        "customer_code": "CUST-AMAZON-WEST",
        "shipment_number": "SHI-8710",
        "amount_due": 31900.00,
        "amount_paid": 31900.00,
        "currency": "USD",
        "issue_date": "2026-09-14",
        "due_date": "2026-10-14",
        "payment_terms": "Net 30",
        "status": "paid",
        "notes": (
            ("settled", "Paid in full 12 days after due date via Tuesday ACH batch."),
        ),
    },
    {
        "invoice_number": "INV-ACME-561",
        "customer_code": "CUST-ACME",
        "shipment_number": "SHI-561",
        "amount_due": 27400.00,
        "amount_paid": 0.00,
        "currency": "USD",
        "issue_date": "2026-10-19",
        "due_date": "2026-11-18",
        "payment_terms": "Net 30",
        "status": "disputed",
        "notes": (
            ("dispute", "Customer does not want to pay INV-ACME-561 due to the 4-day delay and damaged outer packaging on SHI-561."),
            ("resolution", "Offer to release undisputed line items immediately and issue a targeted credit memo only for verified damaged units."),
            ("docs", "Attach warehouse inspection photos and carrier claim status when emailing Sarah Jenkins."),
        ),
    },
    {
        "invoice_number": "INV-ACME-520",
        "customer_code": "CUST-ACME",
        "shipment_number": "SHI-520",
        "amount_due": 19800.00,
        "amount_paid": 19800.00,
        "currency": "USD",
        "issue_date": "2026-09-04",
        "due_date": "2026-10-04",
        "payment_terms": "Net 30",
        "status": "paid",
        "notes": (
            ("settled", "Paid on time by wire transfer with no deductions."),
        ),
    },
    {
        "invoice_number": "INV-NORTHSTAR-904",
        "customer_code": "CUST-NORTHSTAR",
        "shipment_number": "SHI-904",
        "amount_due": 22000.00,
        "amount_paid": 11000.00,
        "currency": "USD",
        "issue_date": "2026-10-23",
        "due_date": "2026-11-22",
        "payment_terms": "Net 30",
        "status": "partially_paid",
        "notes": (
            ("partial", "Partial payment of 50% received; remaining balance is held pending credit memo review for SKU-442."),
            ("escalation", "Follow up with David Morales by phone and confirm a revised payoff date in writing."),
        ),
    },
)


def _validate_seed_data() -> None:
    customer_codes = {row["customer_code"] for row in SEED_CUSTOMERS}
    shipment_numbers = {row["shipment_number"] for row in SEED_SHIPMENTS}

    for customer in SEED_CUSTOMERS:
        parent = customer["parent_customer_code"]
        if parent is not None and parent not in customer_codes:
            raise ValueError(f"Unknown parent_customer_code: {parent}")
        if len(customer["notes"]) > MAX_NOTES_PER_RECORD:
            raise ValueError(f"Too many notes for {customer['customer_code']}")

    for shipment in SEED_SHIPMENTS:
        if shipment["customer_code"] not in customer_codes:
            raise ValueError(f"Unknown customer_code on shipment: {shipment['customer_code']}")
        if len(shipment["embedding_notes"]) > MAX_NOTES_PER_RECORD:
            raise ValueError(f"Too many notes for {shipment['shipment_number']}")

    for invoice in SEED_INVOICES:
        if invoice["customer_code"] not in customer_codes:
            raise ValueError(f"Unknown customer_code on invoice: {invoice['customer_code']}")
        if invoice["shipment_number"] not in shipment_numbers:
            raise ValueError(f"Unknown shipment_number on invoice: {invoice['shipment_number']}")
        if len(invoice["notes"]) > MAX_NOTES_PER_RECORD:
            raise ValueError(f"Too many notes for {invoice['invoice_number']}")


def seed_db(conn: object | None = None, *, embed_fn: Any = None) -> dict[str, int]:
    """Idempotently initialize schema and seed AR customers, shipments, invoices, and embeddings."""
    _validate_seed_data()
    if embed_fn is None:
        embed_fn = embed_texts

    if conn is not None:
        init_db(conn)
        return _seed_with_connection(conn, embed_fn)

    with get_connection(register_vec=False) as init_conn:
        init_db(init_conn)
    with get_connection(register_vec=True) as managed_conn:
        return _seed_with_connection(managed_conn, embed_fn)


def _normalize_date(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _normalize_money(value: Any) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"))


def _seed_with_connection(conn: object, embed_fn: Any) -> dict[str, int]:
    customer_ids: dict[str, int] = {}
    shipment_ids: dict[str, int] = {}
    invoice_ids: dict[str, int] = {}
    counts = {
        "customers_changed": 0,
        "shipments_changed": 0,
        "invoices_changed": 0,
        "embeddings_changed": 0,
    }

    with conn.cursor() as cur:
        # Load existing customers so unchanged rows are skipped.
        cur.execute(
            """
            SELECT id, customer_code, name, parent_customer_id, address, phone,
                   contact_name, contact_email, credit_limit, payment_rating
            FROM customers
            """
        )
        existing_customers = {row["customer_code"]: row for row in cur.fetchall()}

        # First pass: insert new customers or update only changed fields.
        for customer in SEED_CUSTOMERS:
            code = customer["customer_code"]
            existing = existing_customers.get(code)
            desired = (
                customer["name"],
                customer["address"],
                customer["phone"],
                customer["contact_name"],
                customer["contact_email"],
                _normalize_money(customer["credit_limit"]),
                customer["payment_rating"],
            )
            if existing is None:
                cur.execute(
                    """
                    INSERT INTO customers (
                        customer_code, name, address, phone,
                        contact_name, contact_email, credit_limit, payment_rating
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (customer_code) DO UPDATE SET
                        name = EXCLUDED.name,
                        address = EXCLUDED.address,
                        phone = EXCLUDED.phone,
                        contact_name = EXCLUDED.contact_name,
                        contact_email = EXCLUDED.contact_email,
                        credit_limit = EXCLUDED.credit_limit,
                        payment_rating = EXCLUDED.payment_rating
                    RETURNING id
                    """,
                    (code, *desired),
                )
                row = cur.fetchone()
                customer_ids[code] = row["id"]
                counts["customers_changed"] += 1
            else:
                customer_ids[code] = existing["id"]
                current = (
                    existing["name"],
                    existing["address"],
                    existing["phone"],
                    existing["contact_name"],
                    existing["contact_email"],
                    _normalize_money(existing["credit_limit"]),
                    existing["payment_rating"],
                )
                if current != desired:
                    cur.execute(
                        """
                        UPDATE customers SET
                            name = %s,
                            address = %s,
                            phone = %s,
                            contact_name = %s,
                            contact_email = %s,
                            credit_limit = %s,
                            payment_rating = %s
                        WHERE id = %s
                        """,
                        (*desired, existing["id"]),
                    )
                    counts["customers_changed"] += 1

        # Second pass: link parent/subsidiary relationships only when changed.
        for customer in SEED_CUSTOMERS:
            code = customer["customer_code"]
            parent_code = customer["parent_customer_code"]
            parent_id = customer_ids[parent_code] if parent_code else None
            existing = existing_customers.get(code)
            current_parent_id = existing["parent_customer_id"] if existing else None
            if existing is None or current_parent_id != parent_id:
                if existing is not None or parent_id is not None:
                    cur.execute(
                        "UPDATE customers SET parent_customer_id = %s WHERE id = %s",
                        (parent_id, customer_ids[code]),
                    )
                    if existing is not None:
                        counts["customers_changed"] += 1

        # Load existing shipments and apply only inserts/updates.
        cur.execute(
            """
            SELECT id, shipment_number, customer_id, ship_date, delivery_date,
                   status, carrier, origin, destination, notes
            FROM shipments
            """
        )
        existing_shipments = {row["shipment_number"]: row for row in cur.fetchall()}

        for shipment in SEED_SHIPMENTS:
            num = shipment["shipment_number"]
            existing = existing_shipments.get(num)
            desired = (
                customer_ids[shipment["customer_code"]],
                _normalize_date(shipment["ship_date"]),
                _normalize_date(shipment["delivery_date"]),
                shipment["status"],
                shipment["carrier"],
                shipment["origin"],
                shipment["destination"],
                shipment["notes"],
            )
            if existing is None:
                cur.execute(
                    """
                    INSERT INTO shipments (
                        shipment_number, customer_id, ship_date, delivery_date,
                        status, carrier, origin, destination, notes
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (shipment_number) DO UPDATE SET
                        customer_id = EXCLUDED.customer_id,
                        ship_date = EXCLUDED.ship_date,
                        delivery_date = EXCLUDED.delivery_date,
                        status = EXCLUDED.status,
                        carrier = EXCLUDED.carrier,
                        origin = EXCLUDED.origin,
                        destination = EXCLUDED.destination,
                        notes = EXCLUDED.notes
                    RETURNING id
                    """,
                    (num, *desired),
                )
                row = cur.fetchone()
                shipment_ids[num] = row["id"]
                counts["shipments_changed"] += 1
            else:
                shipment_ids[num] = existing["id"]
                current = (
                    existing["customer_id"],
                    _normalize_date(existing["ship_date"]),
                    _normalize_date(existing["delivery_date"]),
                    existing["status"],
                    existing["carrier"],
                    existing["origin"],
                    existing["destination"],
                    existing["notes"],
                )
                if current != desired:
                    cur.execute(
                        """
                        UPDATE shipments SET
                            customer_id = %s,
                            ship_date = %s,
                            delivery_date = %s,
                            status = %s,
                            carrier = %s,
                            origin = %s,
                            destination = %s,
                            notes = %s
                        WHERE id = %s
                        """,
                        (*desired, existing["id"]),
                    )
                    counts["shipments_changed"] += 1

        # Load existing invoices and apply only inserts/updates.
        cur.execute(
            """
            SELECT id, invoice_number, customer_id, shipment_id, amount_due, amount_paid,
                   currency, issue_date, due_date, payment_terms, status
            FROM invoices
            """
        )
        existing_invoices = {row["invoice_number"]: row for row in cur.fetchall()}

        for invoice in SEED_INVOICES:
            num = invoice["invoice_number"]
            existing = existing_invoices.get(num)
            desired = (
                customer_ids[invoice["customer_code"]],
                shipment_ids[invoice["shipment_number"]],
                _normalize_money(invoice["amount_due"]),
                _normalize_money(invoice["amount_paid"]),
                invoice["currency"],
                _normalize_date(invoice["issue_date"]),
                _normalize_date(invoice["due_date"]),
                invoice["payment_terms"],
                invoice["status"],
            )
            if existing is None:
                cur.execute(
                    """
                    INSERT INTO invoices (
                        invoice_number, customer_id, shipment_id, amount_due, amount_paid,
                        currency, issue_date, due_date, payment_terms, status
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (invoice_number) DO UPDATE SET
                        customer_id = EXCLUDED.customer_id,
                        shipment_id = EXCLUDED.shipment_id,
                        amount_due = EXCLUDED.amount_due,
                        amount_paid = EXCLUDED.amount_paid,
                        currency = EXCLUDED.currency,
                        issue_date = EXCLUDED.issue_date,
                        due_date = EXCLUDED.due_date,
                        payment_terms = EXCLUDED.payment_terms,
                        status = EXCLUDED.status
                    RETURNING id
                    """,
                    (num, *desired),
                )
                row = cur.fetchone()
                invoice_ids[num] = row["id"]
                counts["invoices_changed"] += 1
            else:
                invoice_ids[num] = existing["id"]
                current = (
                    existing["customer_id"],
                    existing["shipment_id"],
                    _normalize_money(existing["amount_due"]),
                    _normalize_money(existing["amount_paid"]),
                    existing["currency"],
                    _normalize_date(existing["issue_date"]),
                    _normalize_date(existing["due_date"]),
                    existing["payment_terms"],
                    existing["status"],
                )
                if current != desired:
                    cur.execute(
                        """
                        UPDATE invoices SET
                            customer_id = %s,
                            shipment_id = %s,
                            amount_due = %s,
                            amount_paid = %s,
                            currency = %s,
                            issue_date = %s,
                            due_date = %s,
                            payment_terms = %s,
                            status = %s
                        WHERE id = %s
                        """,
                        (*desired, existing["id"]),
                    )
                    counts["invoices_changed"] += 1

        # Embed and upsert only new or modified note sentences.
        counts["embeddings_changed"] += _upsert_changed_embeddings(
            cur,
            table="customer_embeddings",
            fk_column="customer_id",
            entries=[
                (customer_ids[c["customer_code"]], note_key, text)
                for c in SEED_CUSTOMERS
                for note_key, text in c["notes"]
            ],
            embed_fn=embed_fn,
        )
        counts["embeddings_changed"] += _upsert_changed_embeddings(
            cur,
            table="shipment_embeddings",
            fk_column="shipment_id",
            entries=[
                (shipment_ids[s["shipment_number"]], note_key, text)
                for s in SEED_SHIPMENTS
                for note_key, text in s["embedding_notes"]
            ],
            embed_fn=embed_fn,
        )
        counts["embeddings_changed"] += _upsert_changed_embeddings(
            cur,
            table="invoice_embeddings",
            fk_column="invoice_id",
            entries=[
                (invoice_ids[i["invoice_number"]], note_key, text)
                for i in SEED_INVOICES
                for note_key, text in i["notes"]
            ],
            embed_fn=embed_fn,
        )

    if any(counts.values()):
        conn.commit()
    return counts


def _upsert_changed_embeddings(
    cur: object,
    *,
    table: str,
    fk_column: str,
    entries: list[tuple[int, str, str]],
    embed_fn: Any,
) -> int:
    if not entries:
        return 0
    cur.execute(f"SELECT {fk_column} AS entity_id, note_key, content FROM {table}")
    existing = {
        (row["entity_id"], row["note_key"]): row["content"] for row in cur.fetchall()
    }
    changed = [
        (entity_id, note_key, content)
        for entity_id, note_key, content in entries
        if existing.get((entity_id, note_key)) != content
    ]
    if not changed:
        return 0
    vectors = embed_fn([text for _, _, text in changed])
    for (entity_id, note_key, content), vector in zip(changed, vectors, strict=True):
        cur.execute(
            f"""
            INSERT INTO {table} ({fk_column}, note_key, content, embedding)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT ({fk_column}, note_key) DO UPDATE SET
                content = EXCLUDED.content,
                embedding = EXCLUDED.embedding
            """,
            (entity_id, note_key, content, vector),
        )
    return len(changed)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    counts = seed_db()
    logger.info("Seeded PostgreSQL AR RAG database: %s", counts)


if __name__ == "__main__":
    main()
