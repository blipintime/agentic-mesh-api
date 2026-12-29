"""Validate a model-generated invoice against trusted order data.

Run with: .venv/bin/python response_quality_example.py

For this task, ask the model to put a JSON invoice inside the existing
self-check envelope's answer string. All amounts use integer cents.
"""

import json

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentic_mesh_api.model_escalation import (
    DEFAULT_QUALITY_THRESHOLD,
    parse_self_check,
    should_escalate,
)

# The order system supplies these quantities, unit prices, and shipping cost.
ORDER_ITEMS = {"notebook": (3, 450), "pen": (2, 175)}
SHIPPING_CENTS = 500


class Invoice(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    line_totals_cents: dict[str, int]
    subtotal_cents: int = Field(ge=0)
    shipping_cents: int = Field(ge=0)
    total_cents: int = Field(ge=0)


def escalation_reasons(raw_response: str) -> list[str]:
    """Return an empty list when the response passes every check."""
    result = parse_self_check(raw_response)
    if result is None:
        return ["Invalid self-check response"]

    try:
        invoice = Invoice.model_validate_json(result.answer)
    except ValidationError:
        return ["Answer must contain a valid invoice with integer amounts"]

    expected_lines = {
        item: quantity * unit_price
        for item, (quantity, unit_price) in ORDER_ITEMS.items()
    }
    expected_subtotal = sum(expected_lines.values())
    expected_invoice = {
        "line_totals_cents": expected_lines,
        "subtotal_cents": expected_subtotal,
        "shipping_cents": SHIPPING_CENTS,
        "total_cents": expected_subtotal + SHIPPING_CENTS,
    }

    issues = []
    for field, actual in invoice.model_dump().items():
        expected = expected_invoice[field]
        if actual != expected:
            issues.append(f"{field}: expected {expected!r}, got {actual!r}")

    escalate, _, reason = should_escalate(result, DEFAULT_QUALITY_THRESHOLD)
    if escalate:
        issues.append(reason)
    return issues


def main() -> None:
    # This invoice adds up, but it charges for only one of the two pens.
    incorrect_invoice = {
        "line_totals_cents": {"notebook": 1350, "pen": 175},
        "subtotal_cents": 1525,
        "shipping_cents": 500,
        "total_cents": 2025,
    }
    correct_invoice = {
        "line_totals_cents": {"notebook": 1350, "pen": 350},
        "subtotal_cents": 1700,
        "shipping_cents": 500,
        "total_cents": 2200,
    }

    for label, invoice, confidence in [
        ("Incorrect invoice", incorrect_invoice, 0.99),
        ("Correct invoice", correct_invoice, 0.90),
        ("Correct invoice with low confidence", correct_invoice, 0.60),
    ]:
        raw_response = json.dumps(
            {
                "answer": json.dumps(invoice),
                "confidence": confidence,
                "needs_escalation": False,
            }
        )
        issues = escalation_reasons(raw_response)
        decision = "escalate" if issues else "accept"
        print(f"{label} (confidence {confidence:.2f}) — {decision}")
        for issue in issues:
            print(f"  - {issue}")


if __name__ == "__main__":
    main()
