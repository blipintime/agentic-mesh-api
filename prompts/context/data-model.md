## Data used by the workflows

These are logical data requirements inferred from the workflows. Actual table names, keys and JSON field names are unknown.

| Concept | Information used | Use cases |
|---|---|---|
| Customer | Identifying information and display name | SJ-02, UI-01, UI-02 |
| Invoice | Customer, invoice number, outstanding balance, due date or aging category | SJ-01, SJ-02, UI-02 |
| Remittance notice | Customer information and invoice lines | SJ-02, UI-01 |
| Remittance line | Invoice number and reported amount | SJ-02, UI-01 |
| Match result | Full, partial or invoice missing | SJ-02, UI-01 |
| Paid invoice | Paid status and age | SJ-03 |

Confirm invoice number uniqueness, currency handling, rounding, the date used for cleanup and how approval and posting references are stored.
