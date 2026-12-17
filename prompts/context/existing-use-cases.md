## Existing functionality

### Scheduled jobs

#### SJ-01 — Import invoices

1. Connect to an external financial datastore such as NetSuite on a schedule.
2. Retrieve all new invoices.
3. Store them in the application database.

#### SJ-02 — Process remittance notices

1. Check the designated inbox on a schedule for subjects such as “Remittance Notice”.
2. Extract the attachment. If none exists, use the email body.
3. Send attachments to OpenAI for document and image processing.
4. Obtain JSON with customer information and a list of invoice numbers, each paired with its reported payment amount.
5. Match invoice numbers against stored invoices and compare each reported amount with the outstanding balance.
6. Present full matches, partial payments and missing invoices for review in UI-01.

#### SJ-03 — Remove historical paid invoices

On a schedule, identify paid invoices more than one year old and remove them from the application database.

### User interface

#### UI-01 — Review remittance notices

1. Create one card per notice with the customer's name in the title.
2. Show each invoice and whether the notice reports full or partial payment. Flag invoice numbers absent from the database.
3. A Finance employee reviews the card and decides whether the matches are acceptable.
4. When the employee clicks the approval button, record approved payments for matched invoices in NetSuite.

#### UI-02 — Review accounts receivable aging

Show one row per customer and one column per aging category. Each cell sums outstanding balances for that customer and category.

The following interpretation assumes mutually exclusive ranges and a 365-day year. Confirm the boundaries with Finance.

| Category | Days past due |
|---|---|
| Current | Not yet overdue |
| Less than 30 days | 1–29 |
| Less than 60 days | 30–59 |
| Less than 90 days | 60–89 |
| Less than 120 days | 90–119 |
| Less than one year | 120–364 |
| One year or longer | 365+ |
