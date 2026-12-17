## Current architecture

The following describes logical responsibilities. Deployment boundaries and the technology stack are unspecified.

- Invoice import writes to the application database.
- Email processing extracts remittance data and compares it with stored balances.
- The review interface presents matches and initiates approved NetSuite postings.
- The aging view aggregates open balances by customer.
- A scheduled cleanup job removes qualifying paid invoices.

Confirm the runtime, hosting, scheduler, database engine, monitoring, retry mechanisms and available local AI infrastructure before recommending specific products.
