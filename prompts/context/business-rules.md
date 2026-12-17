## Business rules and design constraints

### Current rules

- A remittance notice reports a payment. It does not establish receipt of funds.
- A human reviews each card and approves matches before posting to NetSuite.
- SJ-03 removes paid invoices older than one year from the application database.

### Requirements for proposals

- Preserve human posting approval in the initial implementation. Define approval thresholds for other actions and escalation paths for uncertain results.
- Protect confidential data, restrict privileges and maintain an auditable record of inputs, decisions and actions.
- Validate financial calculations deterministically. Check AI outputs independently and route low-confidence results to review.
- Treat email and attachments as untrusted input. Address prompt injection in AI workflows.
- Prevent duplicate transactions. Explain idempotency, retries and recovery after failures.
- Consider retention, archival and applicable compliance requirements. Verify the basis for deletion before endorsing SJ-03.
- Keep the architecture as simple as the business requirements allow.
