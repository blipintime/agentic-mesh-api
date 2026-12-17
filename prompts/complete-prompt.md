# Accounts receivable application

I developed an application for my company's Finance Department to manage outstanding customer invoices. It imports invoices, processes emailed remittance notices, matches reported payments against open balances, and lets employees review matches before posting payments to NetSuite. It also provides an accounts receivable aging overview.

## Objective

Recommend practical improvements for a production financial system. Explore local and remote AI agents that could reduce manual work, improve reconciliation, detect errors and anomalies, support financial decisions, surface actionable information, and help Finance employees prioritize their work.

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

## Current architecture

The following describes logical responsibilities. Deployment boundaries and the technology stack are unspecified.

- Invoice import writes to the application database.
- Email processing extracts remittance data and compares it with stored balances.
- The review interface presents matches and initiates approved NetSuite postings.
- The aging view aggregates open balances by customer.
- A scheduled cleanup job removes qualifying paid invoices.

Confirm the runtime, hosting, scheduler, database engine, monitoring, retry mechanisms and available local AI infrastructure before recommending specific products.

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

## Integration boundaries

| System | Current interaction | Clarify before designing changes |
|---|---|---|
| Financial datastore | Read new invoices | Is NetSuite the source? How are updates synchronized? |
| Email inbox | Read notices, attachments or body | Which provider and file types are supported? |
| OpenAI | Extract structured data from attachments | How is body-only email processed? What data may leave the company? |
| NetSuite | Record approved payments | Which interface and duplicate checks are used? |
| Bank | No connection | Are statement files or transaction feeds available? |

## Known limitations and open questions

**Confirmed gap** — The application cannot independently verify that reported payments reached the bank account. Distinguish customer claims, employee approvals, ERP postings and bank confirmation throughout your analysis.

**Questions to investigate**

- What happens when a notice is rejected, duplicated or corrected?
- How are missing invoices, overpayments and disputed amounts resolved?
- What happens if a balance changes between extraction and approval?
- How does Finance recover when NetSuite accepts a payment but the application receives no confirmation?
- Which records remain available for audit after cleanup?

Treat unanswered questions as unknowns. Identify further risks and missing use cases without assuming that undocumented controls are absent.

## Identify AI extension opportunities

Act as a senior software architect, AI agent specialist and financial systems consultant experienced in accounts receivable, ERP and NetSuite integrations, reconciliation, intelligent document processing, workflow automation, financial controls, security and auditing.

### First response

Ask only questions that materially affect this task. Group and prioritize them. Consider the technology stack, architecture, database, NetSuite and bank access, customer and transaction volumes, Finance staffing and workflows, countries, currencies, security, privacy, regulation, local AI hardware, budget, development resources and desired autonomy. Skip questions already answered.

Wait for my answers before giving the detailed analysis. Then state remaining assumptions and their impact. Separate confirmed facts from proposals. Reference use case IDs, challenge design decisions where warranted, use realistic financial examples and explain trade-offs. Focus on measurable value. Avoid generic advice, unsupported figures and implementation code.

### Scope

Analyze the application and recommend practical extensions. Explore the following opportunities and identify others I may have overlooked.

- **Reconciliation** — Bank matching, partial payments, overpayments, underpayments, duplicate payments, multi-invoice payments, unidentified receipts, payments without notices and notices without bank transactions.
- **Receivables** — Collections, payment behavior, late payment prediction, cash flow forecasts, customer risk, overdue invoice prioritization, disputes and deductions.
- **Communication** — Classify correspondence, draft reminders, recommend follow-ups, detect payment commitments and track promises to pay.
- **Financial controls** — Fraud and anomaly detection, duplicate prevention, validation, exceptions, audit trails, approvals, retention and archival.
- **User experience** — AI-assisted dashboards, natural language queries, alerts, suggested actions, summaries, discrepancy explanations and proactive issue detection.
- **Architecture** — Local, remote and hybrid agents, specialized roles, justified multi-agent workflows, scheduled and event-driven execution, human review and integration with existing jobs, NetSuite, email, databases and banks.

### Return these nine sections after clarification

1. **Executive summary** — Assess the application and highlight the highest-value opportunities.
2. **Gap analysis** — Identify missing functionality, inefficiencies, financial risks, failure scenarios and automation opportunities. Cite relevant use cases.
3. **Recommended extensions** — Give each proposal an EXT-XX identifier and name. Include the problem, description, related use cases, solution, technology choice, AI role, trigger, inputs, workflow, outputs, integrations, human involvement, risks, safeguards, realistic example and expected value. Rate complexity and priority low, medium or high. Explain the choice among conventional logic, rules, statistical or machine learning models, generative AI, agents or a combination. Provide enough detail for requirements analysis and technical design.
4. **Recommended AI agents** — Provide a table with agent, responsibility, trigger, inputs, outputs, deployment, autonomy and priority. Describe interactions, data permissions, tools and APIs, independent actions, required approvals, validation, exception handling and performance measures for each agent.
5. **Local vs. remote AI** — Compare local, remote and hybrid options for privacy, security, accuracy, infrastructure, development effort, maintenance, scalability, latency, operating costs and suitability for financial data. Recommend a deployment approach for each agent.
6. **Proposed architecture** — Include a Mermaid diagram and explain components, agents, integrations, data flows, orchestration where needed, validation, approval points, logging, auditing and error recovery.
7. **Prioritization matrix** — Tabulate ID, extension, business value, complexity, risk, whether AI is required and priority. Identify quick wins and strategic improvements.
8. **Implementation roadmap** — Recommend a starting point and dependencies across four phases. Cover quick wins and foundations, intelligent automation and reconciliation, advanced AI-assisted workflows, then prediction and increased autonomy.
9. **Success metrics** — Define measurable KPIs including matching accuracy, automatic reconciliation rate, manual processing time, exception resolution time, Days Sales Outstanding (DSO), posting error rate, AI false positives and negatives, and cost per processed payment. Explain how to collect baseline data without inventing performance or ROI figures.
