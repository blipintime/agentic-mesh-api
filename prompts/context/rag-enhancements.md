## Overview

We want to use opportunities for RAG to make better recommendations for finance people. For instance, given an invoice, the customer should be looked up, its history, other invoices not paid on time, parent company, payment patterns and any relevant information that can help the collector take the correct steps to collect oustanding monies.

## Initialize database


### Location of new files

Create new files in src/agentic_mesh_api/rag

### Add connection logic, enable pgvector

1. Connect to a PostgreSQL database using parameters from environment variables.
2. Enable vectors (embeddings).
3. Make this idempotent.

### Seed database with customer data, embeddings

1. Create a table that contain costumer information such as name, address, phone number, name of contact person.

2. Create a table to contain shipments. Each shipment references one customer.

3. Create a table to contain invoices. Each invoice references one customer and one shipment. It should contain an invoice number (INV-ACME-1234), full amount, due date, payment terms, etc.

4. Add embeddings to each table. Each record should contain embeddingsm derived from up to 10 sentences. Each embedding provides additional information for the given record. So, for instance, in the customer table, each record will contain embeddings for things like "This customer pay late, but always pays no later than 60 days from the due date".

5. For the shipments, invoices tables, also create embeddings.

6. The goal is to extract useful information for the modeal when the query looks like
- "I was assigned to invoice number INV-AMAZON-8751. What would be the best course of action to take to collect this invoice?"

- "Customer does not want to pay the invoice for shipment SHI-561. What should I do?"

7. Make this idempotent.

### Retrieve relevant embeddings to be sent to the modal (RAG)

1. When the environmental variable RAG_ENABLED is true, search for and retrieve relevant information, if any, from each table. Pass this along to the model.
