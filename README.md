# Agentic Mesh API

A demo FastAPI application built with Python 3.13 demonstrating AI agents, remote and local.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The `pip install` step installs Uvicorn along with the other application dependencies.

## OpenAI

Because of the openai/ provider prefix, LiteLLM looks up os.environ["OPENAI_API_KEY"] when sending requests to OpenAI. (You can also pass it explicitly with LiteLlm(model="openai/gpt-6-luna", api_key=...) if you prefer.)


## Run the server

```bash
.venv/bin/python -m uvicorn agentic_mesh_api.main:app --app-dir src --reload
```

Then visit:
- `GET http://127.0.0.1:8000/` — Returns `"It works!"` and the Python version.
- `GET http://127.0.0.1:8000/demo?name=Alice` — Demo GET endpoint.
- `POST http://127.0.0.1:8000/demo` — Demo POST endpoint accepting `{"name": "...", "description": "..."}`.
- `http://127.0.0.1:8000/docs` — Interactive Swagger UI.

## Frontend login

Set `fe_username` and `fe_password` in the API server environment using those
exact lowercase names. Set `FE_SESSION_SECRET` to a separate random secret of
at least 32 characters. Generate one with
`python3 -c 'import secrets; print(secrets.token_urlsafe(32))'`. Use the same
signing secret across API workers and replicas.

Send `POST /api/fe_login` with JSON containing `fe_username` and `fe_password`.
A successful response returns HTTP `200` with `access_token`,
`token_type: "bearer"`, and `expires_in: 3600`. It also sets a one-hour
`Secure`, `HttpOnly`, `SameSite=Strict` cookie.

Serve the frontend and API on the same HTTPS origin for browser login.
On page load, call `GET /api/fe_session`. A `200` with `{"logged_in":true}`
restores the signed-in view after refresh. A `401` indicates that the user
needs to sign in. For cookie-authenticated `POST /api/invoke` requests,
include `X-FE-Session: 1` to prevent cross-origin form submissions. The browser
sends the cookie automatically on same-origin requests.

API clients can send `Authorization: Bearer <access_token>` on invocations.

Login returns `403` for incorrect credentials, `422` for malformed input, and
`503` when credentials or the signing secret are missing or invalid.
Invocations with missing, invalid, or expired tokens return `401`. Rotate
`FE_SESSION_SECRET` to invalidate all issued tokens, including when rotating the
shared login credentials. Serve both endpoints over HTTPS in production.

In the examples below, set `ACCESS_TOKEN` to the `access_token` from the login
response on the API host you are calling.

## Query the agent mesh

`GET /.well-known/agent-card.json` publishes gateway discovery metadata.
The card describes the authenticated `POST /api/invoke` API in its `invoke`
field. It advertises one A2A 1.0 HTTP+JSON interface at `/a2a`.
Send a text message to `POST /a2a/message:send` with a gateway bearer token
to call `animal.name` and receive a text reply.

```bash
curl -sS http://127.0.0.1:8000/a2a/message:send \
  -H "Authorization: Bearer ${ACCESS_TOKEN}" \
  -H 'A2A-Version: 1.0' \
  -H 'Content-Type: application/a2a+json' \
  -d '{"message":{"messageId":"1","role":"ROLE_USER","parts":[{"text":"Pick an animal"}]}}'
```

`POST /api/invoke` accepts the gateway’s service invocation format. Send a required
`service` identifier and an `input` object. The gateway validates the
input for that service and returns its result in `output`. Unknown services
return `404` and invalid input returns `422`.

`animal.name` returns a random animal name in `output.name`. Use the
authenticated request body `{"service":"animal.name","input":{}}`.

`monthly.report` returns a sample integer in `output.total_revenue`, such as
`13888`. Send `{"service":"monthly.report","input":{}}` to `/api/invoke` or
send a text part containing `monthly.report` to `/a2a/message:send` to receive
the report as an A2A data part.

`qa.answer` accepts a text `query`. It runs on Google's Agent Development
Kit (ADK) with Gemini 3.5 Flash-Lite and starts a fresh session for each call.

Set `GEMINI_API_KEY` in the server environment before starting Uvicorn. Create
the key in a Gemini API free-tier project to use the model within Google's
free-tier limits. On cPanel, set it under the Python app's environment variables
and restart the app. [Google AI Studio API keys](https://aistudio.google.com/api-keys)
· [Gemini API pricing](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite)

```bash
curl -sS http://127.0.0.1:8000/api/invoke \
  -H "Authorization: Bearer ${ACCESS_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"service":"qa.answer","input":{"query":"What color is the sky?"}}'
```

A typical response is:

```json
{"service":"qa.answer","output":{"answer":"The sky usually appears blue on a clear day."}}
```

### Stream answers with `qa.answer.streaming`

`qa.answer.streaming` accepts the same `input.query` payload as `qa.answer`
(and supports `RAG_ENABLED` / `RAG_TENANT_ID`), but always runs on Gemini 3.5
Flash-Lite without model escalation. When called through `POST /api/invoke`,
it responds with Server-Sent Events (`text/event-stream`):

- `status` events reporting stages (`started`, optional `retrieving_documents`
  and `documents_retrieved`, and `generating`)
- `chunk` events containing incremental `text` pieces
- `done` with `output.answer` on success, or `error` with `status_code` and
  `message` if a failure occurs after streaming begins

Set `QA_STREAMING_TIMEOUT_SECONDS` to override the default `120`-second stream
timeout.

```bash
curl -N -sS http://127.0.0.1:8000/api/invoke \
  -H "Authorization: Bearer ${ACCESS_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"service":"qa.answer.streaming","input":{"query":"What color is the sky?"}}'
```

### Enable Qdrant retrieval for local QA

Install the optional dependencies with `pip install -e ".[rag]"`. Set
`RAG_ENABLED=true` and `RAG_TENANT_ID` to the tenant used when ingesting the
documents. All authenticated callers of the local `qa.answer` service share
this tenant. Set `QDRANT_URL` if Qdrant runs outside `http://localhost:6333`,
and set `QDRANT_API_KEY` if the server requires authentication.

Populate the `company_documents` collection with normalized 384-dimensional
cosine vectors from `sentence-transformers/all-MiniLM-L6-v2` and payloads
containing `tenant_id`, `filename`, and `text`. The embedding model loads on
the first retrieval in each worker and downloads its weights if they are
absent from the local model cache.

The agent receives up to five matching excerpts and can answer from general
knowledge when they are insufficient. Missing dependencies or tenant
configuration return HTTP `503`. Retrieval failures return HTTP `502`.

### Run the Neo4j document graph demos

The Neo4j examples and setup instructions are in the
[Agentic Mesh Graph Database project](../agentic-graph-database/README.md).

### Query Gemini through LangChain

Send `input.query` and `input.other_query` to `qa.answer.langchain`. Two
LangChain model calls run in parallel using Gemini 3.5 Flash-Lite. The response
contains both answers in input order in `output.answers`. This service runs
locally and accepts `GEMINI_API_KEY` or
`GOOGLE_API_KEY`. Reinstall the API package after upgrading to pick up
`langchain-google-genai`.

### Look up the local time

Set `AGENTOPS_TIME_ENABLED=true` in the gateway environment to enable
`agentops.time`. Send a nonempty `input.timezone` of at most 128 characters
after trimming. The response includes `output.timezone`, `output.iso` with
the local offset, and `output.utc` for the same instant in UTC.

```bash
curl -sS http://127.0.0.1:8000/api/invoke \
  -H "Authorization: Bearer ${ACCESS_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"service":"agentops.time","input":{"timezone":"Asia/Tokyo"}}'
```

The gateway calls the public AgentOps A2A endpoint without provider credentials.
The free allowance is 30 units per minute and 200 units per day per client IP.
[AgentOps documentation](https://agentops.tools/docs/)

### Connect a federated agent

Set `AGENT_MESH_CARDS` in the gateway environment to a JSON object mapping
service identifiers to trusted Agent2Agent (A2A) agent card URLs, then restart
the gateway. Use HTTPS for remote peers. Each registered peer accepts
`input.query` through Google ADK's A2A client and returns text as `output.answer`.
To route `qa.answer` to a peer, register a card under that same identifier.
[Google ADK A2A quickstart](https://adk.dev/a2a/quickstart-exposing/)

```bash
export AGENT_MESH_CARDS='{"reference.lookup":"https://agents.example.com/.well-known/agent-card.json"}'
```

Call a registered peer through the same gateway:

```bash
curl -sS http://127.0.0.1:8000/api/invoke \
  -H "Authorization: Bearer ${ACCESS_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"service":"reference.lookup","input":{"query":"What color is the sky?"}}'
```

With AGENT_MESH_CARDS unset and GEMINI_API_KEY set on the deployed app, call the built-in qa.answer service:

```bash
curl -sS https://your-api.example.com/api/invoke \
  -H "Authorization: Bearer ${ACCESS_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d '{"service":"qa.answer","input":{"query":"What color is the sky?"}}'
```

## Application logging

Application modules use Python's standard logging API. Use a logger under the
`mywebsite_api` namespace so its records use the shared configuration.

```python
import logging

logger = logging.getLogger(f"mywebsite_api.{__name__}")
logger.info("Service invocation completed", extra={"service": "qa.answer"})
```

`LOG_LEVEL` defaults to `INFO`. Set it to `DEBUG` to include debug records.
Pass searchable metadata through `extra`. The application's handled error logs
include diagnostic fields such as exception type and upstream status without
including query text, API keys, or raw upstream response bodies.

Local Gemini responses generate an `llm_usage` JSON event. Filter for
`logs{@event="llm_usage"}` in Railway and group by `request_id` to see the
model calls from one API invocation. Records include the service, framework,
model, token counts, and `estimated_cost_usd`. The estimate uses standard
paid Gemini rates even on a free-tier project. Missing usage or rates yield
a null estimate.

### Railway

Leave `LOG_FILE` unset. The application writes one JSON record per line to
standard output with `message` and `level` fields. In Railway Observability,
filter with expressions such as `logs{level=error}` or
`logs{@service="qa.answer"}`. [Railway structured logs](https://docs.railway.com/observability/logs#structured-logs)

### Namecheap and other file-based deployments

Set `LOG_FILE` to a writable path outside the public web root, for example
`/home/youruser/logs/mywebsite-api.jsonl`. On Namecheap, add it under
**Setup Python App** environment variables and restart the app. The application
appends the same JSON records to that file. Use your host's log rotation or
archive policy to manage disk usage. On Linux the handler reopens the path
after an external rotation.

## Run tests

```bash
pytest
```

## Deploying on Namecheap Shared Hosting (cPanel)

In cPanel under **Setup Python App**:
- **Python version**: `3.13`
- **Application startup file**: `passenger_wsgi.py`
- **Application Entry point**: `application`

After creating the app in cPanel, install dependencies in the cPanel virtual environment:

```bash
pip install .
```


## MCP server

Install the MCP adapter in your local virtual environment.

```bash
.venv/bin/python -m pip install -e '.[mcp]'
```

For local development, [start the FastAPI application](#run-the-server).
For a deployed API, set `AGENTIC_MESH_API_URL` to its HTTPS base URL.

To start the MCP server manually from the repository root, run:

```bash
.venv/bin/agentic-mesh-mcp
```

The server waits for MCP messages on standard input. Press Ctrl+C to stop it.
For normal use, configure your MCP client to launch this command over stdio.
Codex does this automatically after you register the server below. Set these
variables in the environment of whichever process launches the adapter.

| Variable | Purpose |
| --- | --- |
| `AGENTIC_MESH_API_URL` | API base URL, defaults to `http://127.0.0.1:8000`. Remote URLs require HTTPS. |
| `AGENTIC_MESH_ACCESS_TOKEN` | The `access_token` issued by `POST /api/fe_login`. Refresh it and restart the MCP subprocess when it expires. |

The tools cover health, demo GET and POST, event search, A2A discovery and
message sending, session checks, and mesh service invocation. The
`invoke_service` tool accepts the same `service` and `input` as
`POST /api/invoke`. Obtain the bearer token through the existing login
flow before using protected tools.

### Register with Codex

From the repository root, replace the example URL with your deployed API's
HTTPS base URL and register the adapter.

```bash
codex mcp add agentic-mesh \
  --env AGENTIC_MESH_API_URL=https://api.example.com \
  -- "$PWD/.venv/bin/agentic-mesh-mcp"

codex mcp list
```

Start a new Codex session and ask it to use the `agentic-mesh` health tool.
Codex launches the adapter over stdio.

To use protected tools, add the following line under the existing
`[mcp_servers.agentic-mesh]` section in `~/.codex/config.toml`.

```toml
env_vars = ["AGENTIC_MESH_ACCESS_TOKEN"]
```

Launch Codex from an environment that provides a fresh
`AGENTIC_MESH_ACCESS_TOKEN`. The configuration stores only the variable name.

## Local Kafka and PostgreSQL (Docker)

Use [docker-compose.yml](docker-compose.yml) to run both local services
together:

- **Kafka** — Built from [Dockerfile](Dockerfile) (`apache/kafka:latest`) as a
  single-node **KRaft** broker+controller (no ZooKeeper required) on port
  `9092` (controller on `9093`), with replication factors set to `1`,
  `KAFKA_GROUP_INITIAL_REBALANCE_DELAY_MS=0`,
  `KAFKA_AUTO_CREATE_TOPICS_ENABLE=true`, and a built-in `HEALTHCHECK`.
- **PostgreSQL with pgvector** — Uses `pgvector/pgvector:pg17` on port `5432`
  with persistent storage in the `postgres_data` volume. On first startup,
  [docker/postgres/init.sql](docker/postgres/init.sql) enables the `vector`
  extension automatically.

Default PostgreSQL credentials (override with environment variables):

| Variable | Default |
| --- | --- |
| `POSTGRES_USER` | `app` |
| `POSTGRES_PASSWORD` | `app` |
| `POSTGRES_DB` | `agentic_mesh` |

### Start with Docker Compose

```bash
docker compose up -d --build
```

`docker-compose.yml` builds the `kafka` service from [Dockerfile](Dockerfile),
so keep `Dockerfile` in the repository root.

Check status, view logs, or stop the services:

```bash
docker compose ps
docker compose logs -f
docker compose down
```

### Verify PostgreSQL and `pgvector`

```bash
docker compose exec postgres psql -U app -d agentic_mesh -c '\dx vector'
```

Connect from the host at `postgresql://app:app@localhost:5432/agentic_mesh`
(adjust if you overrode `POSTGRES_USER`, `POSTGRES_PASSWORD`, or
`POSTGRES_DB`).

### Verify Kafka

```bash
docker compose exec kafka /opt/kafka/bin/kafka-topics.sh \
  --bootstrap-server localhost:9092 --list
```

Connect from the host at `localhost:9092`.

Install the Python Kafka client with `.venv/bin/python -m pip install -e '.[kafka]'`.

### Run Kafka standalone

```bash
docker build -t kafka-local .
docker run -d --name kafka -p 9092:9092 kafka-local
```

Override `KAFKA_ADVERTISED_LISTENERS` at runtime if other containers or remote
hosts need to connect (for example,
`-e KAFKA_ADVERTISED_LISTENERS=PLAINTEXT://kafka:9092`).

### Produce messages

```bash
docker compose exec kafka /opt/kafka/bin/kafka-console-producer.sh \
  --bootstrap-server localhost:9092 --topic my-topic
```

```bash
python -m agentic_mesh_api.kafka.producer \
  my-topic '{"event":"2nd event", "some stuff": 2}'
```

### Consume messages

```bash
docker compose exec kafka /opt/kafka/bin/kafka-console-consumer.sh \
  --bootstrap-server localhost:9092 --topic my-topic --from-beginning
```

```bash
python -m agentic_mesh_api.kafka.consumer \
  my-topic --group-id local-debug --from-beginning
```

## PostgreSQL + `pgvector` AR RAG

The `agentic_mesh_api.rag` package provides hybrid retrieval (exact `INV-*` / `SHI-*`
identifier lookups plus `pgvector` cosine similarity search across customer, shipment,
and invoice notes) for Accounts Receivable collections.

### Install optional dependencies

```bash
.venv/bin/python -m pip install -e '.[rag]'
```

### Environment variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `RAG_ENABLED` | unset | Set to `true` to enable RAG context retrieval in `qa.answer` and `qa.answer.streaming`. |
| `POSTGRES_URL` / `DATABASE_URL` | unset | Optional full PostgreSQL DSN override. |
| `POSTGRES_HOST` | `localhost` | PostgreSQL hostname (setting this activates PostgreSQL AR RAG when `RAG_ENABLED=true`). |
| `POSTGRES_PORT` | `5432` | PostgreSQL port. |
| `POSTGRES_DB` | `agentic_mesh` | Database name. |
| `POSTGRES_USER` | `app` | Database user. |
| `POSTGRES_PASSWORD` | `app` | Database password. |
| `RAG_EMBEDDING_MODEL` | auto (`openai/text-embedding-3-small` or `gemini/gemini-embedding-001`) | Optional LiteLLM embedding model override (uses `OPENAI_API_KEY` or `GEMINI_API_KEY` / `GOOGLE_API_KEY`). |
| `RAG_EMBEDDING_DIM` | `384` | Embedding vector dimension (must match the `vector(N)` schema). |

### Initialize and seed the database (idempotent)

```bash
python -m agentic_mesh_api.rag.seed
```

Run it twice to verify idempotency — row counts remain unchanged.

### Sample queries

- *"I was assigned to invoice number INV-AMAZON-8751. What would be the best course of action to take to collect this invoice?"*
- *"Customer does not want to pay the invoice for shipment SHI-561. What should I do?"*

## Hosting on cPanel / Passenger

1. Activate cPanel's virtualenv

```bash
  source /home/pragppcs/virtualenv/mypythonapp/3.13/bin/activate
```

(You can confirm the exact path at the top of the cPanel Python App page, usually right above "Python
version".)

2. Install litellm (or reinstall your project) into that virtualenv

```bash
  pip install litellm
```

(Or, after pulling the updated pyproject.toml:)

```bash
  pip install -e /home/pragppcs/mypythonapp/mywebsite-api
```

3. Verify LiteLlm imports in cPanel's virtualenv

```bash
  python -c "from google.adk.models.lite_llm import LiteLlm; print(LiteLlm)"
```

You should see: `<class 'google.adk.models.lite_llm.LiteLlm'>`

4. Restart the app

Either click Restart at the top of that cPanel page, or run:

```bash
  touch /home/pragppcs/mypythonapp/tmp/restart.txt
```

5. Set OPENAI_API_KEY (if you haven't already)

Under Environment variables at the bottom of that cPanel page, click + ADD VARIABLE, set:

• Name: OPENAI_API_KEY
• Value: your OpenAI API key

Then click SAVE and Restart.
