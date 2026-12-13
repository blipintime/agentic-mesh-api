# MyWebsite API

A demo FastAPI application built with Python 3.13.

## Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run the server

```bash
uvicorn main:app --reload
```

Then visit:
- `GET http://127.0.0.1:8000/` — Returns `"It works!"` and the Python version.
- `GET http://127.0.0.1:8000/demo?name=Alice` — Demo GET endpoint.
- `POST http://127.0.0.1:8000/demo` — Demo POST endpoint accepting `{"name": "...", "description": "..."}`.
- `http://127.0.0.1:8000/docs` — Interactive Swagger UI.

## Query the agent mesh

`POST /api/invoke` is the single service entry point. Send a required
`service` identifier and an `input` object. The gateway validates the
input for that service and returns its result in `output`. Unknown services
return `404` and invalid input returns `422`.

`qa.answer` accepts a text `query`. It runs on Google's Agent Development
Kit (ADK) with Gemini 3.5 Flash-Lite and starts a fresh session for each call.

Set `GEMINI_API_KEY` in the server environment before starting Uvicorn. Create
the key in a Gemini API free-tier project to use the model within Google's
free-tier limits. On cPanel, set it under the Python app's environment variables
and restart the app. [Google AI Studio API keys](https://aistudio.google.com/api-keys)
· [Gemini API pricing](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite)

```bash
curl -sS http://127.0.0.1:8000/api/invoke \
  -H 'Content-Type: application/json' \
  -d '{"service":"qa.answer","input":{"query":"What color is the sky?"}}'
```

A typical response is:

```json
{"service":"qa.answer","output":{"answer":"The sky usually appears blue on a clear day."}}
```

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
  -H 'Content-Type: application/json' \
  -d '{"service":"reference.lookup","input":{"query":"What color is the sky?"}}'
```

With AGENT_MESH_CARDS unset and GEMINI_API_KEY set on the deployed app, call the built-in qa.answer service:

```bash
curl -sS https://your-api.example.com/api/invoke \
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

