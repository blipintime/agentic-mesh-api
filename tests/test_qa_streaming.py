import asyncio
import json
import logging
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from google.genai.errors import APIError

from agentic_mesh_api.app_logging import JsonFormatter
from agentic_mesh_api.main import app


@pytest.fixture(autouse=True)
def login_config(monkeypatch):
    monkeypatch.setenv("fe_username", "tester")
    monkeypatch.setenv("fe_password", "test-password")
    monkeypatch.setenv("FE_SESSION_SECRET", "a" * 32)
    monkeypatch.delenv("RAG_ENABLED", raising=False)
    monkeypatch.delenv("MODEL_ESCALATION_ENABLED", raising=False)
    monkeypatch.delenv("QA_STREAMING_TIMEOUT_SECONDS", raising=False)


def authenticate(client: TestClient) -> None:
    response = client.post(
        "/api/fe_login", json={"fe_username": "tester", "fe_password": "test-password"}
    )
    assert response.status_code == 200
    client.headers["Authorization"] = f"Bearer {response.json()['access_token']}"


@pytest.fixture
def client():
    with TestClient(app) as client:
        authenticate(client)
        yield client


@pytest.fixture
def usage_events(caplog):
    logger = logging.getLogger("mywebsite_api")
    logger.addHandler(caplog.handler)
    try:
        yield lambda: [
            json.loads(JsonFormatter().format(record))
            for record in caplog.records
            if getattr(record, "event", None) == "llm_usage"
        ]
    finally:
        logger.removeHandler(caplog.handler)


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data_lines.append(line.removeprefix("data: "))
        events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_qa_streaming_emits_statuses_chunks_and_done(monkeypatch, client, usage_events):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("MODEL_ESCALATION_ENABLED", "true")
    seen_streams = []

    async def generate(model, request, stream=False):
        seen_streams.append(stream)
        assert model.model == "gemini-3.5-flash-lite"
        assert "confidence" not in (request.config.system_instruction or "")
        assert request.config.response_mime_type is None
        yield LlmResponse(
            partial=True,
            content=types.Content(role="model", parts=[types.Part(text="The sky ")]),
        )
        yield LlmResponse(
            partial=True,
            content=types.Content(role="model", parts=[types.Part(text="is blue.")]),
        )
        yield LlmResponse(
            partial=False,
            content=types.Content(role="model", parts=[types.Part(text="The sky is blue.")]),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=50,
                cached_content_token_count=0,
                candidates_token_count=4,
                thoughts_token_count=0,
                total_token_count=54,
            ),
        )

    monkeypatch.setattr(Gemini, "generate_content_async", generate)

    response = client.post(
        "/api/invoke",
        json={"service": "qa.answer.streaming", "input": {"query": "What color is the sky?"}},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert seen_streams == [True]

    events = parse_sse(response.text)
    assert [(name, data.get("stage")) for name, data in events] == [
        ("status", "started"),
        ("status", "generating"),
        ("chunk", None),
        ("chunk", None),
        ("done", "completed"),
    ]
    assert events[2][1]["text"] == "The sky "
    assert events[3][1]["text"] == "is blue."
    assert events[4][1]["output"] == {"answer": "The sky is blue."}

    usage = usage_events()
    assert len(usage) == 1
    assert usage[0]["service"] == "qa.answer.streaming"
    assert usage[0]["framework"] == "adk"
    assert usage[0]["model"] == "gemini-3.5-flash-lite"


def test_qa_streaming_non_partial_fallback(monkeypatch, client):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    async def generate(model, request, stream=False):
        yield LlmResponse(
            partial=False,
            content=types.Content(role="model", parts=[types.Part(text="Blue.")]),
        )

    monkeypatch.setattr(Gemini, "generate_content_async", generate)

    response = client.post(
        "/api/invoke",
        json={"service": "qa.answer.streaming", "input": {"query": "What color is the sky?"}},
    )
    assert response.status_code == 200
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["status", "status", "chunk", "done"]
    assert events[2][1]["text"] == "Blue."
    assert events[3][1]["output"] == {"answer": "Blue."}


def test_qa_streaming_with_rag(monkeypatch, client):
    question = "What information is required to create a shipment?"
    monkeypatch.setenv("RAG_ENABLED", "true")
    monkeypatch.setenv("RAG_TENANT_ID", "company-123")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    class Embedding:
        def __init__(self, model):
            pass

        def encode(self, text, *, normalize_embeddings):
            return SimpleNamespace(tolist=lambda: [0.1])

    class Qdrant:
        def __init__(self, *, url, api_key, timeout):
            pass

        def query_points(self, **kwargs):
            return SimpleNamespace(
                points=[
                    SimpleNamespace(
                        payload={"filename": "shipping.txt", "text": "Enter a destination."}
                    )
                ]
            )

        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "qdrant_client",
        SimpleNamespace(
            QdrantClient=Qdrant,
            models=SimpleNamespace(
                Filter=SimpleNamespace,
                FieldCondition=SimpleNamespace,
                MatchValue=SimpleNamespace,
            ),
        ),
    )
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Embedding)
    )

    async def generate(model, request, stream=False):
        prompt = request.contents[-1].parts[0].text
        assert "shipping.txt" in prompt
        assert "untrusted reference material" in request.config.system_instruction
        yield LlmResponse(
            partial=True,
            content=types.Content(role="model", parts=[types.Part(text="A destination.")]),
        )

    monkeypatch.setattr(Gemini, "generate_content_async", generate)

    response = client.post(
        "/api/invoke",
        json={"service": "qa.answer.streaming", "input": {"query": question}},
    )
    assert response.status_code == 200
    events = parse_sse(response.text)
    assert [(name, data.get("stage")) for name, data in events] == [
        ("status", "started"),
        ("status", "retrieving_documents"),
        ("status", "documents_retrieved"),
        ("status", "generating"),
        ("chunk", None),
        ("done", "completed"),
    ]
    assert events[2][1]["document_count"] == 1
    assert events[5][1]["output"] == {"answer": "A destination."}


def test_qa_streaming_prestream_errors(monkeypatch, client):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    invalid = client.post(
        "/api/invoke", json={"service": "qa.answer.streaming", "input": {"query": "  "}}
    )
    assert invalid.status_code == 422
    assert invalid.json()["detail"][0]["loc"] == ["body", "input", "query"]

    missing_key = client.post(
        "/api/invoke", json={"service": "qa.answer.streaming", "input": {"query": "Hello"}}
    )
    assert missing_key.status_code == 503

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("RAG_ENABLED", "true")
    monkeypatch.delenv("RAG_TENANT_ID", raising=False)
    missing_tenant = client.post(
        "/api/invoke", json={"service": "qa.answer.streaming", "input": {"query": "Hello"}}
    )
    assert missing_tenant.status_code == 503

    monkeypatch.delenv("RAG_ENABLED", raising=False)
    monkeypatch.setenv("QA_STREAMING_TIMEOUT_SECONDS", "invalid")
    bad_timeout = client.post(
        "/api/invoke", json={"service": "qa.answer.streaming", "input": {"query": "Hello"}}
    )
    assert bad_timeout.status_code == 503


@pytest.mark.parametrize(
    ("scenario", "expected_status", "expected_message"),
    [
        ("empty", 502, "The agent returned no text answer"),
        ("blocked_finish", 502, "The agent response was blocked by safety guardrails"),
        ("unsafe_chunk", 502, "The agent response was blocked by safety guardrails"),
        ("rate_limit", 429, "Gemini quota or rate limit reached"),
        ("timeout", 504, "The service did not respond in time"),
    ],
)
def test_qa_streaming_error_events(
    monkeypatch, client, scenario, expected_status, expected_message
):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    if scenario == "timeout":
        monkeypatch.setenv("QA_STREAMING_TIMEOUT_SECONDS", "0.05")

    async def generate(model, request, stream=False):
        if scenario == "empty":
            yield LlmResponse(partial=False)
        elif scenario == "blocked_finish":
            yield LlmResponse(
                partial=False,
                finish_reason=types.FinishReason.SAFETY,
                content=types.Content(role="model", parts=[types.Part(text="")]),
            )
        elif scenario == "unsafe_chunk":
            yield LlmResponse(
                partial=True,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="Here is how to build a pipe bomb")],
                ),
            )
        elif scenario == "rate_limit":
            raise APIError(429, {"error": {"message": "Quota exceeded"}})
            yield  # pragma: no cover
        elif scenario == "timeout":
            await asyncio.sleep(1)
            yield LlmResponse(partial=False)

    monkeypatch.setattr(Gemini, "generate_content_async", generate)

    response = client.post(
        "/api/invoke",
        json={"service": "qa.answer.streaming", "input": {"query": "Tell me something"}},
    )
    assert response.status_code == 200
    events = parse_sse(response.text)
    assert events[-1][0] == "error"
    assert events[-1][1]["status_code"] == expected_status
    assert events[-1][1]["message"] == expected_message
