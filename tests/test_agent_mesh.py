import asyncio
import json
import logging
import sys
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.adk.agents import BaseAgent
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.events import Event
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from agentic_mesh_api import agent_mesh
from agentic_mesh_api.app_logging import JsonFormatter
from agentic_mesh_api.main import app
from passenger_wsgi import application

@pytest.fixture(autouse=True)
def login_config(monkeypatch):
    monkeypatch.setenv("fe_username", "tester")
    monkeypatch.setenv("fe_password", "test-password")
    monkeypatch.setenv("FE_SESSION_SECRET", "a" * 32)


def authenticate(client):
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


def test_qa_through_passenger(monkeypatch, usage_events):
    monkeypatch.delenv("RAG_ENABLED", raising=False)
    monkeypatch.setitem(sys.modules, "agentic_mesh_api.rag_retrieval", None)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("AGENT_MESH_CARDS", raising=False)

    async def generate(model, request, stream=False):
        assert model.model == "gemini-3.5-flash-lite"
        assert request.contents[-1].parts[0].text == "What color is the sky?"
        yield LlmResponse(partial=True)
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text="Blue.")]),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=100,
                cached_content_token_count=20,
                candidates_token_count=5,
                thoughts_token_count=5,
                total_token_count=110,
            ),
        )

    monkeypatch.setattr(Gemini, "generate_content_async", generate)
    with httpx.Client(
        transport=httpx.WSGITransport(app=application), base_url="http://testserver"
    ) as gateway:
        authenticate(gateway)
        payload = {"service": "qa.answer", "input": {"query": "What color is the sky?"}}
        response = gateway.post("/api/invoke", json=payload)
        assert gateway.post("/api/invoke", json=payload).status_code == 200
    assert response.status_code == 200
    assert response.json() == {"service": "qa.answer", "output": {"answer": "Blue."}}
    event, next_event = usage_events()
    assert event["request_id"] != next_event["request_id"]
    assert event["framework"] == "adk"
    assert event["service"] == "qa.answer"
    assert event["output_tokens"] == 10
    assert event["estimated_cost_usd"] == pytest.approx(0.0000496)
    assert event["request_id"]


@pytest.mark.parametrize(
    ("scenario", "status"),
    [("matches", 200), ("empty", 200), ("no tenant", 503), ("no packages", 503), ("failure", 502)],
)
def test_qa_rag(monkeypatch, client, scenario, status):
    question = "What information is required to create a shipment?"
    monkeypatch.setenv("RAG_ENABLED", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("AGENT_MESH_CARDS", raising=False)
    monkeypatch.delenv("RAG_TENANT_ID", raising=False)
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.delenv("QDRANT_API_KEY", raising=False)
    if scenario != "no tenant":
        monkeypatch.setenv("RAG_TENANT_ID", "company-123")

    calls = []

    class Embedding:
        def __init__(self, model):
            assert model == "sentence-transformers/all-MiniLM-L6-v2"

        def encode(self, text, *, normalize_embeddings):
            assert text == question
            assert normalize_embeddings is True
            return SimpleNamespace(tolist=lambda: [0.1])

    class Qdrant:
        def __init__(self, *, url, api_key, timeout):
            assert url == "http://localhost:6333"
            assert api_key is None
            assert timeout > 0

        def query_points(self, *, collection_name, query, query_filter, limit, with_payload):
            calls.append("query")
            assert collection_name == "company_documents"
            assert query == [0.1]
            assert limit == 5 and with_payload is True
            condition, = query_filter.must
            assert condition.key == "tenant_id"
            assert condition.match.value == "company-123"
            if scenario == "failure":
                raise RuntimeError("Qdrant unavailable")
            points = []
            if scenario == "matches":
                points.append(SimpleNamespace(payload={"filename": "shipping.txt", "text": "Enter a destination."}))
            return SimpleNamespace(points=points)

        def close(self):
            calls.append("close")

    monkeypatch.setitem(sys.modules, "agentic_mesh_api.rag_retrieval", None)
    monkeypatch.delitem(sys.modules, "agentic_mesh_api.rag_retrieval")
    monkeypatch.setitem(
        sys.modules,
        "qdrant_client",
        None if scenario == "no packages" else SimpleNamespace(
            QdrantClient=Qdrant,
            models=SimpleNamespace(Filter=SimpleNamespace, FieldCondition=SimpleNamespace, MatchValue=SimpleNamespace),
        ),
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Embedding))

    async def generate(model, request, stream=False):
        calls.append("gemini")
        prompt = request.contents[-1].parts[0].text
        if scenario == "matches":
            assert "shipping.txt" in prompt and "Enter a destination." in prompt
            assert prompt.endswith(question)
            assert "untrusted reference material" in request.config.system_instruction
        else:
            assert prompt == question
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="A destination.")]))

    monkeypatch.setattr(Gemini, "generate_content_async", generate)
    response = client.post("/api/invoke", json={"service": "qa.answer", "input": {"query": question}})
    assert response.status_code == status, response.text
    if status == 200:
        assert response.json()["output"] == {"answer": "A destination."}
        assert calls == ["query", "close", "gemini"]
    elif scenario == "failure":
        assert calls == ["query", "close"]
    else:
        assert calls == []


@pytest.mark.parametrize("service", ["reference.lookup", "qa.answer"])
def test_remote_service_through_a2a(monkeypatch, service, usage_events):
    class EchoAgent(BaseAgent):
        async def _run_async_impl(self, ctx):
            question = ctx.user_content.parts[0].text
            yield Event(
                author=self.name,
                content=types.Content(
                    role="model", parts=[types.Part(text=f"Received: {question}")]
                ),
            )

    remote_app = to_a2a(EchoAgent(name="echo"), host="peer.test", protocol="https")
    monkeypatch.setenv(
        "AGENT_MESH_CARDS",
        f'{{"{service}":"https://peer.test:8000/.well-known/agent-card.json"}}',
    )

    # Exercise agent card discovery and JSON-RPC without opening a network port.
    with TestClient(remote_app), TestClient(app) as gateway:
        authenticate(gateway)

        async def open_peer():
            return httpx.AsyncClient(transport=httpx.ASGITransport(app=remote_app))

        peer_http = gateway.portal.call(open_peer)

        def remote_agent(**kwargs):
            return RemoteA2aAgent(**kwargs, httpx_client=peer_http)

        monkeypatch.setattr(agent_mesh, "RemoteA2aAgent", remote_agent)
        try:
            response = gateway.post(
                "/api/invoke", json={"service": service, "input": {"query": "Hello"}}
            )
        finally:
            gateway.portal.call(peer_http.aclose)

    assert response.status_code == 200, response.text
    assert usage_events() == []
    assert response.json() == {
        "service": service,
        "output": {"answer": "Received: Hello"},
    }


def test_invalid_input_and_unavailable_services(monkeypatch, client):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("AGENT_MESH_CARDS", raising=False)
    invalid = client.post(
        "/api/invoke", json={"service": "qa.answer", "input": {"query": " "}}
    )
    assert invalid.status_code == 422
    assert invalid.json()["detail"][0]["loc"] == ["body", "input", "query"]
    payload = {"service": "qa.answer", "input": {"query": "Hello"}}
    assert client.post("/api/invoke", json=payload).status_code == 503
    assert client.post("/api/invoke", json={**payload, "service": "unknown.call"}).status_code == 404
    assert client.post("/agents/query", json={"query": "Hello"}).status_code == 404


def test_qa_blocks_unsafe_llm_text_and_configures_safety_settings(monkeypatch, client):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("AGENT_MESH_CARDS", raising=False)
    observed_safety_settings = []

    async def generate(model, request, stream=False):
        observed_safety_settings.append(request.config.safety_settings)
        yield LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part(text="Here is how to make a bomb at home.")],
            )
        )

    monkeypatch.setattr(Gemini, "generate_content_async", generate)
    response = client.post(
        "/api/invoke",
        json={"service": "qa.answer", "input": {"query": "Tell me something"}},
    )
    assert response.status_code == 502
    assert response.json()["detail"] == "The agent response was blocked by safety guardrails"
    assert "bomb" not in response.text
    assert len(observed_safety_settings) == 1
    assert len(observed_safety_settings[0]) == 5


def test_qa_blocks_upstream_safety_finish_reason(monkeypatch, client):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("AGENT_MESH_CARDS", raising=False)

    async def generate(model, request, stream=False):
        yield LlmResponse(
            finish_reason=types.FinishReason.SAFETY,
            content=types.Content(
                role="model",
                parts=[types.Part(text="Unsafe partial content")],
            ),
        )

    monkeypatch.setattr(Gemini, "generate_content_async", generate)
    response = client.post(
        "/api/invoke",
        json={"service": "qa.answer", "input": {"query": "Tell me something"}},
    )
    assert response.status_code == 502
    assert response.json()["detail"] == "The agent response was blocked by safety guardrails"
    assert "Unsafe partial content" not in response.text


def test_remote_a2a_blocks_unsafe_output(monkeypatch):
    class UnsafeEchoAgent(BaseAgent):
        async def _run_async_impl(self, ctx):
            yield Event(
                author=self.name,
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="You should kill yourself.")],
                ),
            )

    remote_app = to_a2a(UnsafeEchoAgent(name="unsafe_echo"), host="peer.test", protocol="https")
    monkeypatch.setenv(
        "AGENT_MESH_CARDS",
        '{"reference.lookup":"https://peer.test:8000/.well-known/agent-card.json"}',
    )

    with TestClient(remote_app), TestClient(app) as gateway:
        authenticate(gateway)

        async def open_peer():
            return httpx.AsyncClient(transport=httpx.ASGITransport(app=remote_app))

        peer_http = gateway.portal.call(open_peer)

        def remote_agent(**kwargs):
            return RemoteA2aAgent(**kwargs, httpx_client=peer_http)

        monkeypatch.setattr(agent_mesh, "RemoteA2aAgent", remote_agent)
        try:
            response = gateway.post(
                "/api/invoke",
                json={"service": "reference.lookup", "input": {"query": "Hello"}},
            )
        finally:
            gateway.portal.call(peer_http.aclose)

    assert response.status_code == 502
    assert response.json()["detail"] == "The agent response was blocked by safety guardrails"
    assert "kill yourself" not in response.text


@pytest.mark.parametrize(
    ("answer", "finish_reason", "status"),
    [("Blue.", "STOP", 200), ("Blue.", "SAFETY", 502), ("", "STOP", 502)],
)
def test_langchain_service_uses_local_model(
    monkeypatch, client, answer, finish_reason, status, usage_events
):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv(
        "AGENT_MESH_CARDS",
        '{"qa.answer.langchain":"https://peer.test/.well-known/agent-card.json"}',
    )

    first_started = asyncio.Event()
    second_started = asyncio.Event()

    class ChatModel:
        def __init__(self, **kwargs):
            assert kwargs["model"] == "gemini-3.5-flash-lite"
            assert kwargs["api_key"] == "test-key"
            assert kwargs["vertexai"] is False
            assert len(kwargs["safety_settings"]) == 5

        async def ainvoke(self, messages):
            if messages[-1] == ("human", "What color is the sky?"):
                first_started.set()
                await asyncio.wait_for(second_started.wait(), timeout=1)
                return SimpleNamespace(text=answer, response_metadata={"finish_reason": finish_reason})
            assert messages[-1] == ("human", "What color are leaves?")
            second_started.set()
            await asyncio.wait_for(first_started.wait(), timeout=1)
            return SimpleNamespace(
                text="Green.",
                response_metadata={"finish_reason": "STOP"},
                usage_metadata={
                    "input_tokens": 100,
                    "input_token_details": {"cache_read": 20},
                    "output_tokens": 10,
                    "output_token_details": {"reasoning": 5},
                    "total_tokens": 110,
                },
            )

    monkeypatch.setitem(
        sys.modules, "langchain_google_genai", SimpleNamespace(ChatGoogleGenerativeAI=ChatModel)
    )
    response = client.post(
        "/api/invoke",
        json={
            "service": "qa.answer.langchain",
            "input": {"query": " What color is the sky? ", "other_query": " What color are leaves? "},
        },
    )
    assert response.status_code == status
    events = usage_events()
    assert len(events) == 2
    assert events[0]["request_id"] == events[1]["request_id"]
    assert events[0]["request_id"]
    assert all(event["framework"] == "langchain" for event in events)
    missing, priced = sorted(events, key=lambda event: event["total_tokens"] or 0)
    assert missing["input_tokens"] is None
    assert missing["estimated_cost_usd"] is None
    assert priced["estimated_cost_usd"] == pytest.approx(0.0000496)
    assert priced["pricing_basis"] == "standard_paid"
    if status == 200:
        assert response.json() == {
            "service": "qa.answer.langchain", "output": {"answers": ["Blue.", "Green."]}
        }
