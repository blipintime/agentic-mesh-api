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

import agent_mesh
from main import app
from passenger_wsgi import application

client = TestClient(app)


def test_qa_through_passenger(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("AGENT_MESH_CARDS", raising=False)

    async def generate(model, request, stream=False):
        assert model.model == "gemini-3.5-flash-lite"
        assert request.contents[-1].parts[0].text == "What color is the sky?"
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text="Blue.")])
        )

    monkeypatch.setattr(Gemini, "generate_content_async", generate)
    with httpx.Client(
        transport=httpx.WSGITransport(app=application), base_url="http://testserver"
    ) as gateway:
        response = gateway.post(
            "/api/invoke",
            json={"service": "qa.answer", "input": {"query": "What color is the sky?"}},
        )
    assert response.status_code == 200
    assert response.json() == {"service": "qa.answer", "output": {"answer": "Blue."}}


@pytest.mark.parametrize("service", ["reference.lookup", "qa.answer"])
def test_remote_service_through_a2a(monkeypatch, service):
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
    assert response.json() == {
        "service": service,
        "output": {"answer": "Received: Hello"},
    }


def test_invalid_input_and_unavailable_services(monkeypatch):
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
