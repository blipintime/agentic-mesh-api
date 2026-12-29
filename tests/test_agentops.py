import json
from functools import partial

import httpx
import pytest
from fastapi.testclient import TestClient

from agentic_mesh_api import agentops
from agentic_mesh_api.main import app

OUTPUT = {
    "timezone": "Asia/Tokyo",
    "iso": "2026-12-16T18:00:00+09:00",
    "utc": "2026-12-16T09:00:00Z",
}


@pytest.fixture
def invoke(monkeypatch):
    monkeypatch.setenv("AGENTOPS_TIME_ENABLED", "true")
    monkeypatch.setenv("fe_username", "tester")
    monkeypatch.setenv("fe_password", "test-password")
    monkeypatch.setenv("FE_SESSION_SECRET", "a" * 32)
    with TestClient(app) as client:
        login = client.post(
            "/api/fe_login", json={"fe_username": "tester", "fe_password": "test-password"}
        )
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        def call(payload, *, authenticated=True):
            return client.post(
                "/api/invoke",
                headers=headers if authenticated else {},
                json={"service": "agentops.time", "input": payload},
            )

        yield call


def mock_transport(monkeypatch, handler):
    client = partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(agentops.httpx, "AsyncClient", client)


def reply(data):
    return {"result": {"message": {"parts": [{"data": data}]}}}


def test_authenticated_time_lookup(monkeypatch, invoke):
    calls = []

    def send(request):
        calls.append(request)
        assert request.method == "POST"
        assert str(request.url) == "https://agentops.tools/a2a"
        assert request.headers["A2A-Version"] == "1.0"
        assert "Authorization" not in request.headers
        assert "Cookie" not in request.headers
        payload = json.loads(request.content)
        assert payload["id"]
        assert payload == {
            "jsonrpc": "2.0",
            "id": payload["id"],
            "method": "SendMessage",
            "params": {"message": {
                "messageId": payload["id"],
                "role": "ROLE_USER",
                "parts": [{"data": {"skill": "time.now", "input": {"timezone": "Asia/Tokyo"}}}],
            }},
        }
        return httpx.Response(200, json=reply({"ok": True, "data": {**OUTPUT, "extra": 1}}))

    mock_transport(monkeypatch, send)
    assert invoke({"timezone": "Asia/Tokyo"}, authenticated=False).status_code == 401
    response = invoke({"timezone": " Asia/Tokyo ", "extra": "private"})
    assert response.status_code == 200
    assert response.json() == {"service": "agentops.time", "output": OUTPUT}
    assert len(calls) == 1

    monkeypatch.delenv("AGENTOPS_TIME_ENABLED")
    assert invoke({"timezone": "Asia/Tokyo"}).status_code == 404
    assert len(calls) == 1


@pytest.mark.parametrize("payload", [{}, {"timezone": " "}, {"timezone": 1}, {"timezone": "a" * 129}])
def test_invalid_timezone(monkeypatch, invoke, payload):
    def send(request):
        pytest.fail("Invalid input reached AgentOps")

    mock_transport(monkeypatch, send)
    assert invoke(payload).status_code == 422


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (429, None, 429),
        (504, None, 504),
        (500, None, 502),
        (200, reply({"ok": False, "error": {"code": "INVALID_INPUT"}}), 422),
        (200, reply({"ok": False, "error": {"code": "RATE_LIMITED"}}), 429),
        (200, reply({"ok": False, "error": {"code": "TIMEOUT"}}), 504),
        (200, {"result": {"message": {"parts": [{}]}}}, 502),
        (200, reply({"ok": True, "data": {"timezone": "Asia/Tokyo"}}), 502),
        (200, None, 502),
    ],
)
def test_upstream_errors(monkeypatch, invoke, status, body, expected):
    mock_transport(monkeypatch, lambda request: httpx.Response(status, json=body))
    assert invoke({"timezone": "Asia/Tokyo"}).status_code == expected


def test_upstream_transport_timeout(monkeypatch, invoke):
    def send(request):
        raise httpx.ReadTimeout("timeout", request=request)

    mock_transport(monkeypatch, send)
    assert invoke({"timezone": "Asia/Tokyo"}).status_code == 504
