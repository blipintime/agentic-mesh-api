import asyncio
import json
from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import AnyUrl

import fe_auth
import mesh_mcp
from agent_mesh import InvocationResult
from main import app


def _make_token(monkeypatch) -> str:
    monkeypatch.setenv("FE_SESSION_SECRET", "a" * 32)
    monkeypatch.setattr(fe_auth, "time", lambda: 1000)
    return fe_auth.sign_token("4600." + "1" * 32, "a" * 32)


def _parse_mcp_response(response) -> dict:
    content_type = response.headers.get("content-type", "")
    if "text/event-stream" in content_type:
        for line in response.text.splitlines():
            if line.startswith("data: "):
                return json.loads(line.removeprefix("data: "))
        raise AssertionError(f"No SSE data payload found in: {response.text!r}")
    return response.json()


def test_list_tools_and_annotations() -> None:
    tools = asyncio.run(mesh_mcp.mcp_server.list_tools())
    by_name = {tool.name: tool for tool in tools}
    expected = {
        "animal_name",
        "monthly_report",
        "qa_answer",
        "qa_answer_langchain",
        "agentops_time",
        "invoke_service",
        "event_search",
    }
    assert set(by_name) == expected
    for tool in tools:
        assert tool.description
        assert isinstance(tool.input_schema, dict)
        assert tool.annotations is not None
    assert by_name["animal_name"].annotations.read_only_hint is True
    assert by_name["event_search"].annotations.idempotent_hint is True
    assert by_name["invoke_service"].annotations.open_world_hint is True


def test_resources_agent_card_and_services(monkeypatch) -> None:
    monkeypatch.setenv("AGENTOPS_TIME_ENABLED", "true")
    monkeypatch.setenv(
        "AGENT_MESH_CARDS",
        json.dumps({"reference.lookup": "https://agents.example.com/.well-known/agent-card.json"}),
    )

    resources = asyncio.run(mesh_mcp.mcp_server.list_resources())
    uris = {str(res.uri) for res in resources}
    assert {"mesh://agent-card", "mesh://services"} <= uris

    card_contents = asyncio.run(mesh_mcp.mcp_server.read_resource(AnyUrl("mesh://agent-card")))
    card = json.loads(card_contents[0].content)
    assert card["name"] == "Agentic Mesh API"
    assert card["mcp"]["transport"] == "streamable-http"
    assert card["mcp"]["url"] == "/mcp"

    services_contents = asyncio.run(mesh_mcp.mcp_server.read_resource(AnyUrl("mesh://services")))
    catalog = json.loads(services_contents[0].content)
    local_ids = {entry["id"]: entry for entry in catalog["local"]}
    assert local_ids["agentops.time"]["enabled"] is True
    assert catalog["federated"] == ["reference.lookup"]


def test_tool_calls_local_and_errors(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("AGENTOPS_TIME_ENABLED", raising=False)
    monkeypatch.delenv("AGENT_MESH_CARDS", raising=False)

    animal = asyncio.run(mesh_mcp.mcp_server.call_tool("animal_name", {}))
    assert not animal.is_error
    assert isinstance(animal.structured_content["name"], str)
    assert animal.structured_content["name"]

    report = asyncio.run(mesh_mcp.mcp_server.call_tool("monthly_report", {}))
    assert not report.is_error
    assert isinstance(report.structured_content["total_revenue"], int)

    try:
        asyncio.run(mesh_mcp.mcp_server.call_tool("agentops_time", {"timezone": "UTC"}))
        raise AssertionError("Expected ToolError when agentops.time is disabled")
    except ToolError as exc:
        assert "404" in str(exc)

    try:
        asyncio.run(mesh_mcp.mcp_server.call_tool("invoke_service", {"service": "missing.svc", "input": {}}))
        raise AssertionError("Expected ToolError for unknown service")
    except ToolError as exc:
        assert "404" in str(exc)

    async def fake_invoke(invocation):
        if invocation.service == "qa.answer":
            return InvocationResult(service="qa.answer", output={"answer": "Blue."})
        if invocation.service == "qa.answer.langchain":
            return InvocationResult(service="qa.answer.langchain", output={"answers": ["One", "Two"]})
        raise AssertionError(f"Unexpected service: {invocation.service}")

    monkeypatch.setattr(mesh_mcp, "invoke_gateway_service", fake_invoke)

    qa = asyncio.run(mesh_mcp.mcp_server.call_tool("qa_answer", {"query": "Sky color?"}))
    assert qa.structured_content == {"answer": "Blue."}

    parallel = asyncio.run(
        mesh_mcp.mcp_server.call_tool(
            "qa_answer_langchain",
            {"query": "First?", "other_query": "Second?"},
        )
    )
    assert parallel.structured_content == {"answers": ["One", "Two"]}

    monkeypatch.delenv("LOG_FILE", raising=False)
    try:
        asyncio.run(mesh_mcp.mcp_server.call_tool("event_search", {"query": "needle"}))
        raise AssertionError("Expected ToolError when LOG_FILE is unset")
    except ToolError as exc:
        assert "503" in str(exc)

    now = datetime.now(UTC)
    log_file = tmp_path / "events.jsonl"
    log_file.write_text(
        "\n".join([
            json.dumps({"timestamp": now.isoformat(), "level": "info", "message": "found needle here"}),
            json.dumps({"timestamp": (now - timedelta(hours=30)).isoformat(), "level": "info", "message": "stale needle"}),
            json.dumps({"timestamp": now.isoformat(), "level": "info", "message": "unrelated entry"}),
        ]),
        encoding="utf-8",
    )
    monkeypatch.setenv("LOG_FILE", str(log_file))
    found = asyncio.run(mesh_mcp.mcp_server.call_tool("event_search", {"query": "needle"}))
    assert not found.is_error
    assert len(found.structured_content["result"]) == 1
    assert found.structured_content["result"][0]["message"] == "found needle here"


def test_streamable_http_mcp_auth_and_protocol(monkeypatch) -> None:
    token = _make_token(monkeypatch)
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }
    init_request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "1.0"},
        },
    }

    with TestClient(app, base_url="http://127.0.0.1") as http_client:
        card = http_client.get("/.well-known/agent-card.json")
        assert card.status_code == 200
        assert card.json()["mcp"]["url"] == "http://127.0.0.1/mcp"

        unauth = http_client.post("/mcp", json=init_request)
        assert unauth.status_code == 401
        assert unauth.headers["www-authenticate"] == "Bearer"
        assert unauth.headers["cache-control"] == "no-store"

        init = http_client.post("/mcp", json=init_request, headers=headers)
        assert init.status_code == 200, init.text
        session_id = init.headers.get("mcp-session-id")
        assert session_id
        init_payload = _parse_mcp_response(init)
        assert init_payload["result"]["serverInfo"]["name"] == "Agentic Mesh API"
        assert "tools" in init_payload["result"]["capabilities"]
        assert "resources" in init_payload["result"]["capabilities"]

        session_headers = {**headers, "mcp-session-id": session_id}
        notif = http_client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers=session_headers,
        )
        assert notif.status_code in (200, 202)

        listed = http_client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            headers=session_headers,
        )
        assert listed.status_code == 200
        tool_names = {t["name"] for t in _parse_mcp_response(listed)["result"]["tools"]}
        assert "animal_name" in tool_names

        called = http_client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "animal_name", "arguments": {}},
            },
            headers=session_headers,
        )
        assert called.status_code == 200
        call_result = _parse_mcp_response(called)["result"]
        assert call_result.get("isError", False) is False
        assert isinstance(call_result["structuredContent"]["name"], str)
