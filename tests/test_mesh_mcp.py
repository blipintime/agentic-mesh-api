import asyncio

import httpx
import pytest

from agentic_mesh_api.main import app

pytest.importorskip("mcp")

from mcp import Client

from agentic_mesh_api.mesh_mcp import create_server


def test_mcp_tools_preserve_api_authentication_and_validation(monkeypatch):
    monkeypatch.setenv("fe_username", "mcp-test")
    monkeypatch.setenv("fe_password", "test-password")
    monkeypatch.setenv("FE_SESSION_SECRET", "mcp-test-signing-secret-with-enough-characters")

    async def exercise_tools():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as api:
            login = await api.post(
                "/api/fe_login",
                json={"fe_username": "mcp-test", "fe_password": "test-password"},
            )
            assert login.status_code == 200
            token = login.json()["access_token"]

            async with Client(create_server(api, token), mode="2026-07-28") as client:
                tools = (await client.list_tools()).tools
                assert {tool.name for tool in tools} == {
                    "health", "greet", "echo_demo_item", "search_events",
                    "get_agent_card", "check_session", "invoke_service", "send_a2a_message",
                }
                assert all(tool.input_schema["type"] == "object" for tool in tools)

                greeting = await client.call_tool("greet", {"name": "MCP"})
                assert greeting.structured_content == {"message": "Hello, MCP!"}
                assert (await client.call_tool("check_session")).structured_content == {"logged_in": True}

                report = await client.call_tool(
                    "invoke_service", {"service": "monthly.report", "input": {}}
                )
                assert report.structured_content["service"] == "monthly.report"
                assert isinstance(report.structured_content["output"]["total_revenue"], int)

                invalid = await client.call_tool(
                    "invoke_service", {"service": "monthly.report", "input": {"extra": True}}
                )
                assert invalid.is_error
                assert "HTTP 422" in invalid.content[0].text

            async with Client(create_server(api, "expired-or-invalid")) as client:
                denied = await client.call_tool("check_session")
                assert denied.is_error
                assert "rejected the bearer token" in denied.content[0].text

    asyncio.run(exercise_tools())
