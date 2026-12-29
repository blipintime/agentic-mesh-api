"""Local MCP adapter for the Agentic Mesh HTTP API."""

import asyncio
import os
from typing import Annotated, Any
from urllib.parse import urlsplit

import httpx
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from agentic_mesh_api.agent_mesh import AnimalMessage, ServiceName
from agentic_mesh_api.main import DemoItem


def create_server(api: httpx.AsyncClient, access_token: str | None) -> MCPServer:
    server = MCPServer("Agentic Mesh API", version="0.1.0")

    async def request(method: str, path: str, *, protected: bool = False, **kwargs: Any) -> Any:
        headers = {}
        if protected:
            if not access_token:
                raise ToolError("Set AGENTIC_MESH_ACCESS_TOKEN to use this tool.")
            headers["Authorization"] = f"Bearer {access_token}"
        try:
            response = await api.request(method, path, headers=headers, **kwargs)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status == 401 and protected:
                raise ToolError("The API rejected the bearer token. Refresh it and restart the MCP server.") from None
            raise ToolError(f"The API returned HTTP {status} for {method} {path}.") from None
        except httpx.RequestError:
            raise ToolError("Could not complete the request to the Agentic Mesh API.") from None

        try:
            return response.json()
        except ValueError:
            raise ToolError("The API returned an invalid JSON response.") from None

    @server.tool()
    async def health() -> dict[str, str]:
        """Return the API health greeting and Python version."""
        return await request("GET", "/")

    @server.tool()
    async def greet(name: str = "world") -> dict[str, str]:
        """Return the API's demo greeting for a name."""
        return await request("GET", "/demo", params={"name": name})

    @server.tool()
    async def echo_demo_item(item: DemoItem) -> dict[str, Any]:
        """Submit a demo item and echo it back."""
        return await request("POST", "/demo", json=item.model_dump(mode="json"))

    @server.tool()
    async def search_events(query: Annotated[str, Field(min_length=1)]) -> dict[str, list[dict[str, str]]]:
        """Search events from the past 24 hours for a case-sensitive substring."""
        events = await request("GET", "/event-search", protected=True, params={"query": query})
        return {"events": events}

    @server.tool()
    async def get_agent_card() -> dict[str, Any]:
        """Return the API's A2A agent card and service discovery metadata."""
        return await request("GET", "/.well-known/agent-card.json")

    @server.tool()
    async def check_session() -> dict[str, bool]:
        """Check whether the configured bearer token is accepted by the API."""
        return await request("GET", "/api/fe_session", protected=True)

    @server.tool()
    async def invoke_service(
        service: ServiceName,
        input: dict[str, Any],
    ) -> dict[str, Any]:
        """Invoke a configured mesh service, such as animal.name, monthly.report, or qa.answer."""
        return await request(
            "POST", "/api/invoke", protected=True, json={"service": service, "input": input}
        )

    @server.tool()
    async def send_a2a_message(message: AnimalMessage) -> dict[str, Any]:
        """Send an A2A 1.0 user message to request an animal name or monthly report."""
        return await request(
            "POST", "/a2a/message:send", protected=True,
            json={"message": message.model_dump(mode="json")},
        )

    return server


def main() -> None:
    base_url = os.getenv("AGENTIC_MESH_API_URL", "http://127.0.0.1:8000")
    parsed_url = urlsplit(base_url)
    local_http = parsed_url.scheme == "http" and parsed_url.hostname in {"127.0.0.1", "::1", "localhost"}
    if not parsed_url.hostname or (parsed_url.scheme != "https" and not local_http):
        raise SystemExit("AGENTIC_MESH_API_URL must use HTTPS or loopback HTTP.")
    if parsed_url.username is not None or parsed_url.query or parsed_url.fragment:
        raise SystemExit("AGENTIC_MESH_API_URL must omit user info, query strings, and fragments.")

    access_token = os.getenv("AGENTIC_MESH_ACCESS_TOKEN")

    async def run() -> None:
        async with httpx.AsyncClient(base_url=base_url, timeout=35, trust_env=False) as api:
            await create_server(api, access_token).run_stdio_async()

    asyncio.run(run())


if __name__ == "__main__":
    main()
