"""Standards-compliant Model Context Protocol (MCP) server for Agentic Mesh API."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import HTTPException
from fastapi.exceptions import RequestValidationError
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.streamable_http_manager import StreamableHTTPASGIApp, StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field, ValidationError
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

from agent_mesh import (
    AnimalNameResult,
    Invocation,
    InvocationResult,
    MonthlyReportResult,
    ParallelAnswers,
    TextAnswer,
    agent_cards,
    invoke_service as invoke_gateway_service,
)
from agentops import TimeResult
from app_logging import search_event_log
from fe_auth import is_authenticated

API_TITLE = "Agentic Mesh API"
API_VERSION = "0.1.0"

_DEFAULT_ALLOWED_HOSTS = [
    "127.0.0.1",
    "127.0.0.1:*",
    "localhost",
    "localhost:*",
    "[::1]",
    "[::1]:*",
]
_DEFAULT_ALLOWED_ORIGINS = [
    "http://127.0.0.1:*",
    "http://localhost:*",
    "http://[::1]:*",
    "https://127.0.0.1:*",
    "https://localhost:*",
    "https://[::1]:*",
]

mcp_server = MCPServer(
    name=API_TITLE,
    title=API_TITLE,
    description="Authenticated MCP server exposing Agentic Mesh API services, log search, and gateway discovery metadata.",
    instructions=(
        "Use the typed service tools for built-in gateway capabilities "
        "(animal_name, monthly_report, qa_answer, qa_answer_langchain, agentops_time, event_search). "
        "Use invoke_service for federated A2A peers configured in AGENT_MESH_CARDS. "
        "Read mesh://agent-card and mesh://services for discovery metadata."
    ),
    version=API_VERSION,
)


def _format_validation_error(exc: RequestValidationError) -> str:
    details = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = err.get("msg", "Invalid input")
        details.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(details) if details else "Invalid input"


async def _call_gateway(service: str, payload: dict[str, Any]) -> InvocationResult:
    try:
        return await invoke_gateway_service(Invocation(service=service, input=payload))
    except RequestValidationError as exc:
        raise ToolError(f"Invalid input for {service}: {_format_validation_error(exc)}") from None
    except HTTPException as exc:
        raise ToolError(f"{service} failed ({exc.status_code}): {exc.detail}") from None
    except ValidationError:
        raise ToolError(f"Invalid service identifier or payload for {service}") from None


def build_agent_card(*, base_url: str | None = None) -> dict[str, object]:
    """Build gateway agent card metadata matching /.well-known/agent-card.json."""
    prefix = base_url.rstrip("/") if base_url else ""
    return {
        "name": API_TITLE,
        "description": "Authenticated gateway for question answering: revenue reports, and other lookups.",
        "version": API_VERSION,
        "documentationUrl": f"{prefix}/docs" if prefix else "/docs",
        "supportedInterfaces": [
            {
                "url": f"{prefix}/a2a" if prefix else "/a2a",
                "protocolBinding": "HTTP+JSON",
                "protocolVersion": "1.0",
            },
        ],
        "securitySchemes": {"bearer": {"httpAuthSecurityScheme": {"scheme": "bearer"}}},
        "securityRequirements": [{"schemes": {"bearer": {"scopes": []}}}],
        "capabilities": {},
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain"],
        "skills": [
            {
                "id": "animal.name",
                "name": "Random animal name",
                "description": "Return the name of a randomly selected animal. Send an empty input object.",
                "tags": ["animals", "random"],
            },
            {
                "id": "monthly.report",
                "name": "Sample monthly revenue report",
                "description": "Send the text monthly.report to receive a randomly generated total_revenue.",
                "tags": ["revenue", "random"],
                "outputModes": ["application/json"],
            },
        ],
        "invoke": {
            "url": f"{prefix}/api/invoke" if prefix else "/api/invoke",
            "method": "POST",
            "authentication": "bearer",
            "bodyFields": ["service", "input"],
        },
        "mcp": {
            "url": f"{prefix}/mcp" if prefix else "/mcp",
            "transport": "streamable-http",
            "authentication": "bearer",
        },
    }


def _list_services_catalog() -> dict[str, object]:
    federated: list[str] = []
    registry_error: str | None = None
    try:
        cards = agent_cards.validate_json(os.getenv("AGENT_MESH_CARDS", "{}"))
        federated = sorted(cards.keys())
    except ValidationError:
        registry_error = "AGENT_MESH_CARDS is misconfigured"

    catalog: dict[str, object] = {
        "local": [
            {"id": "animal.name", "tool": "animal_name", "enabled": True},
            {"id": "monthly.report", "tool": "monthly_report", "enabled": True},
            {
                "id": "qa.answer",
                "tool": "qa_answer",
                "enabled": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
            },
            {
                "id": "qa.answer.langchain",
                "tool": "qa_answer_langchain",
                "enabled": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
            },
            {
                "id": "agentops.time",
                "tool": "agentops_time",
                "enabled": os.getenv("AGENTOPS_TIME_ENABLED") == "true",
            },
        ],
        "federated": federated,
    }
    if registry_error:
        catalog["registry_error"] = registry_error
    return catalog


@mcp_server.tool(
    name="animal_name",
    title="Random Animal Name",
    description="Return the name of a randomly selected animal (gateway service: animal.name).",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
)
async def animal_name() -> AnimalNameResult:
    result = await _call_gateway("animal.name", {})
    return AnimalNameResult.model_validate(result.output)


@mcp_server.tool(
    name="monthly_report",
    title="Sample Monthly Revenue Report",
    description="Return a sample monthly revenue report integer (gateway service: monthly.report).",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
)
async def monthly_report() -> MonthlyReportResult:
    result = await _call_gateway("monthly.report", {})
    return MonthlyReportResult.model_validate(result.output)


@mcp_server.tool(
    name="qa_answer",
    title="Answer Question (ADK)",
    description="Answer a question using Google ADK with Gemini, optionally augmented by Qdrant RAG (gateway service: qa.answer).",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=True,
    ),
)
async def qa_answer(
    query: Annotated[str, Field(min_length=1, max_length=4000, description="Question to answer.")],
) -> TextAnswer:
    result = await _call_gateway("qa.answer", {"query": query})
    return TextAnswer.model_validate(result.output)


@mcp_server.tool(
    name="qa_answer_langchain",
    title="Answer Two Questions in Parallel (LangChain)",
    description="Answer two questions in parallel via LangChain and Gemini (gateway service: qa.answer.langchain).",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=True,
    ),
)
async def qa_answer_langchain(
    query: Annotated[str, Field(min_length=1, max_length=4000, description="First question to answer.")],
    other_query: Annotated[str, Field(min_length=1, max_length=4000, description="Second question to answer.")],
) -> ParallelAnswers:
    result = await _call_gateway(
        "qa.answer.langchain",
        {"query": query, "other_query": other_query},
    )
    return ParallelAnswers.model_validate(result.output)


@mcp_server.tool(
    name="agentops_time",
    title="Current Time by Timezone",
    description="Look up the current local and UTC time for an IANA timezone via AgentOps (gateway service: agentops.time). Requires AGENTOPS_TIME_ENABLED=true.",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=True,
    ),
)
async def agentops_time(
    timezone: Annotated[str, Field(min_length=1, max_length=128, description="IANA timezone name, e.g. Asia/Tokyo.")],
) -> TimeResult:
    result = await _call_gateway("agentops.time", {"timezone": timezone})
    return TimeResult.model_validate(result.output)


@mcp_server.tool(
    name="invoke_service",
    title="Invoke Gateway Service",
    description="Invoke any registered gateway service by dotted identifier, including federated A2A peers configured in AGENT_MESH_CARDS.",
    annotations=ToolAnnotations(
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=True,
    ),
)
async def invoke_service(
    service: Annotated[str, Field(description="Dotted service identifier, e.g. reference.lookup.")],
    input: Annotated[dict[str, Any] | None, Field(description="Service input payload object.")] = None,
) -> InvocationResult:
    return await _call_gateway(service, input or {})


@mcp_server.tool(
    name="event_search",
    title="Search Recent Event Logs",
    description="Search structured log entries from the last 24 hours matching a substring query. Requires LOG_FILE to be configured.",
    annotations=ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def event_search(
    query: Annotated[str, Field(min_length=1, description="Substring to match in recent log entries.")],
) -> list[dict[str, str]]:
    if not query:
        raise ToolError("query must be non-empty")
    try:
        return await asyncio.to_thread(search_event_log, query)
    except HTTPException as exc:
        raise ToolError(f"event_search failed ({exc.status_code}): {exc.detail}") from None


@mcp_server.resource(
    "mesh://agent-card",
    name="agent_card",
    title="Gateway Agent Card",
    description="Discovery metadata describing the Agentic Mesh API gateway and its interfaces.",
    mime_type="application/json",
)
def read_agent_card_resource() -> str:
    return json.dumps(build_agent_card(), indent=2)


@mcp_server.resource(
    "mesh://services",
    name="services",
    title="Available Mesh Services",
    description="Catalog of local and federated services currently registered on the gateway.",
    mime_type="application/json",
)
def read_services_resource() -> str:
    return json.dumps(_list_services_catalog(), indent=2)


def _split_csv_env(name: str) -> list[str]:
    raw = os.getenv(name, "")
    return [item.strip() for item in raw.split(",") if item.strip()]


def build_transport_security() -> TransportSecuritySettings:
    allowed_hosts = _split_csv_env("MCP_ALLOWED_HOSTS") or list(_DEFAULT_ALLOWED_HOSTS)
    allowed_origins = _split_csv_env("MCP_ALLOWED_ORIGINS") or list(_DEFAULT_ALLOWED_ORIGINS)
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
    )


class AuthenticatedMCPApp:
    """ASGI wrapper enforcing gateway bearer/cookie auth and managing MCP lifespan."""

    def __init__(self, server: MCPServer[Any], *, stateless_http: bool = False) -> None:
        self._server = server
        self._stateless_http = stateless_http
        self._inner: StreamableHTTPASGIApp | None = None

    @asynccontextmanager
    async def run(self) -> AsyncIterator[None]:
        manager = StreamableHTTPSessionManager(
            app=self._server._lowlevel_server,
            stateless=self._stateless_http,
            security_settings=build_transport_security(),
        )
        self._inner = StreamableHTTPASGIApp(manager)
        try:
            async with manager.run():
                yield
        finally:
            self._inner = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            request = Request(scope, receive=receive)
            if not is_authenticated(
                authorization=request.headers.get("authorization"),
                cookies=request.cookies,
                method=request.method,
                x_fe_session=request.headers.get("x-fe-session"),
            ):
                response = JSONResponse(
                    {"detail": "Login required"},
                    status_code=401,
                    headers={
                        "WWW-Authenticate": "Bearer",
                        "Cache-Control": "no-store",
                    },
                )
                await response(scope, receive, send)
                return
            if self._inner is None:
                response = JSONResponse(
                    {"detail": "MCP server is not running"},
                    status_code=503,
                )
                await response(scope, receive, send)
                return
            await self._inner(scope, receive, send)


def create_mcp_asgi_app(*, stateless_http: bool = False) -> AuthenticatedMCPApp:
    """Create the authenticated Streamable HTTP ASGI handler for /mcp."""
    return AuthenticatedMCPApp(mcp_server, stateless_http=stateless_http)


def main() -> None:
    """Run the MCP server over stdio transport."""
    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
