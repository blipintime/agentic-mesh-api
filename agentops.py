from typing import Annotated
from uuid import uuid4

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, StringConstraints

TIME_URL = "https://agentops.tools/a2a"


class TimeQuery(BaseModel):
    timezone: Annotated[
        str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=128)
    ]


class TimeResult(BaseModel):
    timezone: Annotated[str, StringConstraints(min_length=1)]
    iso: Annotated[str, StringConstraints(min_length=1)]
    utc: Annotated[str, StringConstraints(min_length=1)]


class DataPart(BaseModel):
    data: dict | None = None


class AgentMessage(BaseModel):
    parts: list[DataPart]


class SendMessageResult(BaseModel):
    message: AgentMessage


async def lookup_time(request: TimeQuery) -> TimeResult:
    message_id = uuid4().hex
    payload = {
        "jsonrpc": "2.0",
        "id": message_id,
        "method": "SendMessage",
        "params": {
            "message": {
                "messageId": message_id,
                "role": "ROLE_USER",
                "parts": [{"data": {"skill": "time.now", "input": request.model_dump()}}],
            }
        },
    }

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.post(TIME_URL, headers={"A2A-Version": "1.0"}, json=payload)
        if response.status_code == 429:
            raise HTTPException(429, "AgentOps quota exhausted")
        if response.status_code == 504:
            raise TimeoutError
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise TimeoutError from exc
    except httpx.HTTPError:
        raise HTTPException(502, "AgentOps request failed") from None

    try:
        reply = response.json()
        if not isinstance(reply, dict) or "error" in reply:
            raise ValueError
        message = SendMessageResult.model_validate(reply.get("result")).message
        envelopes = [part.data for part in message.parts if part.data is not None]
        if len(envelopes) != 1:
            raise ValueError
        envelope = envelopes[0]
        if envelope.get("ok") is True:
            return TimeResult.model_validate(envelope.get("data"))
        if envelope.get("ok") is False and isinstance(error := envelope.get("error"), dict):
            code = error.get("code")
            if code in ("INVALID_INPUT", "UNSUPPORTED"):
                raise HTTPException(422, "AgentOps rejected the timezone")
            if code == "RATE_LIMITED":
                raise HTTPException(429, "AgentOps quota exhausted")
            if code == "TIMEOUT":
                raise TimeoutError
    except (ValueError):
        raise HTTPException(502, "Invalid AgentOps response") from None

    raise HTTPException(502, "AgentOps request failed")
