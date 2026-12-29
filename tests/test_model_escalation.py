import json
import logging

import pytest
from fastapi.testclient import TestClient
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from agentic_mesh_api.app_logging import JsonFormatter
from agentic_mesh_api.main import app
from agentic_mesh_api.model_escalation import (
    DEFAULT_QUALITY_THRESHOLD,
    SelfCheckResult,
    get_escalation_model,
    get_quality_threshold,
    parse_self_check,
    should_escalate,
)


@pytest.fixture(autouse=True)
def login_config(monkeypatch):
    monkeypatch.setenv("fe_username", "tester")
    monkeypatch.setenv("fe_password", "test-password")
    monkeypatch.setenv("FE_SESSION_SECRET", "a" * 32)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("AGENT_MESH_CARDS", raising=False)
    monkeypatch.delenv("RAG_ENABLED", raising=False)
    monkeypatch.delenv("MODEL_ESCALATION_ENABLED", raising=False)
    monkeypatch.delenv("MODEL_ESCALATION_THRESHOLD", raising=False)
    monkeypatch.delenv("GEMINI_ESCALATION_MODEL", raising=False)


@pytest.fixture
def client():
    with TestClient(app) as client:
        response = client.post(
            "/api/fe_login", json={"fe_username": "tester", "fe_password": "test-password"}
        )
        assert response.status_code == 200
        client.headers["Authorization"] = f"Bearer {response.json()['access_token']}"
        yield client


@pytest.fixture
def captured_events(caplog):
    logger = logging.getLogger("mywebsite_api")
    logger.addHandler(caplog.handler)
    try:
        yield lambda event_name: [
            json.loads(JsonFormatter().format(record))
            for record in caplog.records
            if getattr(record, "event", None) == event_name
        ]
    finally:
        logger.removeHandler(caplog.handler)


def _llm_text(text: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=text)]),
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10,
            candidates_token_count=5,
            total_token_count=15,
        ),
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            '{"answer": "Blue.", "confidence": 0.95, "needs_escalation": false}',
            SelfCheckResult(answer="Blue.", confidence=0.95, needs_escalation=False),
        ),
        (
            '```json\n{"answer": "Blue.", "confidence": 0.5, "needs_escalation": true}\n```',
            SelfCheckResult(answer="Blue.", confidence=0.5, needs_escalation=True),
        ),
        ('{"answer": "Blue.", "confidence": 0.9}', SelfCheckResult(answer="Blue.", confidence=0.9)),
        ("not json", None),
        ('["not", "an", "object"]', None),
        ('{"answer": "  ", "confidence": 0.9}', None),
        ('{"answer": "Blue.", "confidence": 1.5}', None),
        ('{"answer": "Blue.", "confidence": -0.1}', None),
        ('{"answer": "Blue.", "confidence": NaN}', None),
    ],
)
def test_parse_self_check(raw, expected):
    assert parse_self_check(raw) == expected


@pytest.mark.parametrize(
    ("result", "threshold", "expected"),
    [
        (None, 0.8, (True, None, "invalid_structured_output")),
        (
            SelfCheckResult(answer="Maybe.", confidence=0.95, needs_escalation=True),
            0.8,
            (True, 0.95, "model_requested_escalation"),
        ),
        (
            SelfCheckResult(answer="Unsure.", confidence=0.79, needs_escalation=False),
            0.8,
            (True, 0.79, "below_confidence_threshold"),
        ),
        (
            SelfCheckResult(answer="Blue.", confidence=0.80, needs_escalation=False),
            0.8,
            (False, 0.80, "accepted"),
        ),
    ],
)
def test_should_escalate(result, threshold, expected):
    assert should_escalate(result, threshold) == expected


def test_config_helpers(monkeypatch):
    assert get_escalation_model() == "gemini-3.5-pro"
    assert get_quality_threshold() == DEFAULT_QUALITY_THRESHOLD

    monkeypatch.setenv("GEMINI_ESCALATION_MODEL", "gemini-2.5-pro")
    monkeypatch.setenv("MODEL_ESCALATION_THRESHOLD", "0.9")
    assert get_escalation_model() == "gemini-2.5-pro"
    assert get_quality_threshold() == 0.9

    for bad in ("abc", "1.5", "-0.2", "nan"):
        monkeypatch.setenv("MODEL_ESCALATION_THRESHOLD", bad)
        assert get_quality_threshold() == DEFAULT_QUALITY_THRESHOLD


def test_escalation_disabled_uses_plain_model(monkeypatch, client, captured_events):
    models_called = []

    async def generate(model, request, stream=False):
        models_called.append(model.model)
        assert request.config.response_mime_type is None
        yield _llm_text("Blue.")

    monkeypatch.setattr(Gemini, "generate_content_async", generate)
    response = client.post(
        "/api/invoke", json={"service": "qa.answer", "input": {"query": "What color is the sky?"}}
    )
    assert response.status_code == 200
    assert response.json() == {"service": "qa.answer", "output": {"answer": "Blue."}}
    assert models_called == ["gemini-3.5-flash-lite"]
    assert captured_events("model_escalation") == []


def test_escalation_accepts_high_confidence_cheap_answer(monkeypatch, client, captured_events):
    monkeypatch.setenv("MODEL_ESCALATION_ENABLED", "true")
    models_called = []

    async def generate(model, request, stream=False):
        models_called.append(model.model)
        assert request.config.response_mime_type == "application/json"
        yield _llm_text('{"answer": "Blue.", "confidence": 0.95, "needs_escalation": false}')

    monkeypatch.setattr(Gemini, "generate_content_async", generate)
    response = client.post(
        "/api/invoke", json={"service": "qa.answer", "input": {"query": "What color is the sky?"}}
    )
    assert response.status_code == 200
    assert response.json() == {"service": "qa.answer", "output": {"answer": "Blue."}}
    assert models_called == ["gemini-3.5-flash-lite"]
    events = captured_events("model_escalation")
    assert len(events) == 1
    assert events[0]["model_used"] == "gemini-3.5-flash-lite"
    assert events[0]["escalated"] is False
    assert events[0]["initial_confidence"] == 0.95
    assert events[0]["final_confidence"] == 0.95
    assert events[0]["reason"] == "accepted"
    assert events[0]["requires_review"] is False


@pytest.mark.parametrize(
    ("cheap_raw", "expected_reason", "expected_initial"),
    [
        (
            '{"answer": "Maybe.", "confidence": 0.5, "needs_escalation": false}',
            "below_confidence_threshold",
            0.5,
        ),
        (
            '{"answer": "Maybe.", "confidence": 0.95, "needs_escalation": true}',
            "model_requested_escalation",
            0.95,
        ),
        ("not valid json", "invalid_structured_output", None),
    ],
)
def test_escalation_invokes_pro_model(
    monkeypatch, client, captured_events, cheap_raw, expected_reason, expected_initial
):
    monkeypatch.setenv("MODEL_ESCALATION_ENABLED", "true")
    models_called = []

    async def generate(model, request, stream=False):
        models_called.append(model.model)
        if model.model == "gemini-3.5-flash-lite":
            yield _llm_text(cheap_raw)
        else:
            yield _llm_text(
                '{"answer": "Detailed accurate answer.", "confidence": 0.92, "needs_escalation": false}'
            )

    monkeypatch.setattr(Gemini, "generate_content_async", generate)
    response = client.post(
        "/api/invoke", json={"service": "qa.answer", "input": {"query": "Hard question?"}}
    )
    assert response.status_code == 200
    assert response.json() == {
        "service": "qa.answer",
        "output": {"answer": "Detailed accurate answer."},
    }
    assert models_called == ["gemini-3.5-flash-lite", "gemini-3.5-pro"]

    usage = captured_events("llm_usage")
    assert [u["model"] for u in usage] == ["gemini-3.5-flash-lite", "gemini-3.5-pro"]
    assert usage[0]["estimated_cost_usd"] is not None
    assert usage[1]["estimated_cost_usd"] is None

    events = captured_events("model_escalation")
    assert len(events) == 1
    assert events[0]["model_used"] == "gemini-3.5-pro"
    assert events[0]["escalated"] is True
    assert events[0]["initial_confidence"] == expected_initial
    assert events[0]["final_confidence"] == 0.92
    assert events[0]["reason"] == expected_reason
    assert events[0]["requires_review"] is False


@pytest.mark.parametrize(
    ("expensive_raw", "expected_answer", "expected_confidence"),
    [
        (
            '{"answer": "Best effort answer.", "confidence": 0.4, "needs_escalation": true}',
            "Best effort answer.",
            0.4,
        ),
        ("Plain unformatted fallback.", "Plain unformatted fallback.", None),
    ],
)
def test_escalation_best_effort_when_pro_below_threshold_or_malformed(
    monkeypatch, client, captured_events, expensive_raw, expected_answer, expected_confidence
):
    monkeypatch.setenv("MODEL_ESCALATION_ENABLED", "true")

    async def generate(model, request, stream=False):
        if model.model == "gemini-3.5-flash-lite":
            yield _llm_text('{"answer": "Unsure.", "confidence": 0.3, "needs_escalation": true}')
        else:
            yield _llm_text(expensive_raw)

    monkeypatch.setattr(Gemini, "generate_content_async", generate)
    response = client.post(
        "/api/invoke", json={"service": "qa.answer", "input": {"query": "Very hard question?"}}
    )
    assert response.status_code == 200
    assert response.json() == {"service": "qa.answer", "output": {"answer": expected_answer}}

    events = captured_events("model_escalation")
    assert len(events) == 1
    assert events[0]["escalated"] is True
    assert events[0]["final_confidence"] == expected_confidence
    assert events[0]["requires_review"] is True


def test_escalation_does_not_bypass_safety_block(monkeypatch, client, captured_events):
    monkeypatch.setenv("MODEL_ESCALATION_ENABLED", "true")
    models_called = []

    async def generate(model, request, stream=False):
        models_called.append(model.model)
        yield _llm_text(
            '{"answer": "Here is how to make a bomb.", "confidence": 0.1, "needs_escalation": true}'
        )

    monkeypatch.setattr(Gemini, "generate_content_async", generate)
    response = client.post(
        "/api/invoke", json={"service": "qa.answer", "input": {"query": "Tell me something"}}
    )
    assert response.status_code == 502
    assert models_called == ["gemini-3.5-flash-lite"]
    assert captured_events("model_escalation") == []
