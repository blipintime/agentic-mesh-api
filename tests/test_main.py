import asyncio
import logging
import platform

import httpx
from fastapi.testclient import TestClient

from agentic_mesh_api import fe_auth, main
from agentic_mesh_api.main import app
from passenger_wsgi import application

client = TestClient(app)


def test_read_root() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "message": "It works!",
        "python_version": platform.python_version(),
    }


def test_read_demo_default() -> None:
    response = client.get("/demo")
    assert response.status_code == 200
    assert response.json() == {"message": "Hello, world!"}


def test_read_demo_with_name() -> None:
    response = client.get("/demo", params={"name": "FastAPI"})
    assert response.status_code == 200
    assert response.json() == {"message": "Hello, FastAPI!"}


def test_create_demo_item() -> None:
    payload = {"name": "widget", "description": "A demo item"}
    response = client.post("/demo", json=payload)
    assert response.status_code == 201
    assert response.json() == {
        "message": "Item received",
        "item": payload,
    }


def test_passenger_wsgi_root() -> None:
    with httpx.Client(
        transport=httpx.WSGITransport(app=application),
        base_url="http://testserver",
    ) as wsgi_client:
        response = wsgi_client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "message": "It works!",
        "python_version": platform.python_version(),
    }


def test_log_hourly_logs_at_info(monkeypatch, caplog) -> None:
    async def stop_after_one_iteration(delay: float) -> None:
        assert delay == 60 * 60
        if stop_after_one_iteration.calls:
            raise asyncio.CancelledError
        stop_after_one_iteration.calls += 1

    stop_after_one_iteration.calls = 0
    monkeypatch.setattr(main.asyncio, "sleep", stop_after_one_iteration)

    async def run() -> None:
        try:
            await main.log_hourly()
        except asyncio.CancelledError:
            pass

    with caplog.at_level(logging.INFO, logger=main.logger.name):
        previous_propagate = main.logger.propagate
        main.logger.propagate = True
        try:
            asyncio.run(run())
        finally:
            main.logger.propagate = previous_propagate

    assert any(
        record.levelno == logging.INFO and record.message == "Hourly task ran."
        for record in caplog.records
    )


def test_passenger_wsgi_starts_hourly_task() -> None:
    import passenger_wsgi

    async def wait_for_callback() -> bool:
        return (
            passenger_wsgi.hourly_task is not None
            and passenger_wsgi.hourly_task.get_loop() is application.loop
            and not passenger_wsgi.hourly_task.done()
        )

    assert asyncio.run_coroutine_threadsafe(wait_for_callback(), application.loop).result(
        timeout=2
    )


def test_frontend_login_and_invoke_guard(monkeypatch):
    monkeypatch.setenv("fe_username", "tést")
    monkeypatch.setenv("fe_password", "sëcret")
    monkeypatch.setenv("FE_SESSION_SECRET", "a" * 32)
    monkeypatch.setattr(fe_auth, "time", lambda: 1000)
    credentials = {"fe_username": "tést", "fe_password": "sëcret"}
    invocation = {"service": "unknown.call", "input": {}}

    assert client.post("/api/invoke", json=invocation).status_code == 401
    for field in credentials:
        denied = client.post("/api/fe_login", json={**credentials, field: "wrong"})
        assert denied.status_code == 403
    malformed = client.post("/api/fe_login", json={"fe_password": credentials["fe_password"]})
    assert malformed.status_code == 422
    assert credentials["fe_password"] not in malformed.text

    response = client.post("/api/fe_login", json=credentials)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    session = response.json()
    assert session["token_type"] == "bearer"
    assert session["expires_in"] == 3600
    token = session["access_token"]
    authorization = {"Authorization": f"Bearer {token}"}
    monkeypatch.delenv("AGENT_MESH_CARDS", raising=False)
    assert client.post("/api/invoke", json=invocation, headers=authorization).status_code == 404

    replacement = "0" if token[-1] != "0" else "1"
    tampered = {"Authorization": f"Bearer {token[:-1]}{replacement}"}
    assert client.post("/api/invoke", json=invocation, headers=tampered).status_code == 401

    monkeypatch.setattr(fe_auth, "time", lambda: 4600)
    assert client.post("/api/invoke", json=invocation, headers=authorization).status_code == 401

    monkeypatch.delenv("FE_SESSION_SECRET")
    assert client.post("/api/fe_login", json=credentials).status_code == 503
    assert client.post("/api/invoke", json=invocation, headers=authorization).status_code == 401


def test_browser_session_survives_refresh(monkeypatch):
    monkeypatch.setenv("fe_username", "tester")
    monkeypatch.setenv("fe_password", "test-password")
    monkeypatch.setenv("FE_SESSION_SECRET", "a" * 32)
    monkeypatch.delenv("AGENT_MESH_CARDS", raising=False)
    invocation = {"service": "unknown.call", "input": {}}

    with TestClient(app, base_url="https://testserver") as browser:
        assert browser.get("/api/fe_session").status_code == 401
        login = browser.post(
            "/api/fe_login",
            json={"fe_username": "tester", "fe_password": "test-password"},
        )
        assert login.status_code == 200
        cookie = login.headers["set-cookie"]
        for attribute in ("__Host-fe-session=", "HttpOnly", "Secure", "SameSite=strict", "Max-Age=3600"):
            assert attribute in cookie

        refreshed = browser.get("/api/fe_session")
        assert refreshed.status_code == 200
        assert refreshed.json() == {"logged_in": True}
        assert refreshed.headers["cache-control"] == "no-store"
        assert browser.post("/api/invoke", json=invocation).status_code == 401
        response = browser.post("/api/invoke", json=invocation, headers={"X-FE-Session": "1"})
        assert response.status_code == 404

        monkeypatch.setenv("FE_SESSION_SECRET", "b" * 32)
        assert browser.get("/api/fe_session").status_code == 401
