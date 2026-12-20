import hmac
import logging
import os
import re
import secrets
from collections.abc import Mapping
from time import time
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, SecretStr

router = APIRouter()
logger = logging.getLogger("mywebsite_api.fe_auth")
bearer = HTTPBearer(auto_error=False)
TOKEN_LIFETIME = 3600
SESSION_COOKIE = "__Host-fe-session"
TOKEN_FORMAT = re.compile(r"[0-9]{1,12}\.[0-9a-f]{32}\.[0-9a-f]{64}")


class LoginRequest(BaseModel):
    fe_username: str
    fe_password: SecretStr


class LoginResult(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = TOKEN_LIFETIME


def sign_token(payload: str, key: str) -> str:
    signature = hmac.digest(key.encode(), payload.encode("ascii"), "sha256").hex()
    return f"{payload}.{signature}"


@router.post("/api/fe_login")
def login(credentials: LoginRequest, request: Request, response: Response) -> LoginResult:
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(415, "Login requires application/json")

    username = os.getenv("fe_username")
    password = os.getenv("fe_password")
    key = os.getenv("FE_SESSION_SECRET", "")
    if not username or not password or len(key) < 32:
        raise HTTPException(503, "Frontend login is unavailable")

    username_matches = hmac.compare_digest(
        credentials.fe_username.encode(errors="surrogatepass"),
        username.encode(errors="surrogatepass"),
    )
    password_matches = hmac.compare_digest(
        credentials.fe_password.get_secret_value().encode(errors="surrogatepass"),
        password.encode(errors="surrogatepass"),
    )
    if not (username_matches and password_matches):
        raise HTTPException(403, "Invalid credentials")

    payload = f"{int(time()) + TOKEN_LIFETIME}.{secrets.token_hex(16)}"
    response.headers["Cache-Control"] = "no-store"
    token = sign_token(payload, key)
    response.set_cookie(
        SESSION_COOKIE,
        token,
        max_age=TOKEN_LIFETIME,
        httponly=True,
        secure=True,
        samesite="strict",
    )
    return LoginResult(access_token=token)


def is_authenticated(
    *,
    authorization: str | None = None,
    cookies: Mapping[str, str] | None = None,
    method: str = "GET",
    x_fe_session: str | None = None,
) -> bool:
    token = ""
    if authorization:
        scheme, _, value = authorization.partition(" ")
        if scheme.lower() == "bearer":
            token = value.strip()
    elif cookies and (method == "GET" or x_fe_session == "1"):
        token = cookies.get(SESSION_COOKIE, "")

    key = os.getenv("FE_SESSION_SECRET", "")
    if len(key) >= 32 and TOKEN_FORMAT.fullmatch(token):
        payload, _ = token.rsplit(".", 1)
        expires_at, _ = payload.split(".", 1)
        if hmac.compare_digest(token, sign_token(payload, key)) and time() < int(expires_at):
            return True
    return False


def require_login(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> None:
    authorization = f"Bearer {credentials.credentials}" if credentials else request.headers.get("authorization")
    if is_authenticated(
        authorization=authorization,
        cookies=request.cookies,
        method=request.method,
        x_fe_session=request.headers.get("x-fe-session"),
    ):
        return

    if request.scope.get("endpoint") is session_status:
        logger.error(
            "Frontend session check failed",
            extra={"route": "/api/fe_session", "status_code": 401},
        )

    raise HTTPException(
        401,
        "Login required",
        headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"},
    )


@router.get("/api/fe_session", dependencies=[Depends(require_login)])
def session_status(response: Response) -> dict[str, bool]:
    response.headers["Cache-Control"] = "no-store"
    return {"logged_in": True}
