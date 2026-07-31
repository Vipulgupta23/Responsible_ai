"""JWT issuing and validation helpers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import settings


security = HTTPBearer(auto_error=False)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def create_user_token(username: str, scopes: list[str]) -> str:
    payload = {
        "sub": username,
        "role": "user",
        "scope": scopes,
        "iss": settings.jwt_issuer,
        "aud": settings.orchestrator_audience,
        "iat": int(_utc_now().timestamp()),
        "exp": int((_utc_now() + timedelta(minutes=settings.user_token_minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def create_service_token(audience: str) -> str:
    payload = {
        "sub": "agent-marketplace-orchestrator",
        "role": "service",
        "scope": ["task:invoke"],
        "iss": settings.jwt_issuer,
        "aud": audience,
        "iat": int(_utc_now().timestamp()),
        "exp": int((_utc_now() + timedelta(minutes=settings.service_token_minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def decode_token(token: str, audience: Optional[str] = None) -> Dict[str, Any]:
    try:
        kwargs: Dict[str, Any] = {"algorithms": ["HS256"], "issuer": settings.jwt_issuer}
        if audience:
            kwargs["audience"] = audience
        return jwt.decode(token, settings.jwt_secret, **kwargs)
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid token: {exc}",
        ) from exc


def require_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> Dict[str, Any]:
    if not credentials:
        raise HTTPException(status_code=401, detail="Missing bearer token")
    payload = decode_token(credentials.credentials, audience=settings.orchestrator_audience)
    if payload.get("role") != "user":
        raise HTTPException(status_code=403, detail="User token required")
    return payload


def require_scope(required_scope: str):
    def _dependency(payload: Dict[str, Any] = Depends(require_user)) -> Dict[str, Any]:
        scopes = payload.get("scope", [])
        if required_scope not in scopes:
            raise HTTPException(status_code=403, detail=f"Missing scope: {required_scope}")
        return payload

    return _dependency


def require_service_token(token: str, audience: str) -> Dict[str, Any]:
    payload = decode_token(token, audience=audience)
    if payload.get("role") != "service":
        raise HTTPException(status_code=403, detail="Service token required")
    return payload
