"""Authentication utilities: password hashing, JWT tokens, FastAPI dependencies."""
from __future__ import annotations

import secrets
from datetime import datetime, timezone, timedelta
from typing import Optional

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from server.config import settings
from server.db import get_connection

_bearer_scheme = HTTPBearer(auto_error=False)

ACCESS_TOKEN_EXPIRY = timedelta(minutes=15)
REFRESH_TOKEN_EXPIRY = timedelta(days=7)


# ── Password hashing ────────────────────────────────────────────────────────


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, hashed: str) -> bool:
    return bcrypt.checkpw(password.encode(), hashed.encode())


# ── JWT helpers ──────────────────────────────────────────────────────────────


def create_access_token(user_id: int, role: str, email: str, display_name: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "role": role,
        "email": email,
        "display_name": display_name,
        "iat": now,
        "exp": now + ACCESS_TOKEN_EXPIRY,
        "type": "access",
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def create_refresh_token(user_id: int) -> tuple[str, datetime]:
    """Create and persist a refresh token. Returns (token_str, expires_at)."""
    token = secrets.token_urlsafe(48)
    expires_at = datetime.now(timezone.utc) + REFRESH_TOKEN_EXPIRY
    now_str = datetime.now(timezone.utc).isoformat()

    conn = get_connection()
    conn.execute(
        "INSERT INTO refresh_tokens (user_id, token, expires_at, created_at) VALUES (?, ?, ?, ?)",
        (user_id, token, expires_at.isoformat(), now_str),
    )
    conn.commit()
    return token, expires_at


def validate_refresh_token(token: str) -> Optional[dict]:
    """Validate a refresh token and return the associated user, or None."""
    conn = get_connection()
    row = conn.execute(
        "SELECT rt.user_id, rt.expires_at, u.email, u.role, u.display_name, u.must_reset_pw, u.is_active "
        "FROM refresh_tokens rt JOIN users u ON rt.user_id = u.id WHERE rt.token = ?",
        (token,),
    ).fetchone()
    if not row:
        return None

    expires_at = datetime.fromisoformat(row["expires_at"])
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if datetime.now(timezone.utc) >= expires_at:
        conn.execute("DELETE FROM refresh_tokens WHERE token = ?", (token,))
        conn.commit()
        return None

    if not row["is_active"]:
        return None

    return {
        "user_id": row["user_id"],
        "email": row["email"],
        "role": row["role"],
        "display_name": row["display_name"],
        "must_reset_pw": bool(row["must_reset_pw"]),
    }


def revoke_refresh_token(token: str) -> None:
    conn = get_connection()
    conn.execute("DELETE FROM refresh_tokens WHERE token = ?", (token,))
    conn.commit()


# ── FastAPI dependencies ─────────────────────────────────────────────────────


def _decode_token(credentials: Optional[HTTPAuthorizationCredentials]) -> dict:
    if credentials is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    try:
        payload = jwt.decode(credentials.credentials, settings.jwt_secret, algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")

    if payload.get("type") != "access":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token type")

    return payload


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
) -> dict:
    """Decode JWT and return user dict with id, role, email, display_name."""
    payload = _decode_token(credentials)
    return {
        "id": payload["sub"],
        "role": payload["role"],
        "email": payload["email"],
        "display_name": payload["display_name"],
    }


def require_role(role: str):
    """Return a dependency that enforces a specific user role."""

    async def _check(user: dict = Depends(get_current_user)) -> dict:
        if user["role"] != role:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions")
        return user

    return _check


# ── Admin seeding ────────────────────────────────────────────────────────────


def seed_admin() -> None:
    """Create the default admin user if none exists.

    The admin authenticates against OpenEMR directly, so the local
    password_hash is a random placeholder (never checked at login).
    """
    conn = get_connection()
    existing = conn.execute("SELECT id FROM users WHERE role = 'admin' LIMIT 1").fetchone()
    if existing:
        return

    # Placeholder hash — admin login validates against OpenEMR, not this hash
    placeholder_hash = hash_password(secrets.token_urlsafe(32))

    now_str = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO users (email, password_hash, role, display_name, must_reset_pw, is_active, created_at, updated_at) "
        "VALUES (?, ?, 'admin', 'Administrator', 0, 1, ?, ?)",
        (settings.admin_email, placeholder_hash, now_str, now_str),
    )
    conn.commit()
