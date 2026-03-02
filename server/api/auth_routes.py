"""Auth endpoints: login, refresh, change-password."""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from functools import partial

import requests as http_requests
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from server.api.auth import (
    create_access_token,
    create_refresh_token,
    get_current_user,
    hash_password,
    revoke_refresh_token,
    validate_refresh_token,
    verify_password,
)
from server.api import openemr_credentials
from server.config import settings
from server.db import get_connection

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    email: str
    password: str


class LoginResponse(BaseModel):
    access_token: str
    refresh_token: str
    role: str
    display_name: str
    must_reset_pw: bool


class RefreshRequest(BaseModel):
    refresh_token: str


class RefreshResponse(BaseModel):
    access_token: str


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


import re


def _validate_password_strength(password: str) -> str | None:
    """Return an error message if the password is too weak, else None."""
    if len(password) < 8:
        return "Password must be at least 8 characters"
    if not re.search(r"[A-Z]", password):
        return "Password must contain at least one uppercase letter"
    if not re.search(r"[a-z]", password):
        return "Password must contain at least one lowercase letter"
    if not re.search(r"\d", password):
        return "Password must contain at least one number"
    if not re.search(r"[^A-Za-z0-9]", password):
        return "Password must contain at least one special character"
    return None


def _validate_openemr_credentials(username: str, password: str) -> bool:
    """Validate credentials against OpenEMR's OAuth token endpoint."""
    try:
        base_url = settings.openemr_base_url.rstrip("/")
        auth_data = {
            "grant_type": "password",
            "client_id": settings.openemr_client_id,
            "client_secret": settings.openemr_client_secret,
            "username": username,
            "password": password,
            "user_role": "users",
            "scope": "api:fhir api:oemr",
        }
        response = http_requests.post(
            f"{base_url}/oauth2/default/token",
            data=auth_data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=10,
            verify=False,
        )
        return response.ok
    except Exception as e:
        logger.warning("OpenEMR credential validation failed: %s", e)
        return False


@router.post("/login", response_model=LoginResponse)
async def login(req: LoginRequest):
    conn = get_connection()
    row = conn.execute(
        "SELECT id, email, password_hash, role, display_name, must_reset_pw, is_active FROM users WHERE email = ?",
        (req.email,),
    ).fetchone()

    if row and row["role"] == "admin":
        # Admin: validate against OpenEMR OAuth endpoint
        # The email field carries the OpenEMR username, password is the OpenEMR password
        valid = await asyncio.get_event_loop().run_in_executor(
            None, partial(_validate_openemr_credentials, req.email, req.password)
        )
        if not valid:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid credentials or OpenEMR is unreachable",
            )

        # Store credentials in memory for FHIR API calls
        openemr_credentials.store(req.email, req.password)
        logger.info("OpenEMR credentials cached from admin login")

        access_token = create_access_token(row["id"], "admin", row["email"], row["display_name"])
        refresh_token, _ = create_refresh_token(row["id"])
        return LoginResponse(
            access_token=access_token,
            refresh_token=refresh_token,
            role="admin",
            display_name=row["display_name"],
            must_reset_pw=False,
        )

    if not row:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")

    # Provider: validate against local bcrypt hash
    valid = await asyncio.get_event_loop().run_in_executor(
        None, partial(verify_password, req.password, row["password_hash"])
    )
    if not valid:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")

    if not row["is_active"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is disabled")

    access_token = create_access_token(row["id"], row["role"], row["email"], row["display_name"])
    refresh_token, _ = create_refresh_token(row["id"])

    return LoginResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        role=row["role"],
        display_name=row["display_name"],
        must_reset_pw=bool(row["must_reset_pw"]),
    )


@router.post("/refresh", response_model=RefreshResponse)
async def refresh(req: RefreshRequest):
    user = validate_refresh_token(req.refresh_token)
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired refresh token")

    revoke_refresh_token(req.refresh_token)
    access_token = create_access_token(user["user_id"], user["role"], user["email"], user["display_name"])
    return RefreshResponse(access_token=access_token)


@router.post("/change-password")
async def change_password(req: ChangePasswordRequest, user: dict = Depends(get_current_user)):
    if user["role"] == "admin":
        raise HTTPException(status_code=400, detail="Admin password is managed in OpenEMR")

    pw_error = _validate_password_strength(req.new_password)
    if pw_error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=pw_error)

    conn = get_connection()
    row = conn.execute("SELECT password_hash FROM users WHERE id = ?", (user["id"],)).fetchone()
    if not row:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Current password is incorrect")

    valid = await asyncio.get_event_loop().run_in_executor(
        None, partial(verify_password, req.current_password, row["password_hash"])
    )
    if not valid:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Current password is incorrect")

    new_hash = await asyncio.get_event_loop().run_in_executor(
        None, partial(hash_password, req.new_password)
    )
    now_str = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "UPDATE users SET password_hash = ?, must_reset_pw = 0, updated_at = ? WHERE id = ?",
        (new_hash, now_str, user["id"]),
    )
    conn.commit()
    return {"status": "ok", "message": "Password changed successfully"}
