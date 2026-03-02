"""Admin endpoints: provider CRUD."""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from server.api.auth import hash_password, require_role
from server.db import get_connection

router = APIRouter(prefix="/admin", tags=["admin"])

_admin_dep = require_role("admin")


class ProviderOut(BaseModel):
    id: int
    email: str
    display_name: str
    is_active: bool
    must_reset_pw: bool
    created_at: str


class CreateProviderRequest(BaseModel):
    email: str
    display_name: str
    temporary_password: str


class UpdateProviderRequest(BaseModel):
    display_name: str | None = None
    is_active: bool | None = None


class ResetPasswordRequest(BaseModel):
    temporary_password: str


@router.get("/providers", response_model=list[ProviderOut])
async def list_providers(_admin: dict = Depends(_admin_dep)):
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, email, display_name, is_active, must_reset_pw, created_at "
        "FROM users WHERE role = 'provider' ORDER BY created_at DESC"
    ).fetchall()
    return [
        ProviderOut(
            id=r["id"],
            email=r["email"],
            display_name=r["display_name"],
            is_active=bool(r["is_active"]),
            must_reset_pw=bool(r["must_reset_pw"]),
            created_at=r["created_at"],
        )
        for r in rows
    ]


@router.post("/providers", response_model=ProviderOut, status_code=status.HTTP_201_CREATED)
async def create_provider(req: CreateProviderRequest, _admin: dict = Depends(_admin_dep)):
    if len(req.temporary_password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters")

    conn = get_connection()
    existing = conn.execute("SELECT id FROM users WHERE email = ?", (req.email,)).fetchone()
    if existing:
        raise HTTPException(status_code=409, detail="A user with this email already exists")

    now_str = datetime.now(timezone.utc).isoformat()
    cursor = conn.execute(
        "INSERT INTO users (email, password_hash, role, display_name, must_reset_pw, is_active, created_at, updated_at) "
        "VALUES (?, ?, 'provider', ?, 1, 1, ?, ?)",
        (req.email, hash_password(req.temporary_password), req.display_name, now_str, now_str),
    )
    conn.commit()

    return ProviderOut(
        id=cursor.lastrowid,
        email=req.email,
        display_name=req.display_name,
        is_active=True,
        must_reset_pw=True,
        created_at=now_str,
    )


@router.patch("/providers/{provider_id}", response_model=ProviderOut)
async def update_provider(provider_id: int, req: UpdateProviderRequest, _admin: dict = Depends(_admin_dep)):
    conn = get_connection()
    row = conn.execute(
        "SELECT id, email, display_name, is_active, must_reset_pw, created_at FROM users WHERE id = ? AND role = 'provider'",
        (provider_id,),
    ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Provider not found")

    updates = []
    params = []
    if req.display_name is not None:
        updates.append("display_name = ?")
        params.append(req.display_name)
    if req.is_active is not None:
        updates.append("is_active = ?")
        params.append(int(req.is_active))

    if updates:
        now_str = datetime.now(timezone.utc).isoformat()
        updates.append("updated_at = ?")
        params.append(now_str)
        params.append(provider_id)
        conn.execute(f"UPDATE users SET {', '.join(updates)} WHERE id = ?", params)
        conn.commit()

    updated = conn.execute(
        "SELECT id, email, display_name, is_active, must_reset_pw, created_at FROM users WHERE id = ?",
        (provider_id,),
    ).fetchone()
    return ProviderOut(
        id=updated["id"],
        email=updated["email"],
        display_name=updated["display_name"],
        is_active=bool(updated["is_active"]),
        must_reset_pw=bool(updated["must_reset_pw"]),
        created_at=updated["created_at"],
    )


@router.post("/providers/{provider_id}/reset-password")
async def reset_provider_password(provider_id: int, req: ResetPasswordRequest, _admin: dict = Depends(_admin_dep)):
    if len(req.temporary_password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters")

    conn = get_connection()
    row = conn.execute("SELECT id FROM users WHERE id = ? AND role = 'provider'", (provider_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Provider not found")

    now_str = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "UPDATE users SET password_hash = ?, must_reset_pw = 1, updated_at = ? WHERE id = ?",
        (hash_password(req.temporary_password), now_str, provider_id),
    )
    conn.commit()
    return {"status": "ok", "message": "Password has been reset. Provider must change it on next login."}
