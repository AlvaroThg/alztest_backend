"""Contraseñas y tokens de acceso del panel de administración."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import bcrypt
import jwt

TOKEN_ALGORITHM = "HS256"


def hash_password(password: str) -> str:
    """Guarda la contraseña de forma irreversible (bcrypt)."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def password_matches(password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(password.encode("utf-8"), hashed_password.encode("utf-8"))


def create_access_token(username: str, secret_key: str, expire_minutes: int) -> str:
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=expire_minutes)
    return jwt.encode({"sub": username, "exp": expires_at}, secret_key, algorithm=TOKEN_ALGORITHM)


def read_access_token(token: str, secret_key: str) -> str | None:
    """Devuelve el usuario del token, o None si es inválido o venció."""
    try:
        payload = jwt.decode(token, secret_key, algorithms=[TOKEN_ALGORITHM])
    except jwt.PyJWTError:
        return None
    username = payload.get("sub")
    return username if isinstance(username, str) else None
