"""Authentication, Argon2 password hashing, and backend role-based access control."""

from __future__ import annotations

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError

VALID_ROLES: frozenset[str] = frozenset({"admin", "user"})
_HASHER = PasswordHasher()


class PermissionDeniedError(PermissionError):
    """Raised when a caller lacks the required backend role."""


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    return _HASHER.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2 hash."""
    if not password or not password_hash:
        return False
    try:
        return bool(_HASHER.verify(password_hash, password))
    except (VerifyMismatchError, InvalidHashError):
        return False


def require_role(actor_role: str | None, required: str = "admin") -> None:
    """Enforce backend role permissions independently of UI controls."""
    role = str(actor_role or "").strip().lower()
    if required == "admin" and role != "admin":
        raise PermissionDeniedError("Admin role is required for this operation.")
    if required == "user" and role not in VALID_ROLES:
        raise PermissionDeniedError("Authenticated user or admin role is required.")
