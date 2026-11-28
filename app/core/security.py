"""Password hashing (stdlib scrypt) and JWT access tokens (PyJWT). No passwords or secrets are logged."""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import time

import jwt

_N, _R, _P = 2**14, 8, 1
_ALGO = "HS256"


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"scrypt${_N}${_R}${_P}${_b64(salt)}${_b64(dk)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_b64, dk_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(dk_b64)
        dk = hashlib.scrypt(password.encode(), salt=salt, n=int(n), r=int(r), p=int(p), dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(dk, expected)


# Used to burn equal time when a login email doesn't exist (avoids a user-enumeration timing oracle).
DUMMY_HASH = hash_password("dummy-password-for-timing")


def create_access_token(user_id: int, secret: str, ttl_seconds: int, now: float | None = None) -> str:
    iat = int(now if now is not None else time.time())
    return jwt.encode({"sub": str(user_id), "iat": iat, "exp": iat + ttl_seconds}, secret, algorithm=_ALGO)


def decode_access_token(token: str, secret: str) -> int:
    """Returns the user id or raises jwt.PyJWTError."""
    claims = jwt.decode(token, secret, algorithms=[_ALGO], options={"require": ["exp", "sub"]})
    return int(claims["sub"])
