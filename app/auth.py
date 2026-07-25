"""
Campus Digital Twin — JWT Authentication
========================================
Role-based access control with JWT tokens.

Roles:
  - admin:  full access to all endpoints (forecasts, whatif, GNN, cost, etc.)
  - student: read-only access to student endpoints + leaderboard + heatmap

Users (hardcoded for MVP — replace with DB in production):
  - admin / admin123
  - student / student123

Usage:
    from app.auth import create_token, get_current_user, require_role, User

    token = create_token("admin", {"name": "Admin User"})
    user = get_current_user(token)  # User(role="admin", name="Admin User")

    # In FastAPI dependency:
    @app.get("/admin-only")
    def admin_endpoint(user: User = Depends(require_role("admin"))):
        return {"hello": user.name}
"""

import os
import time
import hashlib
import secrets
from dataclasses import dataclass
from typing import Optional

try:
    import jwt
except ImportError:
    jwt = None

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
JWT_SECRET = os.environ.get("JWT_SECRET", "campus-twin-dev-secret-change-in-prod")
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_HOURS = 24

# ---------------------------------------------------------------------
# User Store (hardcoded for MVP)
# ---------------------------------------------------------------------
USERS = {
    "admin": {
        "password_hash": hashlib.sha256("admin123".encode()).hexdigest(),
        "role": "admin",
        "name": "Campus Admin",
    },
    "student": {
        "password_hash": hashlib.sha256("student123".encode()).hexdigest(),
        "role": "student",
        "name": "Campus Student",
    },
}


@dataclass
class User:
    username: str
    role: str
    name: str


# ---------------------------------------------------------------------
# Token Functions
# ---------------------------------------------------------------------
def create_token(username: str, extra_claims: dict = None) -> str:
    """Create a JWT token for a user."""
    if jwt is None:
        raise ImportError("PyJWT is required: pip install PyJWT")

    user_info = USERS.get(username)
    if not user_info:
        raise ValueError(f"Unknown user: {username}")

    payload = {
        "sub": username,
        "role": user_info["role"],
        "name": user_info["name"],
        "iat": int(time.time()),
        "exp": int(time.time()) + (JWT_EXPIRY_HOURS * 3600),
    }
    if extra_claims:
        payload.update(extra_claims)

    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_token(token: str) -> dict:
    """Decode and validate a JWT token. Returns the payload dict."""
    if jwt is None:
        raise ImportError("PyJWT is required: pip install PyJWT")

    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        raise ValueError("Token has expired")
    except jwt.InvalidTokenError as e:
        raise ValueError(f"Invalid token: {e}")


def verify_user(username: str, password: str) -> Optional[dict]:
    """Verify credentials. Returns user info dict or None."""
    user_info = USERS.get(username)
    if not user_info:
        return None
    password_hash = hashlib.sha256(password.encode()).hexdigest()
    if password_hash != user_info["password_hash"]:
        return None
    return {"username": username, "role": user_info["role"], "name": user_info["name"]}


# ---------------------------------------------------------------------
# FastAPI Dependencies
# ---------------------------------------------------------------------
def get_current_user(token: str) -> User:
    """Extract user from a JWT token string."""
    payload = decode_token(token)
    return User(
        username=payload["sub"],
        role=payload["role"],
        name=payload.get("name", payload["sub"]),
    )


def _extract_token(authorization: str) -> str:
    """Extract token from 'Bearer <token>' header."""
    if not authorization:
        return None
    parts = authorization.split()
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1]
    return None


def require_role(*allowed_roles):
    """FastAPI dependency that enforces role-based access.

    Usage:
        @app.get("/admin-only")
        def admin Endpoint(user: User = Depends(require_role("admin"))):
            ...

        @app.get("/any-user")
        def any Endpoint(user: User = Depends(require_role("admin", "student"))):
            ...
    """
    from fastapi import Request, HTTPException

    def dependency(request: Request):
        auth_header = request.headers.get("Authorization", "")
        token = _extract_token(auth_header)
        if not token:
            raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")

        try:
            user = get_current_user(token)
        except ValueError as e:
            raise HTTPException(status_code=401, detail=str(e))

        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail=f"Role '{user.role}' is not authorized for this endpoint. "
                       f"Required: {', '.join(allowed_roles)}"
            )
        return user

    return dependency


# ---------------------------------------------------------------------
# OpenAPI Security Scheme (for Swagger UI)
# ---------------------------------------------------------------------
SECURITY_SCHEME = {
    "type": "http",
    "scheme": "bearer",
    "bearerFormat": "JWT",
    "description": "Login at /auth/login to get a token. Then paste it here.",
}
