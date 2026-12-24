"""One operator account, configured by the service owner."""

from datetime import UTC, datetime, timedelta
from secrets import compare_digest

import jwt

from .config import Settings

_ALGORITHM = "HS256"


def authenticate(settings: Settings, username: str, password: str) -> str | None:
    valid_user = compare_digest(username.encode(), settings.admin_username.encode())
    valid_password = compare_digest(
        password.encode(), settings.admin_password.get_secret_value().encode()
    )
    if not (valid_user and valid_password):
        return None

    now = datetime.now(UTC)
    return jwt.encode(
        {
            "sub": username,
            "iat": now,
            "exp": now + timedelta(minutes=settings.token_ttl_minutes),
        },
        settings.jwt_secret.get_secret_value(),
        algorithm=_ALGORITHM,
    )


def token_subject(settings: Settings, token: str) -> str | None:
    try:
        claims = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[_ALGORITHM],
            options={"require": ["sub", "iat", "exp"]},
        )
    except jwt.InvalidTokenError:
        return None
    subject = claims["sub"]
    return subject if isinstance(subject, str) else None
