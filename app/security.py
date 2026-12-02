"""JWT 鉴权。

Token 只在 Main 进程持有（文档一里程碑 3），这里负责签发与校验。
"""

from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from pydantic import BaseModel

from .config import settings

ALGORITHM = "HS256"
_bearer = HTTPBearer(auto_error=False)


class CurrentUser(BaseModel):
    username: str
    displayName: str
    role: str


def create_access_token(username: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_expire_minutes)
    payload = {"sub": username, "role": settings.demo_role, "exp": expire}
    return jwt.encode(payload, settings.jwt_secret, algorithm=ALGORITHM)


def get_current_user(
    credential: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> CurrentUser:
    if credential is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少 Bearer Token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = jwt.decode(credential.credentials, settings.jwt_secret, algorithms=[ALGORITHM])
    except JWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token 无效或已过期",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    username = payload.get("sub")
    if not username:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token 缺少 sub 声明")

    display_name = settings.demo_display_name if username == settings.demo_username else username
    return CurrentUser(
        username=username,
        displayName=display_name,
        role=payload.get("role") or settings.demo_role,
    )


def get_internal_or_user(
    credential: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
    x_internal_token: Optional[str] = Header(default=None),
    x_user_name: Optional[str] = Header(default=None),
) -> CurrentUser:
    """网关内部调用优先：命中 INTERNAL_TOKEN 时信任 X-User-Name，否则回落用户 JWT。"""
    if settings.internal_token and x_internal_token == settings.internal_token:
        username = (x_user_name or "internal").strip() or "internal"
        return CurrentUser(username=username, displayName=username, role="gateway")
    return get_current_user(credential)
