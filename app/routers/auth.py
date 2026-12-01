"""登录与当前用户信息。"""

from fastapi import APIRouter, Depends, HTTPException, status

from ..config import settings
from ..schemas import LoginRequest, LoginResponse, UserInfo
from ..security import CurrentUser, create_access_token, get_current_user

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login", response_model=LoginResponse)
def login(body: LoginRequest) -> LoginResponse:
    if body.username != settings.demo_username or body.password != settings.demo_password:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="用户名或密码错误（演示账号：test / 123456）",
        )
    return LoginResponse(
        token=create_access_token(body.username),
        user=UserInfo(
            username=body.username,
            displayName=settings.demo_display_name,
            role=settings.demo_role,
            tokenQuota=settings.demo_token_quota,
            tokensUsed=0,
        ),
    )


@router.get("/me", response_model=UserInfo)
def me(user: CurrentUser = Depends(get_current_user)) -> UserInfo:
    return UserInfo(
        username=user.username,
        displayName=user.displayName,
        role=user.role,
        tokenQuota=settings.demo_token_quota,
        tokensUsed=0,
    )
