"""请求 / 响应模型。字段命名与 Electron 主进程的 TypeScript 契约保持一致。"""

from typing import Literal

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class UserInfo(BaseModel):
    username: str
    displayName: str
    role: str
    tokenQuota: int
    tokensUsed: int


class LoginResponse(BaseModel):
    token: str
    user: UserInfo


class ChatTurn(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """文档一里程碑 1 / 4 的对话入参。

    - message：单轮提问（RAG 场景常用）
    - messages：多轮历史（OpenAI 风格）
    - useRag：是否在回答前检索 Chroma
    """

    message: str | None = None
    messages: list[ChatTurn] | None = None
    conversationId: str | None = None
    useRag: bool = False


class RagDocMeta(BaseModel):
    id: str
    name: str
    source: str
    chunks: int
    chars: int
    addedAt: int


class UploadJob(BaseModel):
    jobId: str
    status: Literal["processing", "done", "error"]
    progress: int = 0
    message: str = ""
    doc: RagDocMeta | None = None
