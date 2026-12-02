"""对话接口。

三个入口：
- POST /api/chat/stream  文档一里程碑 1 的原生 SSE 协议（type=text / metrics）
- POST /api/chat         与 /api/chat/stream 等价的别名（文档一里程碑 4）
- POST /v1/chat/completions  OpenAI 兼容协议，供 Electron 现有 Provider 直接复用

鉴权：三个入口都要求 Bearer JWT（由 Electron Main 注入）。
"""

import asyncio
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.responses import StreamingResponse

from ..agent import stream_agent
from ..config import settings
from ..rag import retrieve
from ..schemas import ChatRequest
from ..security import CurrentUser, get_internal_or_user
from ..sse import SSE_HEADERS, sse

router = APIRouter(tags=["chat"])


# ---------------------------------------------------------------- 入参归一化
def _normalize(body: ChatRequest) -> list[dict[str, str]]:
    turns: list[dict[str, str]] = []
    for message in body.messages or []:
        if message.content.strip():
            turns.append({"role": message.role, "content": message.content})
    if body.message and body.message.strip():
        turns.append({"role": "user", "content": body.message.strip()})
    return turns


def _last_user_text(turns: list[dict[str, str]]) -> str:
    return next(
        (turn["content"] for turn in reversed(turns) if turn["role"] == "user"),
        "",
    )


def _to_turns(raw_messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    turns: list[dict[str, str]] = []
    for message in raw_messages:
        role = message.get("role")
        if role not in ("system", "user", "assistant"):
            continue
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) if isinstance(part, dict) else str(part)
                for part in content
            )
        turns.append({"role": role, "content": str(content)})
    return turns


async def _rag_context(turns: list[dict[str, str]], enabled: bool) -> str:
    if not enabled:
        return ""
    try:
        # 向量召回是同步网络调用，放到线程池避免阻塞事件循环
        return await asyncio.to_thread(retrieve, _last_user_text(turns))
    except Exception:  # 检索失败不阻断对话
        return ""


# ---------------------------------------------------------------- 原生 SSE
@router.post("/api/chat/stream")
@router.post("/api/chat")
async def chat_stream(
    body: ChatRequest,
    user: CurrentUser = Depends(get_internal_or_user),
) -> StreamingResponse:
    turns = _normalize(body)
    if not turns:
        raise HTTPException(status_code=400, detail="message / messages 不能为空")

    async def event_stream() -> AsyncIterator[str]:
        context = await _rag_context(turns, body.useRag)
        try:
            async for event in stream_agent(turns, rag_context=context):
                yield sse(event)
            yield sse({"type": "done"})
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # 已建立连接后只能通过事件流报错
            yield sse({"type": "error", "message": f"模型调用失败：{exc}"})

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)


# ---------------------------------------------------------------- OpenAI 兼容
def _chunk_payload(
    chunk_id: str,
    created: int,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


@router.post("/v1/chat/completions")
async def openai_chat(
    payload: dict[str, Any] = Body(...),
    user: CurrentUser = Depends(get_internal_or_user),
) -> Any:
    """Electron Provider 直接调用：OpenAI 兼容的流式 / 非流式响应。

    服务端会跑完整的 Agent 循环；工具步骤通过 `coza` 扩展字段下发，
    标准客户端只看 choices/delta，不会受影响。
    """
    turns = _to_turns(payload.get("messages") or [])
    if not turns:
        raise HTTPException(status_code=400, detail="messages 不能为空")

    model = payload.get("model") or settings.llm_model
    chunk_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    use_rag = bool((payload.get("coza") or {}).get("useRag", settings.agent_use_rag))
    context = await _rag_context(turns, use_rag)

    if not payload.get("stream"):
        text = ""
        metrics: dict[str, Any] = {}
        async for event in stream_agent(turns, rag_context=context):
            if event["type"] == "text":
                text += event["content"]
            elif event["type"] == "metrics":
                metrics = event
        return {
            "id": chunk_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": metrics.get("inputTokens", 0),
                "completion_tokens": metrics.get("outputTokens", 0),
                "total_tokens": metrics.get("tokens", 0),
            },
        }

    async def event_stream() -> AsyncIterator[str]:
        metrics: dict[str, Any] = {}
        yield sse(_chunk_payload(chunk_id, created, model, {"role": "assistant", "content": ""}))
        try:
            async for event in stream_agent(turns, rag_context=context):
                if event["type"] == "text":
                    yield sse(
                        _chunk_payload(chunk_id, created, model, {"content": event["content"]})
                    )
                elif event["type"] == "metrics":
                    metrics = event
                else:
                    # tool_call / tool_result：标准 delta 留空，工具信息放 coza 扩展字段
                    chunk = _chunk_payload(chunk_id, created, model, {})
                    chunk["coza"] = event
                    yield sse(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            yield sse(
                _chunk_payload(chunk_id, created, model, {"content": f"\n[服务端错误] {exc}"})
            )

        yield sse(_chunk_payload(chunk_id, created, model, {}, "stop"))
        yield sse(
            {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": {
                    "prompt_tokens": metrics.get("inputTokens", 0),
                    "completion_tokens": metrics.get("outputTokens", 0),
                    "total_tokens": metrics.get("tokens", 0),
                },
                # 非标准扩展字段：Electron Main 读取后转成 run:metrics 更新监控 UI
                "coast": {"timeCost": metrics.get("timeCost", 0)},
            }
        )
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)
