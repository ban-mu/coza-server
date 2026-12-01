"""大模型调用与 Token 统计。

- 生产：LangChain ChatOpenAI 走 OpenAI 兼容协议（千问 / DeepSeek / 内部网关均可）
- 离线：未配置 LLM_API_KEY 时使用 Mock 流，保证整条 SSE 链路可直接演示

对外只暴露 stream_answer()，产出统一的内部事件：
    {"type": "text", "content": "..."}
    {"type": "metrics", "inputTokens": n, "outputTokens": n, "tokens": n, "timeCost": 1.23}
"""

import asyncio
import time
from typing import Any, AsyncIterator

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_openai import ChatOpenAI

from .config import settings


class MetricsCollector(AsyncCallbackHandler):
    """挂在 LangChain 上的回调，负责收集 token_usage（文档三：CallbackHandler）。"""

    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.input_tokens = 0
        self.output_tokens = 0

    def apply_usage(self, usage: dict[str, Any] | None) -> None:
        if not usage:
            return
        self.input_tokens = int(
            usage.get("prompt_tokens") or usage.get("input_tokens") or self.input_tokens
        )
        self.output_tokens = int(
            usage.get("completion_tokens") or usage.get("output_tokens") or self.output_tokens
        )

    async def on_llm_end(self, response: Any, **kwargs: Any) -> None:  # noqa: ANN401
        llm_output = getattr(response, "llm_output", None) or {}
        self.apply_usage(llm_output.get("token_usage") or llm_output.get("usage"))
        for generation_list in getattr(response, "generations", None) or []:
            for generation in generation_list:
                info = getattr(generation, "generation_info", None) or {}
                self.apply_usage(info.get("usage"))

    def metrics(self, prompt_chars: int, answer_chars: int) -> dict[str, Any]:
        # 部分兼容网关不返回 usage，按 4 字符 ≈ 1 token 估算，保证监控面板有数据
        input_tokens = self.input_tokens or max(1, prompt_chars // 4)
        output_tokens = self.output_tokens or max(1, answer_chars // 4)
        return {
            "type": "metrics",
            "inputTokens": input_tokens,
            "outputTokens": output_tokens,
            "tokens": input_tokens + output_tokens,
            "timeCost": round(time.perf_counter() - self.started, 3),
        }


def has_llm() -> bool:
    return bool(settings.llm_api_key.strip())


def build_model() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.llm_model,
        # openai SDK 要求非空 api_key；未配置时走 Mock 分支，不会真正发起请求
        api_key=settings.llm_api_key or "sk-not-configured",
        base_url=settings.llm_base_url,
        temperature=0.3,
        streaming=True,
        # 让兼容网关在流的末尾返回 usage，供 Token 统计
        stream_usage=True,
    )


def _chunk_text(chunk: Any) -> str:  # noqa: ANN401
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return ""


def _chunk_usage(chunk: Any) -> dict[str, Any] | None:  # noqa: ANN401
    usage = getattr(chunk, "usage_metadata", None)
    if isinstance(usage, dict) and usage:
        return usage
    metadata = getattr(chunk, "response_metadata", None) or {}
    token_usage = metadata.get("token_usage") if isinstance(metadata, dict) else None
    return token_usage if isinstance(token_usage, dict) else None


def _with_rag_context(messages: list[dict[str, str]], rag_context: str) -> list[dict[str, str]]:
    if not rag_context.strip():
        return messages
    system = {
        "role": "system",
        "content": "以下是本地知识库检索到的参考资料，回答时请优先依据这些内容，并在结尾注明引用来源：\n\n"
        + rag_context,
    }
    return [system, *messages]


def _prompt_chars(messages: list[dict[str, str]]) -> int:
    return sum(len(message.get("content") or "") for message in messages)


async def stream_answer(
    messages: list[dict[str, str]],
    rag_context: str = "",
) -> AsyncIterator[dict[str, Any]]:
    """统一的流式入口：真实模型 / 离线 Mock 二选一。"""
    full_messages = _with_rag_context(messages, rag_context)

    if not has_llm():
        async for event in _stream_mock(full_messages):
            yield event
        return

    collector = MetricsCollector()
    answer = ""
    async for chunk in build_model().astream(full_messages, config={"callbacks": [collector]}):
        collector.apply_usage(_chunk_usage(chunk))
        text = _chunk_text(chunk)
        if not text:
            continue
        answer += text
        yield {"type": "text", "content": text}

    yield collector.metrics(_prompt_chars(full_messages), len(answer))


async def _stream_mock(messages: list[dict[str, str]]) -> AsyncIterator[dict[str, Any]]:
    question = next(
        (message["content"] for message in reversed(messages) if message["role"] == "user"),
        "",
    )
    answer = (
        "这是来自 FastAPI + LangChain 后端的流式回答。\n"
        f"你的问题是：{question[:120]}\n\n"
        "当前链路：\n"
        "1. Renderer 只发 IPC，不直接访问网络；\n"
        "2. Electron Main 作为 BFF，向 FastAPI 发起请求并逐块解析 SSE；\n"
        "3. Main 通过 webContents.send 把增量转发给前端，实现打字机效果；\n"
        "4. 本轮结束会再推一条 metrics 事件，展示 token 消耗与耗时。\n\n"
        "在 coza-server/.env 里配置 LLM_API_KEY 后，会自动切换到真实大模型。"
    )
    started = time.perf_counter()
    for index in range(0, len(answer), 6):
        await asyncio.sleep(0.03)
        yield {"type": "text", "content": answer[index : index + 6]}

    input_tokens = max(1, _prompt_chars(messages) // 4)
    output_tokens = max(1, len(answer) // 4)
    yield {
        "type": "metrics",
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "tokens": input_tokens + output_tokens,
        "timeCost": round(time.perf_counter() - started, 3),
    }
