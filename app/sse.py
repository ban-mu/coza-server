"""SSE 协议拼装（文档三：每行 `data: ` 开头，JSON 结尾，块之间空行分隔）。"""

import json
from typing import Any

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    # 关闭 Nginx 等反向代理的缓冲，保证打字机效果
    "X-Accel-Buffering": "no",
}


def sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
