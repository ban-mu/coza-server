"""RAG：文档解析 → 滑窗切分 → Embedding → 向量库 → 语义召回。

向量库采用纯 Python 轻量实现（JSON 持久化 + numpy 余弦相似度），
与客户端原有的轻量方案保持一致，避免 Chroma 在部分 Windows 环境下的原生崩溃。
"""

import json
import time
import uuid
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings

_TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".json", ".log", ".csv", ".py", ".ts", ".tsx", ".js", ".sql"}


# ---------------------------------------------------------------- 文档注册表
def _load_registry() -> dict[str, dict]:
    path = Path(settings.registry_path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_registry(registry: dict[str, dict]) -> None:
    Path(settings.registry_path).write_text(
        json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def list_documents() -> list[dict]:
    registry = _load_registry()
    return sorted(registry.values(), key=lambda item: item["addedAt"], reverse=True)


# ---------------------------------------------------------------- 向量库
def _embeddings():
    from langchain_openai import OpenAIEmbeddings

    api_key = settings.embedding_api_key or settings.llm_api_key
    if not api_key.strip():
        raise RuntimeError("未配置 Embedding API Key（EMBEDDING_API_KEY 或 LLM_API_KEY）")
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=api_key,
        base_url=settings.embedding_base_url or settings.llm_base_url,
        # DashScope 兼容层只接受原始字符串，关闭默认的 token 化预处理
        check_embedding_ctx_length=False,
    )


def _load_store() -> dict:
    path = Path(settings.vector_store_path)
    if not path.exists():
        return {"model": settings.embedding_model, "items": []}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"model": settings.embedding_model, "items": []}


def _save_store(store: dict) -> None:
    path = Path(settings.vector_store_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(store, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- 解析与切分
def _read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from langchain_community.document_loaders import PyPDFLoader

        pages = PyPDFLoader(str(path)).load()
        return "\n".join(page.page_content for page in pages)
    if path.suffix.lower() in _TEXT_SUFFIXES:
        for encoding in ("utf-8", "gbk"):
            try:
                return path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
        return path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"暂不支持的文档类型：{path.suffix}（支持 PDF 与常见文本格式）")


def _split(text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )
    return [chunk for chunk in splitter.split_text(text) if chunk.strip()]


def ingest_file(path: str, display_name: str) -> dict:
    """同步入库（由 BackgroundTasks 放到线程池执行）。"""
    source = Path(path)
    text = _read_text(source)
    chunks = _split(text)
    if not chunks:
        raise ValueError("文档解析后没有可用文本")

    doc_id = uuid.uuid4().hex[:12]
    vectors = _embeddings().embed_documents(chunks)

    store = _load_store()
    for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        store["items"].append(
            {
                "id": f"{doc_id}-{index}",
                "doc_id": doc_id,
                "source": display_name,
                "chunk": index,
                "text": chunk,
                "vector": vector,
            }
        )
    store["model"] = settings.embedding_model
    _save_store(store)

    meta = {
        "id": doc_id,
        "name": display_name,
        "source": str(source),
        "chunks": len(chunks),
        "chars": len(text),
        "addedAt": int(time.time() * 1000),
    }
    registry = _load_registry()
    registry[doc_id] = meta
    _save_registry(registry)
    return meta


# ---------------------------------------------------------------- 召回与删除
def retrieve(query: str) -> str:
    if not query.strip() or not list_documents():
        return ""
    store = _load_store()
    items = store.get("items") or []
    if not items:
        return ""

    import numpy as np

    query_vector = np.asarray(_embeddings().embed_query(query), dtype=np.float32)
    matrix = np.asarray([item["vector"] for item in items], dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != query_vector.shape[0]:
        raise RuntimeError("向量维度与查询不一致，请清空知识库后重新上传文档")

    query_norm = np.linalg.norm(query_vector) or 1.0
    item_norms = np.linalg.norm(matrix, axis=1)
    item_norms[item_norms == 0] = 1.0
    scores = matrix @ query_vector / (item_norms * query_norm)

    top_k = min(settings.rag_top_k, len(items))
    top_indexes = np.argsort(scores)[::-1][:top_k]
    return "\n\n".join(
        f"[{items[index]['source']}] {items[index]['text']}" for index in top_indexes
    )


def remove_document(doc_id: str) -> bool:
    registry = _load_registry()
    meta = registry.pop(doc_id, None)
    if not meta:
        return False
    store = _load_store()
    store["items"] = [item for item in store.get("items", []) if item.get("doc_id") != doc_id]
    _save_store(store)
    _save_registry(registry)
    return True


def clear_documents() -> None:
    _save_store({"model": settings.embedding_model, "items": []})
    _save_registry({})
