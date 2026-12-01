"""RAG：文档解析 → 滑窗切分 → Embedding → Chroma 向量库 → 语义召回。

对应文档一里程碑 4：PyPDFLoader + RecursiveCharacterTextSplitter + Chroma。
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
    )


def _vectorstore():
    from langchain_chroma import Chroma

    return Chroma(
        collection_name="coast_docs",
        embedding_function=_embeddings(),
        persist_directory=settings.chroma_dir,
    )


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
    ids = [f"{doc_id}-{index}" for index in range(len(chunks))]
    metadatas = [
        {"doc_id": doc_id, "source": display_name, "chunk": index} for index in range(len(chunks))
    ]
    _vectorstore().add_texts(chunks, ids=ids, metadatas=metadatas)

    meta = {
        "id": doc_id,
        "name": display_name,
        "source": str(source),
        "chunks": len(chunks),
        "chars": len(text),
        "addedAt": int(time.time() * 1000),
        "ids": ids,
    }
    registry = _load_registry()
    registry[doc_id] = meta
    _save_registry(registry)
    return meta


# ---------------------------------------------------------------- 召回与删除
def retrieve(query: str) -> str:
    if not query.strip() or not list_documents():
        return ""
    documents = _vectorstore().similarity_search(query, k=settings.rag_top_k)
    return "\n\n".join(
        f"[{document.metadata.get('source', '未知来源')}] {document.page_content}"
        for document in documents
    )


def remove_document(doc_id: str) -> bool:
    registry = _load_registry()
    meta = registry.pop(doc_id, None)
    if not meta:
        return False
    try:
        _vectorstore().delete(ids=meta.get("ids") or [])
    finally:
        _save_registry(registry)
    return True


def clear_documents() -> None:
    try:
        _vectorstore().delete_collection()
    except Exception:  # 集合尚未创建时同样视为已清空
        pass
    _save_registry({})
