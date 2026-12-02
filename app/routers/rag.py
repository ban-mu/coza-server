"""文档上传与知识库管理。

上传后通过 BackgroundTasks 异步做切片与 Embedding（文档二 3.2），
前端可轮询 GET /api/upload/{jobId} 获取进度。
"""

import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile

from .. import rag
from ..config import settings
from ..schemas import RagDocMeta, UploadJob
from ..security import CurrentUser, get_internal_or_user

router = APIRouter(tags=["rag"])

_jobs: dict[str, UploadJob] = {}


def _run_ingest(job_id: str, path: str, name: str) -> None:
    job = _jobs[job_id]
    try:
        job.progress = 40
        job.message = "解析与切分中"
        doc = rag.ingest_file(path, name)
        job.status = "done"
        job.progress = 100
        job.message = f"已入库 {doc['chunks']} 个切片"
        job.doc = RagDocMeta(
            id=doc["id"],
            name=doc["name"],
            source=doc["source"],
            chunks=doc["chunks"],
            chars=doc["chars"],
            addedAt=doc["addedAt"],
        )
    except Exception as exc:  # noqa: BLE001 - 任务失败原因要回传给前端
        job.status = "error"
        job.progress = 100
        job.message = str(exc)


@router.post("/api/upload", response_model=UploadJob)
async def upload(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    user: CurrentUser = Depends(get_internal_or_user),
) -> UploadJob:
    settings.ensure_dirs()
    job_id = uuid.uuid4().hex[:12]
    filename = file.filename or "upload.txt"
    target = Path(settings.upload_dir) / f"{job_id}{Path(filename).suffix}"
    target.write_bytes(await file.read())

    job = UploadJob(jobId=job_id, status="processing", progress=10, message="已接收文件，开始解析")
    _jobs[job_id] = job
    background.add_task(_run_ingest, job_id, str(target), filename)
    return job


@router.get("/api/upload/{job_id}", response_model=UploadJob)
def upload_status(job_id: str, user: CurrentUser = Depends(get_internal_or_user)) -> UploadJob:
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    return job


@router.get("/api/rag/documents", response_model=list[RagDocMeta])
def documents(user: CurrentUser = Depends(get_internal_or_user)) -> list[RagDocMeta]:
    return [RagDocMeta(**{key: doc[key] for key in RagDocMeta.model_fields}) for doc in rag.list_documents()]


@router.delete("/api/rag/documents/{doc_id}")
def delete_document(doc_id: str, user: CurrentUser = Depends(get_internal_or_user)) -> dict[str, bool]:
    return {"ok": rag.remove_document(doc_id)}


@router.post("/api/rag/clear")
def clear_documents(user: CurrentUser = Depends(get_internal_or_user)) -> dict[str, bool]:
    rag.clear_documents()
    return {"ok": True}
