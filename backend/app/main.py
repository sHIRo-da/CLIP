from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import List, Optional

from app.core.config import MODEL_NAME, PRETRAINED, THUMBS_DIR, IMAGES_DIR
from app.services.clip_model import ClipService
from app.services.storage import save_image_and_thumb
from app.services.index import build_faiss_index
from app.services.search import search_by_text, search_by_image
from app.services.jobs import create_job, update_job, finish_job, fail_job, JOBS

import io
from PIL import Image

# -----------------------------
# Request / Response Schemas
# -----------------------------
class TextSearchRequest(BaseModel):
    query: str = Field(default="", description="Text query")
    top_k: int = Field(default=12, ge=1, le=200, description="Number of results")


class UploadResult(BaseModel):
    added: int
    skipped: int


# -----------------------------
# App
# -----------------------------
app = FastAPI(title="Multimodal Search API")

# CORS：允许前端访问（React 常见端口：3000 / 5173）
# 你如果部署到线上，把 allow_origins 改成你的真实域名即可。
allowed_origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件（缩略图、原图）
app.mount("/api/assets/thumbs", StaticFiles(directory=str(THUMBS_DIR)), name="thumbs")
app.mount("/api/assets/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")

# 模型单例（确保只初始化一次）
clip = ClipService(MODEL_NAME, PRETRAINED)


# -----------------------------
# Health
# -----------------------------
@app.get("/api/health")
def health():
    return {"ok": True, "model": f"{MODEL_NAME}/{PRETRAINED}"}


# -----------------------------
# Dataset Upload
# -----------------------------
@app.post("/api/dataset/upload", response_model=UploadResult)
async def upload_dataset(files: List[UploadFile] = File(...)):
    """
    前端用 FormData 传多文件：
      fd.append("files", file1)
      fd.append("files", file2)
    """
    added = 0
    skipped = 0

    for f in files:
        try:
            if f is None or not f.filename:
                skipped += 1
                continue

            data = await f.read()
            if not data:
                skipped += 1
                continue

            save_image_and_thumb(data, f.filename)
            added += 1
        except Exception:
            # 单个文件出错不影响整体
            skipped += 1

    return {"added": added, "skipped": skipped}


# -----------------------------
# Index Build Job
# -----------------------------
def _build_index_job(job_id: str):
    try:
        def cb(p, msg):
            update_job(job_id, p, msg)

        info = build_faiss_index(clip, progress_cb=cb)
        finish_job(job_id, f"Index built: {info}")
    except Exception as e:
        fail_job(job_id, str(e))


@app.post("/api/index/build")
def build_index(background: BackgroundTasks):
    """
    前端触发构建索引，后端后台跑。
    返回 job_id，前端轮询 /api/index/status?job_id=xxx
    """
    job_id = create_job()
    background.add_task(_build_index_job, job_id)
    return {"job_id": job_id}


@app.get("/api/index/status")
def index_status(job_id: str):
    """
    前端轮询接口。
    """
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="unknown job_id")
    return JOBS[job_id]


# 可选：更 REST 的 job 查询方式（不影响你原有逻辑）
@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="unknown job_id")
    return JOBS[job_id]


# -----------------------------
# Text Search
# -----------------------------
@app.post("/api/search/text")
def api_search_text(req: TextSearchRequest):
    """
    前端 JSON:
    { "query": "...", "top_k": 12 }
    """
    query = (req.query or "").strip()
    if not query:
        # 也可以返回空 results，但建议明确错误，方便前端提示用户
        return {"results": [], "error": {"code": "EMPTY_QUERY", "message": "query is empty"}}

    results = search_by_text(clip, query, top_k=req.top_k)
    return {"results": results}


@app.post("/api/search/image")
async def api_search_image(file: UploadFile = File(...), top_k: int = 12):
    try:
        data = await file.read()
        # 将二进制流转为 PIL Image 对象
        image = Image.open(io.BytesIO(data)).convert("RGB")
        # 调用 search.py 中的函数
        results = search_by_image(clip, image, top_k=top_k)
        return {"results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    