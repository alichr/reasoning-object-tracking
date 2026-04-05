import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.config import MAX_UPLOAD_SIZE_MB, UPLOAD_DIR

router = APIRouter()

# In-memory job store: job_id -> {video_path, query}
jobs: dict[str, dict] = {}

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".webm", ".mkv"}


@router.post("/upload")
async def upload_video(
    file: UploadFile = File(...),
    query: str = Form(...),
):
    """Upload a video and create a tracking job."""
    # Validate file extension
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {ALLOWED_EXTENSIONS}",
        )

    # Read and save file
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_SIZE_MB:
        raise HTTPException(
            status_code=400,
            detail=f"File too large: {size_mb:.1f}MB (max {MAX_UPLOAD_SIZE_MB}MB)",
        )

    job_id = str(uuid.uuid4())
    video_path = UPLOAD_DIR / f"{job_id}{ext}"
    video_path.write_bytes(content)

    jobs[job_id] = {
        "video_path": str(video_path),
        "query": query,
    }

    return {"job_id": job_id}
