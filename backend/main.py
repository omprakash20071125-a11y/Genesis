"""Genesis API — prompt/image -> static site with live preview and full source.

No database: in-flight and finished jobs live in a process-local dict with a
TTL and a size cap. No files are persisted to disk; the .zip is built in memory
on demand. This is intentional per product requirements.

Deployment notes:
  * Run ONE process / ONE instance (job store is process-local).
  * The host must keep CPU available after the response returns (background task).
  * Optional env vars: GENESIS_ACCESS_KEY, ALLOWED_ORIGINS (comma separated),
    RATE_LIMIT_PER_HOUR, MAX_RUNNING_JOBS, TRUST_PROXY=1.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from collections import defaultdict, deque
from typing import Optional

from dotenv import load_dotenv

# Load .env BEFORE importing modules that may read env vars at import time.
load_dotenv()

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse, StreamingResponse  # noqa: E402

from phase4 import run_pipeline  # noqa: E402
from preview import build_preview_html  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("genesis")

app = FastAPI(title="Genesis — Prompt to App")

_origins_env = os.getenv("ALLOWED_ORIGINS", "").strip()
ALLOWED_ORIGINS = [o.strip() for o in _origins_env.split(",") if o.strip()] or ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

MAX_PROMPT_LEN = 6000
MAX_IMAGE_SIZE = 8 * 1024 * 1024
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
GENERIC_ERROR = "Generation failed due to a technical issue. Please try again."

ACCESS_KEY = os.getenv("GENESIS_ACCESS_KEY", "").strip()
RATE_LIMIT_PER_HOUR = int(os.getenv("RATE_LIMIT_PER_HOUR", "10"))
MAX_RUNNING_JOBS = int(os.getenv("MAX_RUNNING_JOBS", "3"))
TRUST_PROXY = os.getenv("TRUST_PROXY", "").strip() == "1"

# ---------------------------------------------------------------------------
# In-memory job store (no database)
# ---------------------------------------------------------------------------
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
JOB_TTL_SECONDS = 30 * 60
MAX_JOBS = 60

_RATE: dict[str, deque] = defaultdict(deque)
_RATE_LOCK = threading.Lock()


def _now_ms() -> int:
    return int(time.time() * 1000)


def _evict_locked() -> None:
    cutoff = time.time() - JOB_TTL_SECONDS
    stale = [jid for jid, j in JOBS.items() if j.get("updated", 0) < cutoff]
    for jid in stale:
        JOBS.pop(jid, None)
    if len(JOBS) > MAX_JOBS:
        ordered = sorted(JOBS.items(), key=lambda kv: kv[1].get("updated", 0))
        for jid, _ in ordered[: len(JOBS) - MAX_JOBS]:
            JOBS.pop(jid, None)


def _running_count_locked() -> int:
    return sum(1 for j in JOBS.values() if j.get("status") == "running")


def _create_job() -> str:
    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        _evict_locked()
        JOBS[job_id] = {
            "status": "running",
            "stage": "queued",
            "detail": "Starting",
            "steps": [{"stage": "queued", "detail": "Starting", "at": _now_ms()}],
            "created": time.time(),
            "updated": time.time(),
            "started_ms": _now_ms(),
            "result": None,
            "error": None,
        }
    return job_id


def _update_job(job_id: str, **fields) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job.update(fields)
        job["updated"] = time.time()


def _progress(job_id: str, stage: str, detail: str = "") -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job["stage"] = stage
        job["detail"] = detail or stage
        job["updated"] = time.time()
        steps = job.setdefault("steps", [])
        if not steps or steps[-1]["stage"] != stage or steps[-1]["detail"] != (detail or stage):
            steps.append({"stage": stage, "detail": detail or stage, "at": _now_ms()})


def _get_job(job_id: str) -> Optional[dict]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        return dict(job) if job else None


# ---------------------------------------------------------------------------
# Abuse protection
# ---------------------------------------------------------------------------
def _client_ip(request: Request) -> str:
    if TRUST_PROXY:
        fwd = request.headers.get("x-forwarded-for", "")
        if fwd:
            return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check_access(request: Request) -> None:
    if ACCESS_KEY and request.headers.get("x-access-key", "") != ACCESS_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing access key.")


def _check_rate_limit(ip: str) -> None:
    if RATE_LIMIT_PER_HOUR <= 0:
        return
    now = time.time()
    with _RATE_LOCK:
        window = _RATE[ip]
        while window and window[0] < now - 3600:
            window.popleft()
        if len(window) >= RATE_LIMIT_PER_HOUR:
            raise HTTPException(status_code=429, detail="Too many requests. Please try again later.")
        window.append(now)
        if len(_RATE) > 5000:  # keep the table bounded
            for key in [k for k, v in _RATE.items() if not v or v[-1] < now - 3600]:
                _RATE.pop(key, None)


# ---------------------------------------------------------------------------
# File / payload helpers
# ---------------------------------------------------------------------------
_LANGUAGES = {
    ".html": "HTML", ".htm": "HTML", ".css": "CSS", ".js": "JavaScript",
    ".mjs": "JavaScript", ".json": "JSON", ".md": "Markdown", ".svg": "SVG",
    ".txt": "Text", ".png": "Image", ".jpg": "Image", ".jpeg": "Image",
    ".webp": "Image", ".gif": "Image", ".ico": "Image",
}


def _language_for(filename: str) -> str:
    return _LANGUAGES.get(os.path.splitext(filename)[1].lower(), "Text")


def _safe_path(name: str) -> Optional[str]:
    """Return a safe relative path, or None if the name is unusable (zip-slip etc.)."""
    name = name.replace("\\", "/").strip()
    if not name or "\x00" in name or re.match(r"^[A-Za-z]:", name):
        return None
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    return "/".join(parts)


def _sanitize_files(files: Optional[dict]) -> dict:
    clean: dict = {}
    for name, content in (files or {}).items():
        safe = _safe_path(str(name))
        if safe is None:
            logger.warning("dropping unsafe generated file name: %r", name)
            continue
        clean[safe] = content
    return clean


def _slug(value: str, default: str = "project") -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", str(value or "").lower()).strip("-.")
    return slug[:60] or default


def _file_entry(name: str, content) -> dict:
    """JSON-safe file record. Binary content is carried as base64."""
    if isinstance(content, (bytes, bytearray)):
        raw = bytes(content)
        try:
            text, encoding = raw.decode("utf-8"), "utf-8"
        except UnicodeDecodeError:
            text, encoding = base64.b64encode(raw).decode("ascii"), "base64"
    else:
        text = str(content)
        raw = text.encode("utf-8")
        encoding = "utf-8"
    return {
        "name": name,
        "language": _language_for(name),
        "bytes": len(raw),
        "encoding": encoding,
        "content": text,
    }


def _result_payload(result: dict) -> dict:
    files = _sanitize_files(result.get("files"))
    file_list = [_file_entry(name, content) for name, content in files.items()]
    total_bytes = sum(f["bytes"] for f in file_list)
    return {
        "project_name": result.get("project_name", "untitled-app"),
        "stack": result.get("stack", "HTML + CSS + JavaScript"),
        "warnings": result.get("warnings", []),
        "files": file_list,
        "file_count": len(file_list),
        "total_bytes": total_bytes,
        "preview_html": build_preview_html(files),
    }


def _has_image_signature(data: bytes, ext: str) -> bool:
    if ext == ".png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in (".jpg", ".jpeg"):
        return data.startswith(b"\xff\xd8\xff")
    if ext == ".webp":
        return data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    return False


def _run_job(job_id: str, prompt: str, image_path: str, image_dir: Optional[str]) -> None:
    try:
        result = run_pipeline(prompt, image_path, progress=lambda s, d="": _progress(job_id, s, d))
        if not result or not result.get("files"):
            _update_job(job_id, status="error", stage="error", error="No files were generated. Please try again.")
            return
        payload = _result_payload(result)
        if not payload["files"]:
            _update_job(job_id, status="error", stage="error", error="No files were generated. Please try again.")
            return
        _update_job(job_id, status="done", stage="done", detail="Build complete", result=payload)
        logger.info("job_done %s files=%s", job_id, payload["file_count"])
    except Exception as e:  # noqa: BLE001
        logger.error("pipeline_failed [job=%s]: %s", job_id, e, exc_info=True)
        _update_job(job_id, status="error", stage="error", error=GENERIC_ERROR)
    finally:
        if image_dir:
            shutil.rmtree(image_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Global error handler — never leak raw exceptions to clients
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def _catch_all(request: Request, exc: Exception):
    logger.error("unhandled error on %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(status_code=500, content={"detail": GENERIC_ERROR})


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash")}


@app.post("/api/generate")
def generate(
    request: Request,
    background_tasks: BackgroundTasks,
    prompt: str = Form(...),
    reference_image: Optional[UploadFile] = File(None),
):
    _check_access(request)

    if not prompt or not prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")
    if len(prompt) > MAX_PROMPT_LEN:
        raise HTTPException(status_code=400, detail=f"Prompt too long (max {MAX_PROMPT_LEN} characters).")

    image_bytes: Optional[bytes] = None
    ext = ".png"
    if reference_image is not None:
        ext = os.path.splitext(reference_image.filename or "")[1].lower() or ".png"
        if ext not in ALLOWED_IMAGE_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported image type. Allowed: {', '.join(sorted(ALLOWED_IMAGE_EXTS))}")
        # Read at most one byte over the limit instead of the whole upload.
        image_bytes = reference_image.file.read(MAX_IMAGE_SIZE + 1)
        if len(image_bytes) > MAX_IMAGE_SIZE:
            raise HTTPException(status_code=400, detail=f"Image too large (max {MAX_IMAGE_SIZE // (1024 * 1024)}MB).")
        if not _has_image_signature(image_bytes, ext):
            raise HTTPException(status_code=400, detail="File content does not match its image type.")

    _check_rate_limit(_client_ip(request))

    with JOBS_LOCK:
        _evict_locked()
        if _running_count_locked() >= MAX_RUNNING_JOBS:
            raise HTTPException(status_code=429, detail="The server is busy. Please try again in a minute.")

    image_path = ""
    image_dir: Optional[str] = None
    if image_bytes is not None:
        image_dir = tempfile.mkdtemp()
        image_path = os.path.join(image_dir, f"reference{ext}")
        try:
            with open(image_path, "wb") as f:
                f.write(image_bytes)
        except Exception:
            shutil.rmtree(image_dir, ignore_errors=True)
            raise

    job_id = _create_job()
    background_tasks.add_task(_run_job, job_id, prompt.strip(), image_path, image_dir)
    return {"job_id": job_id, "status": "running"}


@app.get("/api/generate/status/{job_id}")
def generate_status(job_id: str):
    job = _get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job_id.")
    return {
        "status": job["status"],
        "stage": job.get("stage", "running"),
        "detail": job.get("detail", ""),
        "steps": job.get("steps", []),
        "elapsed_ms": _now_ms() - job.get("started_ms", _now_ms()),
        "error": job.get("error"),
    }


@app.get("/api/generate/result/{job_id}")
def generate_result(job_id: str):
    job = _get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job_id.")
    if job["status"] == "error":
        raise HTTPException(status_code=500, detail=job.get("error") or GENERIC_ERROR)
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="Build is not finished yet.")
    return job["result"]


@app.get("/api/generate/zip/{job_id}")
def generate_zip(job_id: str):
    job = _get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Unknown job_id.")
    if job["status"] != "done" or not job.get("result"):
        raise HTTPException(status_code=409, detail="Build is not finished yet.")

    result = job["result"]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in result.get("files", []):
            safe = _safe_path(f["name"])
            if safe is None:
                continue
            if f.get("encoding") == "base64":
                data = base64.b64decode(f["content"])
            else:
                data = f["content"].encode("utf-8")
            zf.writestr(safe, data)
    buffer.seek(0)
    name = f"{_slug(result.get('project_name', 'project'))}.zip"
    return StreamingResponse(
        buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
