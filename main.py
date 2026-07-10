import os
import asyncio
import json
import subprocess
import tempfile
import uuid
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Header, Depends, Query
from fastapi.responses import JSONResponse
from starlette import status
import uvicorn

from config import settings
from services.whisper_service import get_whisper_service
from services.task_manager import get_task_manager
from services.storage import get_storage
from models.schemas import (
    TranscriptionResponse,
    Segment,
    TaskCreateResponse,
    TaskStatusResponse,
    TaskListItem,
    TaskListResponse,
    TaskStatus,
)

# --- Logging setup ---
logger = logging.getLogger(__name__)

root_logger = logging.getLogger()
for handler in root_logger.handlers[:]:
    root_logger.removeHandler(handler)
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    force=True,
)

if settings.LOG_FILE:
    log_dir = Path(settings.LOG_FILE).parent
    log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        settings.LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=3
    )
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )
    root_logger.addHandler(file_handler)


# --- Helpers ---
def _sec_to_hms(seconds: float) -> str:
    h, r = divmod(int(seconds), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _format_task(task: dict) -> dict:
    segs = []
    raw_segments = task.get("segments")
    if raw_segments and isinstance(raw_segments, str):
        try:
            segs = json.loads(raw_segments)
        except json.JSONDecodeError:
            pass

    segments = [Segment(**s) for s in segs] if segs else []

    result = None
    if task.get("status") == TaskStatus.completed.value and task.get("text"):
        result = TranscriptionResponse(
            success=True,
            text=task["text"] or "",
            language=task.get("language", ""),
            language_probability=task.get("language_probability", 1.0),
            duration=task.get("audio_duration_sec", 0),
            segments_count=len(segments),
            segments=segments,
        )

    audio_hms = (
        _sec_to_hms(task["audio_duration_sec"])
        if task.get("audio_duration_sec")
        else None
    )
    transcribe_hms = (
        _sec_to_hms(task["transcribe_time_sec"])
        if task.get("transcribe_time_sec")
        else None
    )

    return {
        "task_id": task["task_id"],
        "status": TaskStatus(task["status"]),
        "progress": task.get("progress", 0),
        "created_at": task.get("created_at", ""),
        "completed_at": task.get("completed_at"),
        "transcribe_time_hms": transcribe_hms,
        "audio_duration_hms": audio_hms,
        "language": task.get("language", ""),
        "beam_size": task.get("beam_size", 5),
        "vad_filter": bool(task.get("vad_filter", True)),
        "original_filename": task.get("original_filename", ""),
        "file_size": task.get("file_size", 0),
        "model_size": task.get("model_size") or "",
        "result": result,
        "error": task.get("error"),
    }


# --- Auth ---
async def verify_api_key(x_api_key: str = Header(None)):
    if settings.SPEECH_API_KEY and x_api_key != settings.SPEECH_API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return True


# --- Lifespan ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting speech recognition service...")
    get_whisper_service()
    storage = get_storage()
    recovered = await storage.recover_stuck_tasks()
    if recovered:
        logger.info("Recovered %d stuck tasks (marked as failed)", recovered)
    logger.info("Service is ready")
    yield
    logger.info("Stopping service...")


app = FastAPI(
    title="Speech Recognition Service",
    description="Microservice for speech recognition using faster-whisper",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": str(exc)},
    )


# --- File helpers ---
def _convert_to_wav(input_path: str) -> str:
    """Convert audio to 16kHz mono WAV PCM (fixes VBR MP3 truncation in whisper)."""
    output_path = os.path.splitext(input_path)[0] + ".wav"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "quiet", "-i", input_path,
             "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", output_path],
            check=True, capture_output=True, timeout=120
        )
        os.unlink(input_path)
        logger.info("Converted to WAV: %s", output_path)
        return output_path
    except Exception as e:
        logger.warning("Failed to convert to WAV, using original: %s", e)
        return input_path

def _save_upload(file: UploadFile, content: bytes) -> str:
    allowed_extensions = {".ogg", ".oga", ".wav", ".mp3", ".flac", ".m4a"}
    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format. Allowed: {', '.join(allowed_extensions)}",
        )

    temp_dir = tempfile.gettempdir()
    temp_filename = f"{uuid.uuid4().hex}{file_ext}"
    temp_path = os.path.join(temp_dir, temp_filename)

    with open(temp_path, "wb") as f:
        f.write(content)

    if file_ext != ".wav":
        temp_path = _convert_to_wav(temp_path)

    logger.info(f"Saved upload: {os.path.basename(temp_path)} ({len(content)} bytes)")
    return temp_path


async def read_upload(file: UploadFile) -> bytes:
    file.file.seek(0, 2)
    size = file.file.tell()
    if size > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max: {settings.MAX_FILE_SIZE_MB}MB",
        )
    file.file.seek(0)
    content = await file.read()
    return content


# --- Endpoints ---
@app.post("/transcribe", response_model=TaskCreateResponse)
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str = Form("ru"),
    beam_size: int = Form(5),
    vad_filter: bool = Form(True),
    _: bool = Depends(verify_api_key),
):
    content = await read_upload(file)
    temp_path = _save_upload(file, content)

    task_manager = get_task_manager()
    service = get_whisper_service()
    task_id = await task_manager.create_task(
        audio_path=temp_path,
        language=language,
        beam_size=beam_size,
        vad_filter=vad_filter,
        original_filename=file.filename or "",
        file_size=len(content),
    )

    model_size = settings.WHISPER_MODEL_SIZE
    asyncio.ensure_future(task_manager.process(task_id, service, model_size=model_size))

    return TaskCreateResponse(task_id=task_id, status=TaskStatus.pending)


@app.get("/tasks/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(task_id: str):
    task_manager = get_task_manager()
    task = await task_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    try:
        return _format_task(task)
    except Exception as e:
        logger.exception("Error formatting task %s", task_id)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tasks", response_model=TaskListResponse)
async def list_tasks(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    task_manager = get_task_manager()
    tasks = await task_manager.list_tasks(limit=limit, offset=offset)
    total = await task_manager.count_tasks()

    items = []
    for t in tasks:
        audio_hms = (
            _sec_to_hms(t["audio_duration_sec"])
            if t.get("audio_duration_sec")
            else None
        )
        transcribe_hms = (
            _sec_to_hms(t["transcribe_time_sec"])
            if t.get("transcribe_time_sec")
            else None
        )
        text = t.get("text", "") or ""
        items.append(
            TaskListItem(
                task_id=t["task_id"],
                status=TaskStatus(t["status"]),
                progress=t.get("progress", 0),
                created_at=t.get("created_at", ""),
                completed_at=t.get("completed_at"),
                transcribe_time_hms=transcribe_hms,
                audio_duration_hms=audio_hms,
                language=t.get("language", ""),
                original_filename=t.get("original_filename", ""),
                text_preview=text[:200],
            )
        )

    return TaskListResponse(tasks=items, total=total)


@app.get("/health")
async def health_check():
    model = os.path.basename(settings.WHISPER_MODEL_SIZE) if "/" in settings.WHISPER_MODEL_SIZE else settings.WHISPER_MODEL_SIZE
    return {"status": "healthy", "model": model}


@app.get("/")
async def root():
    return {
        "service": "Speech Recognition Service",
        "version": "1.0.0",
        "model": settings.WHISPER_MODEL_SIZE if "/" not in settings.WHISPER_MODEL_SIZE else os.path.basename(settings.WHISPER_MODEL_SIZE),
        "endpoints": {
            "transcribe": "POST /transcribe",
            "task_status": "GET /tasks/{task_id}",
            "task_list": "GET /tasks",
            "health": "GET /health",
        },
    }


def main():
    uvicorn.run(
        app,
        host=settings.HOST,
        port=settings.PORT,
        log_level="info",
        workers=1,
    )


if __name__ == "__main__":
    main()
