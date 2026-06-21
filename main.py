import os
import tempfile
import uuid
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Header, Depends
from fastapi.responses import JSONResponse
import uvicorn

from config import settings
from services.whisper_service import get_whisper_service, WhisperService
from models.schemas import TranscriptionRequest, TranscriptionResponse

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


async def verify_api_key(x_api_key: str = Header(None)):
    if settings.API_KEY and x_api_key != settings.API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")
    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting speech recognition service...")
    service = get_whisper_service()
    logger.info("Service is ready")
    yield
    logger.info("Stopping service...")


app = FastAPI(
    title="Speech Recognition Service",
    description="Microservice for speech recognition using faster-whisper",
    version="1.0.0",
    lifespan=lifespan
)


@app.post("/transcribe", response_model=TranscriptionResponse)
async def transcribe_audio(
    file: UploadFile = File(...),
    request: TranscriptionRequest = Depends(),
    _: bool = Depends(verify_api_key)
):
    file_size = 0
    content = await file.read()
    file_size = len(content)
    
    if file_size > settings.MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max: {settings.MAX_FILE_SIZE_MB}MB"
        )
    
    allowed_extensions = {'.ogg', '.wav', '.mp3', '.flac', '.m4a'}
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format. Allowed: {', '.join(allowed_extensions)}"
        )
    
    temp_dir = tempfile.gettempdir()
    temp_filename = f"{uuid.uuid4().hex}{file_ext}"
    temp_path = os.path.join(temp_dir, temp_filename)
    
    try:
        with open(temp_path, "wb") as f:
            f.write(content)
        
        logger.info(f"Processing file: {temp_filename} ({file_size} bytes)")
        
        service = get_whisper_service()
        result = await service.transcribe(
            audio_path=temp_path,
            language=request.language,
            beam_size=request.beam_size,
            vad_filter=request.vad_filter
        )
        
        return TranscriptionResponse(
            success=True,
            **result
        )
    
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "model": settings.WHISPER_MODEL_SIZE}


@app.get("/")
async def root():
    return {
        "service": "Speech Recognition Service",
        "version": "1.0.0",
        "model": settings.WHISPER_MODEL_SIZE,
        "endpoints": {
            "transcribe": "/transcribe",
            "health": "/health"
        }
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        log_level="info",
        workers=1
    )