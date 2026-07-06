import asyncio
import json
import logging
import subprocess
from typing import Optional
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


def _get_audio_duration(path: str) -> float:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", path],
            capture_output=True, text=True, timeout=10,
        )
        data = json.loads(result.stdout)
        return float(data["format"]["duration"])
    except Exception:
        return 0.0


class WhisperService:
    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8"
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        
        logger.info(f"Loading Whisper model '{model_size}' on {device}...")
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            num_workers=1
        )
        logger.info(f"Model '{model_size}' loaded")
    
    async def transcribe(
        self,
        audio_path: str,
        language: str = "ru",
        beam_size: int = 5,
        vad_filter: bool = True,
        diarize: bool = False,
        progress_callback=None,
    ) -> dict:
        try:
            loop = asyncio.get_event_loop()
            
            segments, info = await loop.run_in_executor(
                None,
                self._transcribe_sync,
                audio_path,
                language,
                beam_size,
                vad_filter
            )
            
            text = " ".join([seg.text.strip() for seg in segments])
            segs = [
                {"start": seg.start, "end": seg.end, "text": seg.text.strip(), "speaker": None}
                for seg in segments
            ]

            duration = info.duration or _get_audio_duration(audio_path) or 0.0
            logger.info("Duration: info.duration=%.1f, ffprobe=%.1f", info.duration if info.duration else 0, _get_audio_duration(audio_path))

            result = {
                "text": text,
                "language": info.language,
                "language_probability": info.language_probability,
                "duration": duration,
                "segments_count": len(segments),
                "segments": segs,
            }
            
            logger.info(f"Recognized ({info.language}): {text[:100]}...")
            
            return result
            
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            raise
    
    def _transcribe_sync(
        self,
        audio_path: str,
        language: str,
        beam_size: int,
        vad_filter: bool
    ):
        segments, info = self.model.transcribe(
            audio_path,
            language=language if language != "auto" else None,
            beam_size=beam_size,
            vad_filter=vad_filter,
            vad_parameters=dict(
                threshold=0.3,
                min_silence_duration_ms=500,
                speech_pad_ms=400,
            )
        )
        return list(segments), info


_service_instance: Optional[WhisperService] = None


def get_whisper_service() -> WhisperService:
    global _service_instance
    if _service_instance is None:
        from config import settings
        _service_instance = WhisperService(
            model_size=settings.WHISPER_MODEL_SIZE,
            device=settings.WHISPER_DEVICE,
            compute_type=settings.WHISPER_COMPUTE_TYPE
        )
    return _service_instance