from pydantic import BaseModel, Field
from typing import Optional


class TranscriptionRequest(BaseModel):
    language: str = Field(default="ru", description="Language code")
    beam_size: int = Field(default=5, ge=1, le=10)
    vad_filter: bool = Field(default=True, description="Voice activity detection filter")


class TranscriptionResponse(BaseModel):
    success: bool
    text: str
    language: str
    language_probability: float
    duration: float
    segments_count: int
    error: Optional[str] = None