from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


class Segment(BaseModel):
    start: float
    end: float
    text: str
    speaker: Optional[str] = None


class TranscriptionRequest(BaseModel):
    language: str = Field(default="ru", description="Language code")
    beam_size: int = Field(default=5, ge=1, le=10)
    vad_filter: bool = Field(default=True, description="Voice activity detection filter")
    diarize: bool = Field(default=False, description="Enable speaker diarization")


class TranscriptionResponse(BaseModel):
    success: bool
    text: str
    language: str
    language_probability: float
    duration: float
    segments_count: int
    segments: list[Segment] = []
    error: Optional[str] = None


class TaskStatus(str, Enum):
    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"


class TaskCreateResponse(BaseModel):
    task_id: str
    status: TaskStatus


class TaskStatusResponse(BaseModel):
    task_id: str
    status: TaskStatus
    progress: int = 0
    created_at: str = ""
    completed_at: Optional[str] = None
    transcribe_time_hms: Optional[str] = None
    audio_duration_hms: Optional[str] = None
    language: str = ""
    beam_size: int = 5
    vad_filter: bool = True
    diarize: bool = False
    original_filename: str = ""
    file_size: int = 0
    model_size: str = ""
    result: Optional[TranscriptionResponse] = None
    error: Optional[str] = None


class TaskListItem(BaseModel):
    task_id: str
    status: TaskStatus
    progress: int = 0
    created_at: str
    completed_at: Optional[str] = None
    transcribe_time_hms: Optional[str] = None
    audio_duration_hms: Optional[str] = None
    language: str
    diarize: bool
    original_filename: str
    text_preview: str = ""


class TaskListResponse(BaseModel):
    tasks: list[TaskListItem]
    total: int