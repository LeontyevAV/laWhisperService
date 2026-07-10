from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


class Segment(BaseModel):
    start: float
    end: float
    text: str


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
    original_filename: str = ""
    file_size: int = 0
    model_size: Optional[str] = ""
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
    original_filename: str
    text_preview: str = ""


class TaskListResponse(BaseModel):
    tasks: list[TaskListItem]
    total: int