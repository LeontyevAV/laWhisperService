import json
import asyncio
import os
import logging
from typing import Optional
from datetime import datetime

from services.storage import get_storage
from models.schemas import TaskStatus

logger = logging.getLogger(__name__)


class TaskManager:
    def __init__(self):
        self._storage = get_storage()
        self._audio_paths: dict[str, str] = {}

    async def create_task(
        self,
        audio_path: str,
        language: str,
        beam_size: int,
        vad_filter: bool,
        original_filename: str = "",
        file_size: int = 0,
    ) -> str:
        import uuid
        task_id = uuid.uuid4().hex
        self._audio_paths[task_id] = audio_path
        await self._storage.create_task(
            task_id=task_id,
            original_filename=original_filename,
            file_size=file_size,
            language=language,
            beam_size=beam_size,
            vad_filter=vad_filter,
        )
        return task_id

    async def get_task(self, task_id: str) -> Optional[dict]:
        return await self._storage.get_task(task_id)

    async def list_tasks(self, limit: int = 20, offset: int = 0) -> list:
        return await self._storage.list_tasks(limit=limit, offset=offset)

    async def count_tasks(self) -> int:
        return await self._storage.count_tasks()

    async def _progress_tracker(self, task_id: str, cb_called: list, file_size: int = 0):
        """Fallback progress estimation based on file size (if no real callback)."""
        estimated_sec = max(30, file_size / 50000)
        interval = 2
        elapsed = 0
        while elapsed < estimated_sec:
            if cb_called[0]:
                return
            await asyncio.sleep(interval)
            elapsed += interval
            pct = min(95, int(elapsed / estimated_sec * 100))
            await self._storage.update_task(task_id, progress=pct)

    async def process(self, task_id: str, service, model_size: str = ""):
        await self._storage.update_task(task_id, status=TaskStatus.processing.value)

        audio_path = self._audio_paths.get(task_id)
        if not audio_path:
            await self._storage.update_task(
                task_id, status=TaskStatus.failed.value, error="Audio file not found"
            )
            return

        task = await self._storage.get_task(task_id)
        if not task:
            return

        processing_start = datetime.utcnow()
        await self._storage.update_task(task_id, model_size=model_size)

        last_logged_pct = [0]
        cb_called = [False]

        def progress_callback(pct: float):
            cb_called[0] = True
            progress = int(pct)
            asyncio.ensure_future(
                self._storage.update_task(task_id, progress=progress)
            )
            if progress > last_logged_pct[0]:
                last_logged_pct[0] = progress
                logger.info("Task %s: progress %d%%", task_id, progress)

        progress_task = asyncio.ensure_future(
            self._progress_tracker(task_id, cb_called, file_size=task.get("file_size", 0))
        )

        try:
            result = await service.transcribe(
                audio_path=audio_path,
                language=task["language"],
                beam_size=task["beam_size"],
                vad_filter=bool(task["vad_filter"]),
                progress_callback=progress_callback,
            )

            progress_task.cancel()
            processing_end = datetime.utcnow()
            transcribe_time = (processing_end - processing_start).total_seconds()

            audio_duration = result.get("duration", 0)
            text = result.get("text", "")
            segments = result.get("segments", [])

            language_probability = result.get("language_probability", 1.0)

            await self._storage.update_task(
                task_id,
                status=TaskStatus.completed.value,
                completed_at=processing_end.isoformat(),
                transcribe_time_sec=transcribe_time,
                audio_duration_sec=audio_duration,
                text=text,
                segments=json.dumps(segments, ensure_ascii=False) if segments else None,
                language_probability=language_probability,
                error=None,
                progress=100,
            )

        except Exception as e:
            progress_task.cancel()
            logger.error(f"Task {task_id} failed: {e}")
            await self._storage.update_task(
                task_id,
                status=TaskStatus.failed.value,
                completed_at=datetime.utcnow().isoformat(),
                error=str(e),
            )

        finally:
            self._audio_paths.pop(task_id, None)
            if os.path.exists(audio_path):
                os.unlink(audio_path)


_task_manager: Optional[TaskManager] = None


def get_task_manager() -> TaskManager:
    global _task_manager
    if _task_manager is None:
        _task_manager = TaskManager()
    return _task_manager
