import json
import sqlite3
import asyncio
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

logger = logging.getLogger(__name__)


class TaskStorage:
    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._loop = asyncio.get_event_loop()
        self._lock = asyncio.Lock()
        self._init_db()

    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self):
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'pending',
                    language TEXT NOT NULL DEFAULT 'ru',
                    beam_size INTEGER NOT NULL DEFAULT 5,
                    vad_filter INTEGER NOT NULL DEFAULT 1,
                    diarize INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    transcribe_time_sec REAL,
                    audio_duration_sec REAL,
                    text TEXT,
                    segments TEXT,
                    error TEXT,
                    original_filename TEXT,
                    file_size INTEGER,
                    model_size TEXT,
                    progress INTEGER NOT NULL DEFAULT 0
                )
            """
            )
            for col in ["progress INTEGER NOT NULL DEFAULT 0", "language_probability REAL"]:
                try:
                    conn.execute(f"ALTER TABLE tasks ADD COLUMN {col}")
                except sqlite3.OperationalError as e:
                    if "duplicate column" not in str(e):
                        raise
            conn.commit()

    async def create_task(
        self,
        task_id: str,
        original_filename: str = "",
        file_size: int = 0,
        language: str = "ru",
        beam_size: int = 5,
        vad_filter: bool = True,
    ) -> None:
        def _do():
            with self._conn() as conn:
                conn.execute(
                    """
                    INSERT INTO tasks
                        (task_id, status, language, beam_size, vad_filter,
                         created_at, original_filename, file_size, model_size, progress)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        task_id,
                        "pending",
                        language,
                        beam_size,
                        int(vad_filter),
                        datetime.utcnow().isoformat(),
                        original_filename,
                        file_size,
                        None,
                    ),
                )
                conn.commit()

        async with self._lock:
            await self._loop.run_in_executor(None, _do)

    async def update_task(self, task_id: str, **kwargs) -> None:
        def _do():
            if not kwargs:
                return
            set_clause = ", ".join(f"{k}=?" for k in kwargs)
            values = list(kwargs.values()) + [task_id]
            with self._conn() as conn:
                conn.execute(
                    f"UPDATE tasks SET {set_clause} WHERE task_id=?", values
                )
                conn.commit()

        async with self._lock:
            await self._loop.run_in_executor(None, _do)

    async def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        def _do():
            with self._conn() as conn:
                row = conn.execute(
                    "SELECT * FROM tasks WHERE task_id=?", (task_id,)
                ).fetchone()
                return dict(row) if row else None

        return await self._loop.run_in_executor(None, _do)

    async def list_tasks(
        self, limit: int = 20, offset: int = 0
    ) -> List[Dict[str, Any]]:
        def _do():
            with self._conn() as conn:
                rows = conn.execute(
                    "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
                return [dict(r) for r in rows]

        return await self._loop.run_in_executor(None, _do)

    async def count_tasks(self) -> int:
        def _do():
            with self._conn() as conn:
                row = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()
                return row[0] if row else 0
        return await self._loop.run_in_executor(None, _do)

    async def recover_stuck_tasks(self) -> int:
        def _do():
            with self._conn() as conn:
                cur = conn.execute(
                    "UPDATE tasks SET status='failed', error='Interrupted by server restart', "
                    "completed_at=? WHERE status IN ('pending','processing')",
                    (datetime.utcnow().isoformat(),),
                )
                conn.commit()
                return cur.rowcount
        async with self._lock:
            return await self._loop.run_in_executor(None, _do)


_storage: Optional[TaskStorage] = None


def get_storage() -> TaskStorage:
    global _storage
    if _storage is None:
        from config import settings
        _storage = TaskStorage(settings.DATABASE_PATH)
    return _storage
