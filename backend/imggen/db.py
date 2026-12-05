import json
import os
import sqlite3
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from time import time_ns
from uuid import UUID

from .schemas import ACTIVE, JobRequest, Status


def now_ms() -> int:
    return time_ns() // 1_000_000


def serialize(row: sqlite3.Row) -> dict:
    job = dict(row)
    job["params"] = json.loads(job["params"])
    names = json.loads(job["images"]) if job["images"] else []
    job["images"] = [f"/images/{job['id']}/{name}" for name in names]
    return job


class Database:
    def __init__(self, root: Path | None = None):
        default = Path(__file__).resolve().parents[2] / "data"
        self.root = (root or Path(os.environ.get("IMGGEN_DATA_DIR", str(default)))).resolve()
        self.images = self.root / "images"

    @contextmanager
    def connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.root / "app.db", timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                if write:
                    connection.execute("BEGIN IMMEDIATE")
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        self.images.mkdir(parents=True, exist_ok=True)
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))

    def get(self, job_id: UUID) -> dict | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (str(job_id),)).fetchone()
        return serialize(row) if row else None

    def history(self, before: int | None, limit: int) -> dict:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT * FROM jobs WHERE user_id = 'local' AND created_at < ?
                   ORDER BY created_at DESC LIMIT ?""",
                (before if before is not None else 2**63 - 1, limit + 1),
            ).fetchall()
        return {
            "items": [serialize(row) for row in rows[:limit]],
            "next": rows[limit - 1]["created_at"] if len(rows) > limit else None,
        }

    def enqueue(self, job_id: UUID, job: JobRequest, publish: Callable[[], object]) -> int | None:
        with self.connect(write=True) as connection:
            counts = connection.execute(
                """SELECT COUNT(*) AS active, COUNT(CASE WHEN status = 'queued' THEN 1 END) AS queued
                   FROM jobs WHERE user_id = 'local' AND status IN ('queued', 'running')"""
            ).fetchone()
            if counts["active"] >= 2:
                return None
            last = connection.execute(
                "SELECT MAX(created_at) FROM jobs WHERE user_id = 'local'"
            ).fetchone()[0]
            connection.execute(
                "INSERT INTO jobs (id, status, prompt, params, created_at) VALUES (?, ?, ?, ?, ?)",
                (str(job_id), Status.QUEUED, job.prompt, job.model_dump_json(exclude={"prompt"}),
                 max(now_ms(), (last or 0) + 1)),
            )
            # The consumer takes the same write lock before claiming, so it cannot see an uncommitted job.
            publish()
            return counts["queued"] + 1

    def start(self, job_id: UUID) -> bool:
        # 'running' is allowed too: a job recovered from a crashed worker restarts from scratch.
        with self.connect(write=True) as connection:
            changed = connection.execute(
                "UPDATE jobs SET status = ?, started_at = ? WHERE id = ? AND status IN (?, ?)",
                (Status.RUNNING, now_ms(), str(job_id), *ACTIVE),
            ).rowcount
        return changed == 1

    def cancel(self, job_id: UUID) -> Status | None:
        with self.connect(write=True) as connection:
            row = connection.execute("SELECT status FROM jobs WHERE id = ?", (str(job_id),)).fetchone()
            if row and row["status"] in ACTIVE:
                connection.execute(
                    "UPDATE jobs SET status = ?, finished_at = ? WHERE id = ?",
                    (Status.CANCELLED, now_ms(), str(job_id)),
                )
            return Status(row["status"]) if row else None

    def is_running(self, job_id: UUID) -> bool:
        with self.connect() as connection:
            return connection.execute(
                "SELECT 1 FROM jobs WHERE id = ? AND status = ?", (str(job_id), Status.RUNNING)
            ).fetchone() is not None

    def finish(
        self, job_id: UUID, status: Status, *,
        gen_ms: int, error: str | None = None, names: list[str] | None = None,
        staged: Path | None = None,
    ) -> bool:
        final = self.images / str(job_id)
        moved = False
        try:
            with self.connect(write=True) as connection:
                changed = connection.execute(
                    """UPDATE jobs SET status = ?, finished_at = ?, error = ?, images = ?, gen_ms = ?
                       WHERE id = ? AND status IN (?, ?)""",
                    (status, now_ms(), error, json.dumps(names) if names else None,
                     gen_ms, str(job_id), *ACTIVE),
                ).rowcount
                if changed and staged is not None:
                    staged.rename(final)
                    moved = True
        except BaseException:
            if moved:
                final.rename(staged)
            raise
        return changed == 1

    def delete(self, job_id: UUID) -> Status | None:
        image_dir = self.images / str(job_id)
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            backup = Path(directory) / "images"
            try:
                with self.connect(write=True) as connection:
                    row = connection.execute("SELECT status FROM jobs WHERE id = ?", (str(job_id),)).fetchone()
                    if row is None:
                        return None
                    status = Status(row["status"])
                    if status not in ACTIVE:
                        if image_dir.exists():
                            image_dir.rename(backup)
                        connection.execute("DELETE FROM jobs WHERE id = ?", (str(job_id),))
                    return status
            except BaseException:
                if backup.exists():
                    backup.rename(image_dir)
                raise
