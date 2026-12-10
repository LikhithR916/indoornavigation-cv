"""Background worker queue for long-running SLAM and OCR jobs with progress & cancel."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable
import uuid


@dataclass
class BackgroundJob:
    """Thread-safe state container for a background job."""

    job_id: str
    title: str
    status: str = "queued"  # queued | running | completed | failed | cancelled
    progress: float = 0.0
    message: str = "Queued..."
    result: Any = None
    error: str = ""
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    future: Future | None = None


class JobManager:
    """Manages background SLAM/OCR jobs so Streamlit remains responsive."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="indnav_worker")
        self._lock = threading.Lock()
        self._jobs: dict[str, BackgroundJob] = {}

    def submit(
        self,
        title: str,
        fn: Callable[[Callable[[float, str], None], threading.Event], Any],
    ) -> str:
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        job = BackgroundJob(job_id=job_id, title=title)

        def progress_cb(frac: float, msg: str) -> None:
            with self._lock:
                job.progress = max(0.0, min(1.0, float(frac)))
                job.message = str(msg)

        def runner() -> Any:
            with self._lock:
                if job.cancel_event.is_set():
                    job.status = "cancelled"
                    job.message = "Cancelled before start."
                    job.finished_at = time.time()
                    return None
                job.status = "running"
                job.message = "Starting..."
            try:
                res = fn(progress_cb, job.cancel_event)
                with self._lock:
                    if job.cancel_event.is_set():
                        job.status = "cancelled"
                        job.message = "Cancelled by user."
                    else:
                        job.status = "completed"
                        job.progress = 1.0
                        job.message = "Completed."
                        job.result = res
                    job.finished_at = time.time()
                return res
            except InterruptedError:
                with self._lock:
                    job.status = "cancelled"
                    job.message = "Cancelled by user."
                    job.finished_at = time.time()
                return None
            except Exception as exc:
                with self._lock:
                    job.status = "failed"
                    job.error = str(exc)
                    job.message = f"Failed: {exc}"
                    job.finished_at = time.time()
                return None

        with self._lock:
            self._jobs[job_id] = job
            job.future = self._executor.submit(runner)
        return job_id

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return {
                "job_id": job.job_id,
                "title": job.title,
                "status": job.status,
                "progress": job.progress,
                "message": job.message,
                "result": job.result,
                "error": job.error,
                "elapsed_s": round((job.finished_at or time.time()) - job.created_at, 1),
            }

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            job.cancel_event.set()
            if job.status == "queued" and job.future is not None:
                job.future.cancel()
                job.status = "cancelled"
                job.message = "Cancelled."
            return True

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            ids = list(self._jobs.keys())
        return [j for jid in reversed(ids) if (j := self.get(jid)) is not None]
