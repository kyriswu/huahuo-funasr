"""Process-local results for tasks that already have an inference engine reserved."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from threading import BoundedSemaphore, Lock
from time import monotonic, time
from typing import BinaryIO
from uuid import uuid4

from app.audio import AudioError, AudioTooLarge
from app.callbacks import CallbackTarget, send_callback
from app.settings import Settings

logger = logging.getLogger(__name__)
RESULT_ACK_SECONDS = 30


class TaskError(Exception):
    def __init__(self, status: int, detail: str):
        self.status, self.detail = status, detail
        super().__init__(detail)


def prepare_upload(source: BinaryIO, settings: Settings, options: dict, callback: CallbackTarget | None,
                   key: str | None) -> tuple[BinaryIO, str | None]:
    if key is not None and (not 1 <= len(key) <= 128 or any(not 33 <= ord(char) <= 126 for char in key)):
        raise TaskError(422, "Idempotency-Key must contain 1-128 printable ASCII characters without spaces")
    try:
        size = source.seek(0, os.SEEK_END)
        if size > settings.max_upload_mb * 1024 * 1024:
            raise AudioTooLarge("Encoded audio exceeds MAX_UPLOAD_MB")
        if not size:
            raise AudioError("Audio upload is empty")
        source.seek(0)
        fingerprint = None
        if key is not None:
            descriptor = {
                "audio_sha256": hashlib.file_digest(source, "sha256").hexdigest(),
                "options": options, "callback": vars(callback) if callback is not None else None,
            }
            fingerprint = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()
            source.seek(0)
        # A duplicate descriptor outlives FastAPI's upload without copying the audio.
        return os.fdopen(os.dup(source.fileno()), "rb"), fingerprint
    except OSError as error:
        logger.warning("Temporary audio unavailable: %s", type(error).__name__)
        raise TaskError(503, "Temporary audio storage is unavailable or full") from error


def _timestamp(value: float | None) -> str | None:
    return datetime.fromtimestamp(value, timezone.utc).isoformat() if value is not None else None


@dataclass
class Task:
    task_id: str
    event_id: str
    created: float
    idempotency_key: str | None
    fingerprint: str | None
    status: str = "running"
    finished: float | None = None
    consumed: float | None = None
    consumed_by: str | None = None
    body: bytes | None = None
    callback_status: str = "not_requested"
    callback_attempts: int = 0
    callback_http_status: int | None = None
    pulling: bool = False
    pull_retry_at: float | None = None


class TaskManager:
    def __init__(self, settings: Settings, metrics, process_audio, release_engine, callback_sender=None):
        self.settings = settings
        self.metrics = metrics
        self._process_audio = process_audio
        self._release_engine = release_engine
        self._sender = callback_sender or send_callback
        self._executor = ThreadPoolExecutor(max_workers=settings.inference_workers, thread_name_prefix="funasr-task")
        self._lock = Lock()
        self._tasks: dict[str, Task] = {}
        self._keys: dict[str, str] = {}
        self._history: deque[str] = deque()
        self._active = 0
        self.replay_upload = BoundedSemaphore()

    def close(self):
        self._executor.shutdown(wait=True)
        with self._lock:
            self._tasks.clear()
            self._keys.clear()
            self._history.clear()
            self._active = 0
            self.metrics.unconsumed.set(0)

    def _prune_locked(self):
        while self._history:
            task = self._tasks[self._history[0]]
            if len(self._history) <= self.settings.task_history_limit and time() - task.consumed < self.settings.task_status_ttl_seconds:
                break
            self._history.popleft()
            del self._tasks[task.task_id]
            if task.idempotency_key is not None:
                del self._keys[task.idempotency_key]

    def check_submission(self, key: str | None) -> bool:
        with self._lock:
            self._prune_locked()
            replay = key in self._keys
            if not replay:
                self._check_capacity_locked()
            return replay

    def _check_capacity_locked(self):
        if self._active >= self.settings.max_pending_tasks:
            raise TaskError(429, "Task result capacity is full; confirm pending results before submitting more")

    def _get_locked(self, task_id: str) -> Task:
        self._prune_locked()
        task = self._tasks.get(task_id)
        if task is None:
            raise TaskError(404, "Task not found; tasks are not restored after a service restart")
        return task

    @staticmethod
    def _public(task: Task) -> dict:
        return {
            "task_id": task.task_id, "status": task.status,
            "created_at": _timestamp(task.created), "started_at": _timestamp(task.created),
            "finished_at": _timestamp(task.finished), "result_available": task.body is not None,
            "consumed_at": _timestamp(task.consumed), "consumed_by": task.consumed_by,
            "callback": {"status": task.callback_status, "attempts": task.callback_attempts,
                         "last_http_status": task.callback_http_status},
        }

    def status(self, task_id: str) -> dict:
        with self._lock:
            return self._public(self._get_locked(task_id))

    @contextmanager
    def result(self, task_id: str):
        with self._lock:
            task = self._get_locked(task_id)
            if task.consumed is not None:
                raise TaskError(410, "Result has been consumed and deleted")
            if task.body is None or task.callback_status == "sending":
                raise TaskError(409, "Result is not yet available for retrieval")
            if task.pulling or (task.pull_retry_at is not None and monotonic() < task.pull_retry_at):
                raise TaskError(409, "Result delivery is awaiting acknowledgment")
            task.pulling = True
            body = task.body
        try:
            yield body
        finally:
            with self._lock:
                task.pulling = False
                task.pull_retry_at = monotonic() + RESULT_ACK_SECONDS

    def _consume_locked(self, task: Task, by: str):
        task.body = None
        task.consumed, task.consumed_by = time(), by
        if task.callback_status == "sending":
            task.callback_status = "delivered"
        self._active -= 1
        self.metrics.unconsumed.dec()
        self._history.append(task.task_id)
        self._prune_locked()

    def ack(self, task_id: str, event_id: str) -> dict:
        with self._lock:
            task = self._get_locked(task_id)
            if event_id != task.event_id:
                raise TaskError(409, "event_id does not match this task")
            offered = task.pulling or task.pull_retry_at is not None or task.callback_attempts > 0
            if task.finished is None or not offered:
                raise TaskError(409, "Result has not been offered for delivery")
            if task.consumed is None:
                self._consume_locked(task, "ack")
            return {"task_id": task_id, "event_id": event_id, "acknowledged": True, "consumed_by": task.consumed_by}

    def submit(self, engine, source: BinaryIO, options: dict, target: CallbackTarget | None,
               key: str | None, fingerprint: str | None) -> tuple[dict, bool]:
        with self._lock:
            self._prune_locked()
            if key in self._keys:
                task = self._tasks[self._keys[key]]
                if task.fingerprint != fingerprint:
                    raise TaskError(409, "Idempotency-Key was already used with different audio or options")
                return self._public(task), False
            if engine is None:
                raise TaskError(429, "Previous task is no longer available; retry submission")
            self._check_capacity_locked()
            task = Task(f"task_{uuid4().hex}", f"evt_{uuid4().hex}", time(), key, fingerprint,
                        callback_status="pending" if target is not None else "not_requested")
            # Only requests with a reserved engine can start work. This pool has no pending-task admission.
            try:
                self._executor.submit(self._run, task, engine, source, options, target)
            except RuntimeError as error:
                raise TaskError(503, "Service is stopping") from error
            self._tasks[task.task_id] = task
            if key is not None:
                self._keys[key] = task.task_id
            self._active += 1
            self.metrics.unconsumed.inc()
            return self._public(task), True

    def _run(self, task: Task, engine, source: BinaryIO, options: dict, target: CallbackTarget | None):
        try:
            with source:
                result, error = self._process_audio(engine, source, options)
            status = "failed" if error is not None else "succeeded"
            event = {"event_id": task.event_id, "event": f"task.{status}", "task_id": task.task_id,
                     "status": status, "result": result, "error": error}
            try:
                body = json.dumps(event, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
                if len(body) > self.settings.max_task_result_mb * 1024 * 1024:
                    raise ValueError("Result limit")
            except (ValueError, TypeError):
                status = "failed"
                event.update(status=status, event="task.failed", result=None, error={
                    "code": "result_unavailable", "message": "Result is invalid or exceeds MAX_TASK_RESULT_MB",
                })
                body = json.dumps(event, separators=(",", ":")).encode()
            with self._lock:
                task.status, task.body, task.finished = status, body, time()
                if target is not None:
                    task.callback_status, task.callback_attempts = "sending", 1
            if target is not None:
                self._deliver(task, target, body)
        finally:
            self._release_engine(engine)

    def _deliver(self, task: Task, target: CallbackTarget, body: bytes):
        try:
            code = self._sender(target, body, task.event_id, self.settings.callback_secret, self.settings.callback_timeout_seconds)
        except Exception as error:
            logger.warning("Callback failed: %s", type(error).__name__)
            code = None
        delivered = code is not None and 200 <= code < 300
        self.metrics.callback_attempts.labels("delivered" if delivered else "failed").inc()
        with self._lock:
            task.callback_http_status = code
            if task.consumed is None:
                if delivered:
                    self._consume_locked(task, "callback")
                else:
                    task.callback_status = "failed"
