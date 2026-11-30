from dataclasses import dataclass
import os
from pathlib import Path
import re

from app.cpu_resources import available_cpu_threads, available_memory_bytes


MAX_TRANSCRIPTION_SECONDS = 6 * 60 * 60
DEFAULT_MAX_UPLOAD_MB = 1024
DEFAULT_CPU_THREADS = 4
# Each CPU worker loads its own models. Leave room for initialization and inference.
AUTO_WORKER_MEMORY_BYTES = 4 * 2**30


@dataclass(frozen=True)
class Settings:
    model_root: Path = Path("/opt/models")
    model_lock: Path = Path("/opt/app/model-lock.json")
    data_dir: Path = Path("/data")
    device: str = "cuda:0"
    api_token: str = ""
    cpu_threads: int = DEFAULT_CPU_THREADS
    max_upload_mb: int = DEFAULT_MAX_UPLOAD_MB
    max_audio_seconds: int = MAX_TRANSCRIPTION_SECONDS
    max_voiceprint_seconds: int = 120
    min_voice_seconds: float = 3.0
    decode_timeout_seconds: int = 120
    batch_size_s: int = 120
    max_speakers: int = 15
    voiceprint_threshold: float = 0.5
    max_pending_tasks: int = 16
    max_task_audio_mb: int = 1024
    max_task_result_mb: int = 16
    task_status_ttl_seconds: int = 3600
    task_history_limit: int = 1024
    callback_allowed_origins: tuple[str, ...] = ()
    callback_secret: str = ""
    callback_timeout_seconds: float = 10.0
    callback_max_attempts: int = 10
    callback_retry_seconds: float = 10.0
    metrics_port: int | None = None
    model_checkpoint_mmap: bool = False
    cpu_workers: int = 1

    def __post_init__(self):
        if not re.fullmatch(r"cpu|cuda(?::\d+)?", self.device):
            raise ValueError("DEVICE must be cpu, cuda, or cuda:N")
        if self.cpu_workers < 1 or (self.cpu_workers > 1 and self.device != "cpu"):
            raise ValueError("CPU_WORKERS must be positive and multiple workers require CPU inference")
        if self.metrics_port is not None and not 0 <= self.metrics_port <= 65535:
            raise ValueError("METRICS_PORT must be a valid TCP port")
        for field in (
            "cpu_threads", "max_upload_mb", "max_audio_seconds", "max_voiceprint_seconds",
            "decode_timeout_seconds", "batch_size_s", "max_speakers",
            "max_pending_tasks", "max_task_audio_mb", "max_task_result_mb",
            "task_status_ttl_seconds", "task_history_limit", "callback_max_attempts",
        ):
            if getattr(self, field) < 1:
                raise ValueError(f"{field} must be positive")
        if self.max_audio_seconds > MAX_TRANSCRIPTION_SECONDS:
            raise ValueError(f"MAX_AUDIO_SECONDS must be at most {MAX_TRANSCRIPTION_SECONDS}")
        if not -1 <= self.voiceprint_threshold <= 1:
            raise ValueError("VOICEPRINT_THRESHOLD must be in [-1, 1]")
        if not 0 < self.min_voice_seconds <= self.max_voiceprint_seconds:
            raise ValueError("Invalid MIN_VOICE_SECONDS")
        for field in ("callback_timeout_seconds", "callback_retry_seconds"):
            if not 0 < getattr(self, field) <= 3600:
                raise ValueError(f"{field} must be in (0, 3600]")

    @classmethod
    def from_env(cls):
        metrics_port = os.getenv("METRICS_PORT")
        checkpoint_mmap = os.getenv("MODEL_CHECKPOINT_MMAP", "0")
        if checkpoint_mmap not in {"0", "1"}:
            raise ValueError("MODEL_CHECKPOINT_MMAP must be 0 or 1")
        device = os.getenv("DEVICE", "cuda:0")
        workers_setting = os.getenv("CPU_WORKERS", "auto" if device == "cpu" else "1")
        threads_setting = os.getenv("CPU_THREADS", "auto" if device == "cpu" else str(DEFAULT_CPU_THREADS))
        auto_workers = device == "cpu" and workers_setting == "auto"
        cpu_workers = 1 if workers_setting == "auto" else int(workers_setting)
        cpu_threads = DEFAULT_CPU_THREADS if threads_setting == "auto" else int(threads_setting)
        if cpu_threads < 1:
            raise ValueError("CPU_THREADS must be positive")
        if auto_workers or threads_setting == "auto":
            budget = available_cpu_threads()
            if auto_workers:
                cpu_workers = max(1, budget // cpu_threads)
                if cpu_workers > 1:
                    memory = available_memory_bytes()
                    if memory is not None:
                        cpu_workers = min(cpu_workers, max(1, memory // AUTO_WORKER_MEMORY_BYTES))
            if threads_setting == "auto":
                if cpu_workers > budget:
                    raise ValueError(f"CPU_WORKERS exceeds the available CPU budget ({budget})")
                threads_per_worker = budget // max(1, cpu_workers)
                cpu_threads = min(DEFAULT_CPU_THREADS, threads_per_worker) if device == "cpu" else threads_per_worker
        return cls(
            model_root=Path(os.getenv("MODEL_ROOT", "/opt/models")),
            model_lock=Path(os.getenv("MODEL_LOCK", "/opt/app/model-lock.json")),
            data_dir=Path(os.getenv("DATA_DIR", "/data")),
            device=device,
            api_token=os.getenv("API_TOKEN", ""),
            cpu_threads=cpu_threads,
            cpu_workers=cpu_workers,
            max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", str(DEFAULT_MAX_UPLOAD_MB))),
            max_audio_seconds=int(os.getenv("MAX_AUDIO_SECONDS", str(MAX_TRANSCRIPTION_SECONDS))),
            max_voiceprint_seconds=int(os.getenv("MAX_VOICEPRINT_SECONDS", "120")),
            min_voice_seconds=float(os.getenv("MIN_VOICE_SECONDS", "3")),
            decode_timeout_seconds=int(os.getenv("DECODE_TIMEOUT_SECONDS", "120")),
            batch_size_s=int(os.getenv("BATCH_SIZE_S", "120")),
            max_speakers=int(os.getenv("MAX_SPEAKERS", "15")),
            voiceprint_threshold=float(os.getenv("VOICEPRINT_THRESHOLD", "0.5")),
            max_pending_tasks=int(os.getenv("MAX_PENDING_TASKS", "16")),
            max_task_audio_mb=int(os.getenv("MAX_TASK_AUDIO_MB", "1024")),
            max_task_result_mb=int(os.getenv("MAX_TASK_RESULT_MB", "16")),
            task_status_ttl_seconds=int(os.getenv("TASK_STATUS_TTL_SECONDS", "3600")),
            task_history_limit=int(os.getenv("TASK_HISTORY_LIMIT", "1024")),
            callback_allowed_origins=tuple(
                item.strip() for item in os.getenv("CALLBACK_ALLOWED_ORIGINS", "").split(",") if item.strip()
            ),
            callback_secret=os.getenv("CALLBACK_SECRET", ""),
            callback_timeout_seconds=float(os.getenv("CALLBACK_TIMEOUT_SECONDS", "10")),
            callback_max_attempts=int(os.getenv("CALLBACK_MAX_ATTEMPTS", "10")),
            callback_retry_seconds=float(os.getenv("CALLBACK_RETRY_SECONDS", "10")),
            metrics_port=int(metrics_port) if metrics_port else None,
            model_checkpoint_mmap=checkpoint_mmap == "1",
        )
