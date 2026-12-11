from dataclasses import replace
import logging

from app.cpu_resources import available_cpu_threads, available_memory_bytes
from app.settings import DEFAULT_CPU_THREADS, Settings

logger = logging.getLogger(__name__)
MIB = 2**20
GIB = 1024 * MIB
# On the 4-vCPU A10 Pod, four one-thread workers did not beat single-worker throughput.
GPU_CPU_THREADS_PER_WORKER = 2


def read_gpu_memory(device: str) -> tuple[int, int, int]:
    """Return free, total, and this process's reserved bytes for the assigned CUDA device."""
    import torch

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return free_bytes, total_bytes, torch.cuda.memory_reserved(device)


def gpu_workers_that_fit(settings: Settings, loaded_workers: int = 0) -> int:
    free_bytes, total_bytes, reserved_bytes = read_gpu_memory(settings.device)
    worker_bytes = settings.gpu_worker_memory_mib * MIB
    reserve_bytes = max(GIB, total_bytes // 16)
    # The free amount excludes this process's model allocations. Credit existing
    # workers up to their budgets so excess measured usage still reduces capacity.
    usable_bytes = min(total_bytes, free_bytes + min(reserved_bytes, loaded_workers * worker_bytes))
    budget = max(0, usable_bytes - reserve_bytes)
    estimated = (budget + worker_bytes // 2) // worker_bytes
    # Rounding may add a slot only if it still fits the measured footprint.
    # The default lower bound is 3.75 GiB versus the 3.65 GiB A10 long-audio peak.
    minimum_worker_bytes = worker_bytes * 15 // 16
    workers = max(1, min(estimated, budget // minimum_worker_bytes))
    if loaded_workers == 0:
        logger.info("CUDA capacity device=%s free_mib=%d total_mib=%d per_worker_mib=%d reserve_mib=%d estimated=%d gpu_slots=%d",
                    settings.device, free_bytes // MIB, total_bytes // MIB, settings.gpu_worker_memory_mib,
                    reserve_bytes // MIB, estimated, workers)
    return workers


def plan_gpu_inference(settings: Settings) -> Settings:
    cpu_budget = available_cpu_threads()
    host_memory = available_memory_bytes()
    workers = min(max(1, cpu_budget // GPU_CPU_THREADS_PER_WORKER), settings.max_pending_tasks)
    if host_memory is not None:
        # Keep headroom for the service and CPU-side audio decoding/diarization.
        workers = min(workers, max(1, (host_memory - 3 * GIB) // (3 * GIB)))
    if settings.gpu_workers is not None:
        workers = min(workers, settings.gpu_workers)
    if workers > 1:
        try:
            workers = min(workers, gpu_workers_that_fit(settings))
        except RuntimeError as error:
            logger.warning("CUDA memory query failed (%s); starting one worker", type(error).__name__)
            workers = 1
    threads = min(DEFAULT_CPU_THREADS, cpu_budget // workers) if settings.auto_gpu_threads else settings.cpu_threads
    return replace(settings, gpu_workers=workers, cpu_threads=threads)
