from dataclasses import dataclass, replace
import logging

from app.cpu_resources import available_cpu_threads, available_memory_bytes
from app.settings import DEFAULT_CPU_THREADS, Settings

logger = logging.getLogger(__name__)
MIB = 2**20
GIB = 1024 * MIB
CPU_SAMPLE_SECONDS = 10


@dataclass(frozen=True)
class GpuPlan:
    settings: Settings
    initial_workers: int


class CpuPressure:
    """Change admission after two consecutive windows agree."""
    def __init__(self, capacity: float):
        self.capacity = capacity
        self.previous: tuple[int, int, float | None] | None = None
        self.previous_time = 0.0
        self.direction = 0

    def step(self, current: tuple[int, int, float | None] | None, now: float, busy: bool, demand: bool) -> int:
        previous, self.previous = self.previous, current
        elapsed, self.previous_time = now - self.previous_time, now
        direction = 0
        if previous is not None and current is not None and elapsed > 0:
            periods = current[0] - previous[0]
            throttled = current[1] - previous[1]
            quota_pressure = throttled / periods if periods > 0 and throttled >= 0 else None
            usage = None
            if previous[2] is not None and current[2] is not None and current[2] >= previous[2]:
                usage = (current[2] - previous[2]) / (elapsed * self.capacity)
            high_usage = usage is not None and usage >= 0.90
            high_throttle = quota_pressure is not None and quota_pressure >= 0.25
            if busy and (high_usage or high_throttle):
                direction = -1
            elif demand and (usage is not None or quota_pressure is not None):
                if (usage is None or usage <= 0.75) and (quota_pressure is None or quota_pressure <= 0.05):
                    direction = 1
        if direction and direction == self.direction:
            self.direction = 0
            return direction
        self.direction = direction
        return 0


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
    workers = max(1, budget // worker_bytes)
    if loaded_workers == 0:
        logger.info("CUDA capacity device=%s free_mib=%d total_mib=%d per_worker_mib=%d reserve_mib=%d gpu_slots=%d",
                    settings.device, free_bytes // MIB, total_bytes // MIB, settings.gpu_worker_memory_mib,
                    reserve_bytes // MIB, workers)
    return workers


def plan_gpu_inference(settings: Settings) -> GpuPlan:
    cpu_budget = available_cpu_threads()
    host_memory = available_memory_bytes()
    workers = settings.max_pending_tasks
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
    initial = min(workers, max(1, cpu_budget // 2))
    threads = min(DEFAULT_CPU_THREADS, cpu_budget // initial) if settings.auto_gpu_threads else settings.cpu_threads
    logger.info("GPU inference admission initial=%d ceiling=%d", initial, workers)
    return GpuPlan(replace(settings, gpu_workers=workers, cpu_threads=threads), initial)
