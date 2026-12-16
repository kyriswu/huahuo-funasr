import os

import pytest

from app.cpu_resources import cpu_counters
from app.gpu_resources import plan_gpu_inference
from app.settings import Settings


@pytest.fixture
def cpu_cgroup_files(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    proc.mkdir()
    mount = tmp_path / "cgroup"
    mount.mkdir()
    monkeypatch.setattr("app.cpu_resources.PROC_SELF", proc)
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.delenv("CPU_THREADS", raising=False)
    monkeypatch.delenv("CPU_WORKERS", raising=False)
    monkeypatch.delenv("CPU_BUDGET_MILLICORES", raising=False)
    monkeypatch.delenv("MEMORY_BUDGET_BYTES", raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(32)), raising=False)
    actual_sysconf = os.sysconf
    memory = {"SC_PHYS_PAGES": 64 * 2**30 // 4096, "SC_PAGE_SIZE": 4096}
    monkeypatch.setattr(os, "sysconf", lambda key: memory[key] if key in memory else actual_sysconf(key))
    return proc, mount


@pytest.mark.parametrize(("quota", "workers", "threads"), [
    (50000, 1, 1), (250000, 1, 2), (400000, 1, 4), (750000, 1, 4),
    (800000, 2, 4), (1600000, 4, 4), (3200000, 8, 4),
])
def test_cpu_concurrency_follows_pod_quota(cpu_cgroup_files, quota, workers, threads):
    proc, mount = cpu_cgroup_files
    (proc / "cgroup").write_text("0::/\n")
    (proc / "mountinfo").write_text(f"31 22 0:28 / {mount} ro - cgroup2 cgroup rw\n")
    (mount / "cpu.max").write_text(f"{quota} 100000\n")
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads) == (workers, threads)


@pytest.mark.parametrize(("cores", "memory_gib", "workers", "task_slots"), [
    (16, 16, 2, 16), (32, 32, 4, 16), (64, 64, 8, 16), (128, 128, 16, 16), (128, 16, 2, 16), (128, 256, 32, 32),
])
def test_auto_cpu_capacity_and_result_limit_scale_with_pod(cores, memory_gib, workers, task_slots, monkeypatch):
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("CPU_THREADS", "auto")
    monkeypatch.setenv("CPU_WORKERS", "auto")
    monkeypatch.delenv("MAX_PENDING_TASKS", raising=False)
    monkeypatch.setattr("app.settings.available_cpu_threads", lambda: cores)
    monkeypatch.setattr("app.settings.available_memory_bytes", lambda: memory_gib * 2**30)
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads, settings.max_pending_tasks) == (workers, 4, task_slots)

    monkeypatch.setenv("MAX_PENDING_TASKS", "24")
    assert Settings.from_env().max_pending_tasks == 24


def test_cpu_threads_use_tighter_ancestor_quota_or_affinity(cpu_cgroup_files, monkeypatch):
    proc, mount = cpu_cgroup_files
    (proc / "cgroup").write_text("0::/kubepods/pod1/container1\n")
    (proc / "mountinfo").write_text(f"31 22 0:28 /kubepods {mount} ro - cgroup2 cgroup rw\n")
    child = mount / "pod1" / "container1"
    child.mkdir(parents=True)
    (child / "cpu.max").write_text("1600000 100000\n")
    (child.parent / "cpu.max").write_text("800000 100000\n")
    monkeypatch.setenv("CPU_THREADS", "auto")
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads) == (2, 4)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 2, 4, 6})
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads) == (1, 4)


@pytest.mark.parametrize(("millicores", "memory_gib", "quota", "memory_max_gib", "expected"), [
    (31850, 63, "max", "max", 7),
    (15850, 63, "max", "max", 3),
    (31850, 16, "max", "max", 2),
    (31850, 63, "800000", 24, 2),
    (31850, 63, "1600000", 8, 1),
    (63850, 127, "max", "max", 8),  # The host in this fixture only exposes 32 logical CPUs.
])
def test_cpu_workers_use_the_tightest_pod_budget(cpu_cgroup_files, monkeypatch, millicores, memory_gib, quota, memory_max_gib, expected):
    proc, mount = cpu_cgroup_files
    (proc / "cgroup").write_text("0::/\n")
    (proc / "mountinfo").write_text(f"31 22 0:28 / {mount} ro - cgroup2 cgroup rw\n")
    (mount / "cpu.max").write_text(f"{quota} 100000\n")
    memory_max = memory_max_gib * 2**30 if isinstance(memory_max_gib, int) else memory_max_gib
    (mount / "memory.max").write_text(f"{memory_max}\n")
    monkeypatch.setenv("CPU_THREADS", "4")
    monkeypatch.setenv("CPU_WORKERS", "auto")
    monkeypatch.setenv("CPU_BUDGET_MILLICORES", str(millicores))
    monkeypatch.setenv("MEMORY_BUDGET_BYTES", str(memory_gib * 2**30))
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads) == (expected, 4)


def test_cpu_threads_read_v1_cpu_controller(cpu_cgroup_files):
    proc, mount = cpu_cgroup_files
    (proc / "cgroup").write_text("3:cpu,cpuacct:/kubepods/pod1\n")
    (proc / "mountinfo").write_text(f"31 22 0:28 /kubepods {mount} ro - cgroup cgroup rw,cpu,cpuacct\n")
    group = mount / "pod1"
    group.mkdir()
    (group / "cpu.cfs_quota_us").write_text("800000\n")
    (group / "cpu.cfs_period_us").write_text("100000\n")
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads) == (2, 4)


def test_cpu_pressure_reads_usage_without_throttle_counters(tmp_path):
    stat = tmp_path / "cpu.stat"
    stat.write_text("usage_usec 1234567\nuser_usec 1000000\nsystem_usec 234567\n")
    assert cpu_counters(stat) == (None, None, 1.234567)


def test_unlimited_or_missing_cgroup_uses_visible_cpus(cpu_cgroup_files, monkeypatch):
    proc, mount = cpu_cgroup_files
    (proc / "cgroup").write_text("0::/\n")
    (proc / "mountinfo").write_text(f"31 22 0:28 / {mount} ro - cgroup2 cgroup rw\n")
    (mount / "cpu.max").write_text("max 100000\n")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {1, 2, 3, 4, 5, 6})
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads) == (1, 4)
    (proc / "cgroup").unlink()
    monkeypatch.delattr(os, "sched_getaffinity")
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads) == (3, 4)


def test_auto_workers_use_the_tightest_v2_memory_limit(cpu_cgroup_files, monkeypatch):
    proc, mount = cpu_cgroup_files
    (proc / "cgroup").write_text("0::/pod1/container1\n")
    (proc / "mountinfo").write_text(f"31 22 0:28 / {mount} ro - cgroup2 cgroup rw\n")
    child = mount / "pod1" / "container1"
    child.mkdir(parents=True)
    (child / "cpu.max").write_text("800000 100000\n")
    (child / "memory.max").write_text("max\n")
    (child.parent / "memory.max").write_text(f"{6 * 2**30}\n")
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads) == (1, 4)

    monkeypatch.setenv("CPU_WORKERS", "2")
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads) == (2, 4)


def test_auto_workers_read_v1_memory_controller(cpu_cgroup_files):
    proc, mount = cpu_cgroup_files
    (proc / "cgroup").write_text("4:memory:/kubepods/pod1\n")
    (proc / "mountinfo").write_text(f"31 22 0:28 /kubepods {mount} ro - cgroup cgroup rw,memory\n")
    group = mount / "pod1"
    group.mkdir()
    (group / "memory.limit_in_bytes").write_text(f"{24 * 2**30}\n")
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads) == (3, 4)


def test_cpu_threads_preserve_explicit_override_and_gpu_default(cpu_cgroup_files, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(8)))
    monkeypatch.setenv("CPU_THREADS", "3")
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads) == (2, 3)
    monkeypatch.delenv("CPU_THREADS")
    monkeypatch.setenv("DEVICE", "cuda:0")
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads) == (1, 4)


def test_cpu_workers_split_the_automatic_thread_budget(cpu_cgroup_files, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(8)))
    monkeypatch.setenv("CPU_WORKERS", "2")
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads) == (2, 4)

    monkeypatch.setenv("CPU_THREADS", "1")
    settings = Settings.from_env()
    assert (settings.cpu_workers, settings.cpu_threads) == (2, 1)

    monkeypatch.setenv("DEVICE", "cuda:0")
    with pytest.raises(ValueError, match="CPU_WORKERS.*CPU"):
        Settings.from_env()


def test_default_transcription_limits_support_six_hour_recordings(monkeypatch):
    monkeypatch.delenv("MAX_AUDIO_SECONDS", raising=False)
    monkeypatch.delenv("MAX_UPLOAD_MB", raising=False)
    for settings in (Settings(), Settings.from_env()):
        assert settings.max_audio_seconds == 21600
        assert settings.max_upload_mb * 1024 * 1024 >= 21600 * 16000 * 2 + 44


def test_gpu_worker_count_is_automatic_by_default_and_accepts_an_explicit_limit(monkeypatch):
    monkeypatch.setenv("DEVICE", "cuda:0")
    monkeypatch.delenv("GPU_WORKERS", raising=False)
    assert Settings.from_env().gpu_workers is None

    monkeypatch.setenv("GPU_WORKERS", "auto")
    assert Settings.from_env().gpu_workers is None
    monkeypatch.setenv("GPU_WORKERS", "2")
    assert Settings.from_env().gpu_workers == 2


@pytest.mark.parametrize(("free", "total", "cores", "host", "limit", "ceiling", "initial"), [
    (8, 8, 4, 15, None, 1, 1),
    (15, 16, 6, 24, None, 3, 3),
    (16, 16, 8, 24, None, 3, 3),
    (21, 22, 8, 15, None, 4, 4),
    (21, 22, 4, 15, None, 4, 2),
    (21, 22, 1, 15, None, 4, 1),
    (21, 22, 8, 9, None, 2, 2),
    (21, 22, 8, 15, 2, 2, 2),
    (0, 8, 4, 15, None, 1, 1),
])
def test_gpu_ceiling_and_starting_cpu_budget(free, total, cores, host, limit, ceiling, initial, monkeypatch):
    gib = 2**30
    monkeypatch.setattr("app.gpu_resources.read_gpu_memory", lambda _: (free * gib, total * gib, 0))
    monkeypatch.setattr("app.gpu_resources.available_cpu_threads", lambda: cores)
    monkeypatch.setattr("app.gpu_resources.available_memory_bytes", lambda: host * gib)
    plan = plan_gpu_inference(Settings(gpu_workers=limit, auto_gpu_threads=True))
    assert plan.settings.inference_workers == ceiling
    assert plan.initial_workers == initial
    assert plan.settings.cpu_threads == min(4, cores // initial)


def test_cuda_memory_query_failure_keeps_single_worker(monkeypatch):
    monkeypatch.setattr("app.gpu_resources.available_cpu_threads", lambda: 4)
    monkeypatch.setattr("app.gpu_resources.available_memory_bytes", lambda: 15 * 2**30)

    def unavailable(device):
        raise RuntimeError("CUDA memory telemetry is unavailable")

    monkeypatch.setattr("app.gpu_resources.read_gpu_memory", unavailable)
    assert plan_gpu_inference(Settings(gpu_workers=None)).settings.inference_workers == 1


def test_deployment_can_lower_the_duration_limit(monkeypatch):
    monkeypatch.setenv("MAX_AUDIO_SECONDS", "10800")
    assert Settings.from_env().max_audio_seconds == 10800


def test_duration_limit_cannot_exceed_six_hours(monkeypatch):
    monkeypatch.setenv("MAX_AUDIO_SECONDS", "21601")
    with pytest.raises(ValueError, match="MAX_AUDIO_SECONDS.*21600"):
        Settings.from_env()


def test_checkpoint_mmap_is_opt_in(monkeypatch):
    monkeypatch.delenv("MODEL_CHECKPOINT_MMAP", raising=False)
    assert not Settings.from_env().model_checkpoint_mmap
    monkeypatch.setenv("MODEL_CHECKPOINT_MMAP", "1")
    assert Settings.from_env().model_checkpoint_mmap
    monkeypatch.setenv("MODEL_CHECKPOINT_MMAP", "0")
    assert not Settings.from_env().model_checkpoint_mmap
    monkeypatch.setenv("MODEL_CHECKPOINT_MMAP", "2")
    with pytest.raises(ValueError, match="MODEL_CHECKPOINT_MMAP"):
        Settings.from_env()
