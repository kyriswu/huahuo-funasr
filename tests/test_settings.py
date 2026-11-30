import os

import pytest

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
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(32)), raising=False)
    return proc, mount


@pytest.mark.parametrize(("quota", "threads"), [(400000, 4), (800000, 8), (1600000, 16), (250000, 2), (50000, 1)])
def test_cpu_threads_follow_pod_quota(cpu_cgroup_files, quota, threads):
    proc, mount = cpu_cgroup_files
    (proc / "cgroup").write_text("0::/\n")
    (proc / "mountinfo").write_text(f"31 22 0:28 / {mount} ro - cgroup2 cgroup rw\n")
    (mount / "cpu.max").write_text(f"{quota} 100000\n")
    assert Settings.from_env().cpu_threads == threads


def test_cpu_threads_use_tighter_ancestor_quota_or_affinity(cpu_cgroup_files, monkeypatch):
    proc, mount = cpu_cgroup_files
    (proc / "cgroup").write_text("0::/kubepods/pod1/container1\n")
    (proc / "mountinfo").write_text(f"31 22 0:28 /kubepods {mount} ro - cgroup2 cgroup rw\n")
    child = mount / "pod1" / "container1"
    child.mkdir(parents=True)
    (child / "cpu.max").write_text("1600000 100000\n")
    (child.parent / "cpu.max").write_text("800000 100000\n")
    monkeypatch.setenv("CPU_THREADS", "auto")
    assert Settings.from_env().cpu_threads == 8
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {0, 2, 4, 6})
    assert Settings.from_env().cpu_threads == 4


def test_cpu_threads_read_v1_cpu_controller(cpu_cgroup_files):
    proc, mount = cpu_cgroup_files
    (proc / "cgroup").write_text("3:cpu,cpuacct:/kubepods/pod1\n")
    (proc / "mountinfo").write_text(f"31 22 0:28 /kubepods {mount} ro - cgroup cgroup rw,cpu,cpuacct\n")
    group = mount / "pod1"
    group.mkdir()
    (group / "cpu.cfs_quota_us").write_text("800000\n")
    (group / "cpu.cfs_period_us").write_text("100000\n")
    assert Settings.from_env().cpu_threads == 8


def test_unlimited_or_missing_cgroup_uses_visible_cpus(cpu_cgroup_files, monkeypatch):
    proc, mount = cpu_cgroup_files
    (proc / "cgroup").write_text("0::/\n")
    (proc / "mountinfo").write_text(f"31 22 0:28 / {mount} ro - cgroup2 cgroup rw\n")
    (mount / "cpu.max").write_text("max 100000\n")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: {1, 2, 3, 4, 5, 6})
    assert Settings.from_env().cpu_threads == 6
    (proc / "cgroup").unlink()
    monkeypatch.delattr(os, "sched_getaffinity")
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    assert Settings.from_env().cpu_threads == 12


def test_cpu_threads_preserve_explicit_override_and_gpu_default(cpu_cgroup_files, monkeypatch):
    monkeypatch.setenv("CPU_THREADS", "3")
    assert Settings.from_env().cpu_threads == 3
    monkeypatch.delenv("CPU_THREADS")
    monkeypatch.setenv("DEVICE", "cuda:0")
    assert Settings.from_env().cpu_threads == 4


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
        assert settings.max_task_audio_mb >= settings.max_upload_mb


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
