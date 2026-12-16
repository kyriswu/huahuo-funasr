import os
from pathlib import Path
import re


PROC_SELF = Path("/proc/self")


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return ""


def _mount_path(path: str) -> Path:
    return Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), path))


def _cgroup_paths(controller):
    groups = {}
    for line in _read_text(PROC_SELF / "cgroup").splitlines():
        _, _, membership = line.partition(":")
        controllers, found, group = membership.partition(":")
        if found and group.startswith("/"):
            if not controllers:
                groups["cgroup2"] = Path(group)
            elif controller in controllers.split(","):
                groups["cgroup"] = Path(group)

    for line in _read_text(PROC_SELF / "mountinfo").splitlines():
        mount, _, filesystem = line.partition(" - ")
        fields, fs_fields = mount.split(), filesystem.split()
        if len(fields) < 5 or len(fs_fields) < 3:
            continue
        fs_type, _, options = fs_fields[:3]
        if fs_type not in groups or (fs_type == "cgroup" and controller not in options.split(",")):
            continue
        root, mountpoint = _mount_path(fields[3]), _mount_path(fields[4])
        try:
            relative = groups[fs_type].relative_to(root)
        except ValueError:
            continue
        if ".." in relative.parts:
            continue
        group = mountpoint / relative
        for directory in (group, *group.parents):
            yield directory, fs_type == "cgroup2"
            if directory == mountpoint:
                break


def _cpu_quota(directory: Path, unified: bool) -> float | None:
    if unified:
        values = _read_text(directory / "cpu.max").split()
    else:
        values = [_read_text(directory / name) for name in ("cpu.cfs_quota_us", "cpu.cfs_period_us")]
    try:
        quota, period = map(int, values)
    except ValueError:
        return None
    return quota / period if quota > 0 and period > 0 else None


def cpu_quota_stat() -> tuple[Path, float] | None:
    """Return the tightest visible cgroup and its effective CPU capacity."""
    limits = [
        (_cpu_quota(directory, unified) or float("inf"), directory / "cpu.stat")
        for directory, unified in _cgroup_paths("cpu")
    ]
    if not limits:
        return None
    quota, stat = min(limits, key=lambda item: item[0])
    return stat, min(quota, _cpu_affinity())


def cpu_counters(path: Path) -> tuple[int | None, int | None, float | None] | None:
    counters = dict(line.split() for line in _read_text(path).splitlines() if len(line.split()) == 2)
    try:
        periods, throttled = int(counters["nr_periods"]), int(counters["nr_throttled"])
    except (KeyError, ValueError):
        periods, throttled = None, None
    try:
        usage = int(counters["usage_usec"]) / 1e6 if "usage_usec" in counters else (
            int(_read_text(path.with_name("cpuacct.usage"))) / 1e9
        )
    except ValueError:
        usage = None
    return (periods, throttled, usage) if periods is not None or usage is not None else None


def _cpu_affinity() -> int:
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = os.cpu_count()
    return affinity or 1


def _resource_budget(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    if not raw.isascii() or not raw.isdecimal() or int(raw) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(raw)


def available_cpu_threads() -> int:
    """Bound inference threads by affinity, the cgroup hierarchy and an optional Pod budget."""
    threads = _cpu_affinity()
    pod_budget = _resource_budget("CPU_BUDGET_MILLICORES")
    if pod_budget is not None:
        threads = min(threads, max(1, pod_budget // 1000))

    for directory, unified in _cgroup_paths("cpu"):
        quota = _cpu_quota(directory, unified)
        if quota is not None:
            threads = min(threads, max(1, int(quota)))
    return threads


def available_memory_bytes() -> int | None:
    """Return the smallest visible memory, cgroup limit or Pod budget."""
    available = _resource_budget("MEMORY_BUDGET_BYTES")
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            physical = pages * page_size
            available = physical if available is None else min(available, physical)
    except (AttributeError, OSError, ValueError):
        pass

    for directory, unified in _cgroup_paths("memory"):
        name = "memory.max" if unified else "memory.limit_in_bytes"
        try:
            limit = int(_read_text(directory / name))
        except ValueError:
            continue
        if limit >= 0:
            available = limit if available is None else min(available, limit)
    return available
