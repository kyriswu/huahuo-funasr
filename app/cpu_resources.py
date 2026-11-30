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


def _cpu_cgroup_mounts():
    groups = {}
    for line in _read_text(PROC_SELF / "cgroup").splitlines():
        _, _, membership = line.partition(":")
        controllers, found, group = membership.partition(":")
        if found and group.startswith("/"):
            if not controllers:
                groups["cgroup2"] = Path(group)
            elif "cpu" in controllers.split(","):
                groups["cgroup"] = Path(group)

    for line in _read_text(PROC_SELF / "mountinfo").splitlines():
        mount, _, filesystem = line.partition(" - ")
        fields, fs_fields = mount.split(), filesystem.split()
        if len(fields) < 5 or len(fs_fields) < 3:
            continue
        fs_type, _, options = fs_fields[:3]
        if fs_type not in groups or (fs_type == "cgroup" and "cpu" not in options.split(",")):
            continue
        root, mountpoint = _mount_path(fields[3]), _mount_path(fields[4])
        try:
            relative = groups[fs_type].relative_to(root)
        except ValueError:
            continue
        if ".." not in relative.parts:
            yield mountpoint / relative, mountpoint, fs_type == "cgroup2"


def available_cpu_threads() -> int:
    """Bound inference threads by CPU affinity and the visible cgroup hierarchy."""
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = os.cpu_count()
    threads = affinity or 1

    for group, mountpoint, unified in _cpu_cgroup_mounts():
        for directory in (group, *group.parents):
            if unified:
                values = _read_text(directory / "cpu.max").split()
            else:
                values = [_read_text(directory / name) for name in ("cpu.cfs_quota_us", "cpu.cfs_period_us")]
            try:
                quota, period = map(int, values)
            except ValueError:
                pass  # Missing, malformed or unlimited quota.
            else:
                if quota > 0 and period > 0:
                    threads = min(threads, max(1, quota // period))
            if directory == mountpoint:
                break
    return threads
