"""Live capacity of the training instance, independent of the install report."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from contextlib import suppress
from pathlib import Path

import psutil

CGROUP = Path("/sys/fs/cgroup")


def disk_usage(folders: dict[str, Path]) -> list[dict]:
    """Group actual write destinations by device, following directory symlinks."""
    disks: dict[int | str, dict] = {}
    root_device = Path("/").stat().st_dev
    for role, folder in folders.items():
        try:
            # The model directory may not exist before the first download.
            path = folder.resolve(strict=False)
            while not path.exists() and path.parent != path:
                path = path.parent
            device = path.stat().st_dev
            if device not in disks:
                usage = shutil.disk_usage(path)
                disks[device] = {
                    "roles": [], "system": device == root_device,
                    "free": usage.free, "total": usage.total,
                }
            disks[device]["roles"].append(role)
        except (OSError, RuntimeError):
            disks[role] = {"roles": [role], "system": False, "free": None, "total": None}
    return list(disks.values())


def memory_usage(root: Path = CGROUP) -> dict | None:
    try:
        memory = psutil.virtual_memory()
        total, available = memory.total, memory.available
    except (OSError, psutil.Error):
        return None
    # In a container /proc/meminfo often describes the entire host.
    v2 = (root / "memory.max").is_file()
    directory = root if v2 else root / "memory"
    limit = directory / ("memory.max" if v2 else "memory.limit_in_bytes")
    if limit.is_file():
        try:
            raw = limit.read_text().strip()
            if raw != "max" and 0 < int(raw) < total:
                total = int(raw)
                current = int((directory / ("memory.current" if v2 else "memory.usage_in_bytes")).read_text())
                # Inactive file cache can generally be reclaimed under pressure.
                inactive = 0
                with suppress(OSError, ValueError):
                    stats = dict(line.split() for line in (directory / "memory.stat").read_text().splitlines())
                    inactive = int(stats.get("total_inactive_file", stats.get("inactive_file", 0)))
                available = min(available, max(0, total - max(0, current - inactive)))
        except (OSError, ValueError):
            return None
    return {"total": total, "free": available}


def cpu_capacity(root: Path = CGROUP) -> float | None:
    cores = os.cpu_count()
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        with suppress(OSError):
            cores = len(affinity(0))
    with suppress(OSError, ValueError):
        if (root / "cpu.max").is_file():
            quota, period = map(int, (root / "cpu.max").read_text().split())
        else:
            quota = int((root / "cpu/cpu.cfs_quota_us").read_text())
            period = int((root / "cpu/cpu.cfs_period_us").read_text())
        if quota > 0 and period > 0:
            return min(cores, quota / period) if cores else quota / period
    return cores


class GpuMonitor:
    """Share a short-lived first-GPU sample across concurrent UI polls."""

    def __init__(self):
        self.lock = threading.Lock()
        self.until = 0.0
        self.sample: dict | None = None

    def read(self) -> dict | None:
        with self.lock:
            if time.monotonic() < self.until:
                return self.sample
            try:
                line = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,utilization.gpu",
                     "--format=csv,noheader,nounits"],
                    text=True, timeout=1.5, stderr=subprocess.DEVNULL,
                ).splitlines()[0]
                name, total, free, load = (field.strip() for field in line.rsplit(",", 3))
                self.sample = {
                    "name": name, "total": int(total) * 1024**2,
                    "free": int(free) * 1024**2 if free.isdigit() else None,
                    "load": int(load) if load.isdigit() else None,
                }
            except (OSError, IndexError, ValueError, subprocess.SubprocessError):
                self.sample = None
            self.until = time.monotonic() + 1.5
            return self.sample
