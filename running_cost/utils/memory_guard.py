"""Cooperative memory checks for experiments, without importing PyTorch."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import time

from running_cost.utils.data import artifact_path


def linux_memory_limits(total, available, cgroup_root='/sys/fs/cgroup'):
    """Account for common cgroup v2/v1 container limits as well as host RAM."""
    root = Path(cgroup_root)
    for limit_file, usage_file, stat_file, prefix in (
            ('memory.max', 'memory.current', 'memory.stat', ''),
            ('memory/memory.limit_in_bytes', 'memory/memory.usage_in_bytes', 'memory/memory.stat', 'total_')):
        try:
            limit = (root / limit_file).read_text().strip()
            if limit == 'max':
                continue
            limit = int(limit)
            usage = int((root / usage_file).read_text().strip())
        except (FileNotFoundError, PermissionError, ValueError):
            continue
        if 0 < limit <= total:
            # Clean inactive file cache can be reclaimed after large archive writes.
            # Counting all cache as unavailable can pause a healthy Pod indefinitely.
            try:
                stats = dict(line.split() for line in (root / stat_file).read_text().splitlines())
                reclaimable = max(0, int(stats.get(prefix + 'inactive_file', 0))
                                 - int(stats.get(prefix + 'file_dirty', stats.get(prefix + 'dirty', 0)))
                                 - int(stats.get(prefix + 'file_writeback', stats.get(prefix + 'writeback', 0))))
            except (OSError, ValueError):
                reclaimable = 0
            reclaimable = min(max(0, usage), reclaimable)
            available = min(available, max(0, limit - usage + reclaimable))
            total = limit
    return total, available


def linux_memory_headroom(total, available, cgroup_root='/sys/fs/cgroup'):
    total, available = linux_memory_limits(total, available, cgroup_root)
    return 100 * available / total


def memory_capacity_mib():
    """Host RAM, capped by a container's memory limit when one is present."""
    if platform.system() == 'Darwin':
        result = subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True,
                                text=True, check=True, timeout=5)
        total = int(result.stdout)
    elif platform.system() == 'Linux':
        with open('/proc/meminfo') as file:
            fields = {line.split(':')[0]: int(line.split()[1]) for line in file}
        total, _ = linux_memory_limits(fields['MemTotal'] * 1024, fields['MemAvailable'] * 1024)
    else:
        raise RuntimeError('Memory capacity detection supports macOS and Linux')
    return total / 1024**2


def memory_snapshot():
    system = platform.system()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak /= 1024**2 if system == 'Darwin' else 1024
    if system == 'Darwin':
        result = subprocess.run(['memory_pressure', '-Q'], capture_output=True,
                                text=True, check=True, timeout=5)
        match = re.search(r'System-wide memory free percentage:\s*(\d+)%', result.stdout)
        if match is None:
            raise RuntimeError('Cannot read system memory headroom')
        free_percent = float(match.group(1))
    elif system == 'Linux':
        with open('/proc/meminfo') as file:
            fields = {line.split(':')[0]: int(line.split()[1]) for line in file}
        free_percent = linux_memory_headroom(fields['MemTotal'] * 1024,
                                             fields['MemAvailable'] * 1024)
    else:
        raise RuntimeError('Local memory guard supports macOS and Linux')
    return {'peak_process_rss_mib': peak, 'system_memory_free_percent': free_percent}


class MemoryGuard:
    """Pause at work boundaries under pressure; abort if peak RSS exceeds the limit.

    This is a sampled safeguard, not an operating-system allocation limit.
    Bounded data loading prevents large allocations between checks.
    """
    def __init__(self, log_path, max_rss_mib=1536., min_free_percent=20.,
                 resume_free_percent=25., interval=10., max_pause_seconds=1800.):
        if (max_rss_mib <= 0 or not 0 <= min_free_percent < resume_free_percent <= 100
                or interval < 0 or max_pause_seconds <= 0):
            raise ValueError('Invalid memory guard limits')
        self.log_path = artifact_path(log_path, write=True)
        self.max_rss_mib = max_rss_mib
        self.min_free_percent = min_free_percent
        self.resume_free_percent = resume_free_percent
        self.interval = interval
        self.max_pause_seconds = max_pause_seconds
        self.last_check = -float('inf')

    def check(self, stage, force=False):
        if not force and time.monotonic() - self.last_check < self.interval:
            return
        paused_at = None
        while True:
            snapshot = memory_snapshot()
            self.last_check = time.monotonic()
            over_limit = snapshot['peak_process_rss_mib'] >= self.max_rss_mib
            threshold = self.resume_free_percent if paused_at is not None else self.min_free_percent
            pressured = snapshot['system_memory_free_percent'] < threshold
            event = 'abort' if over_limit else ('pause' if pressured else 'ok')
            record = dict(snapshot, time=datetime.now(timezone.utc).isoformat(),
                          pid=os.getpid(), stage=stage, event=event)
            with self.log_path.open('a') as file:
                file.write(json.dumps(record) + '\n')
            if over_limit:
                raise MemoryError(f'Local memory limit reached: {snapshot}; completed artifacts are retained')
            if not pressured:
                if paused_at is not None:
                    print(f'Memory headroom recovered; resuming {stage}', flush=True)
                return snapshot
            if paused_at is None:
                paused_at = time.monotonic()
                print(f'Pausing {stage}: memory headroom {snapshot["system_memory_free_percent"]:.0f}%; '
                      f'resume at {self.resume_free_percent:.0f}%', flush=True)
            if time.monotonic() - paused_at >= self.max_pause_seconds:
                raise RuntimeError('Memory pressure persisted for 30 minutes; stopped without deleting completed work')
            time.sleep(5)
