"""Hardware stability monitoring: swap usage, CPU temperature, throttling.

On a Raspberry Pi this uses ``vcgencmd`` like the original study. Elsewhere it
falls back to ``/proc/meminfo`` and ``/sys/class/thermal`` where available, and
reports ``None`` for anything it cannot read.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def swap_used_mb() -> float | None:
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            info[key] = int(value.strip().split()[0])  # kB
        return (info["SwapTotal"] - info["SwapFree"]) / 1024.0
    except (OSError, KeyError, ValueError):
        return None


def cpu_temp_c() -> float | None:
    if shutil.which("vcgencmd"):
        try:
            out = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True, timeout=2).stdout
            return float(out.strip().split("=")[1].rstrip("'C"))
        except (subprocess.SubprocessError, IndexError, ValueError):
            pass
    zone = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        return int(zone.read_text().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def throttled() -> bool | None:
    """True if the Pi firmware reports any under-voltage or throttling event."""
    if not shutil.which("vcgencmd"):
        return None
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        return int(out.strip().split("=")[1], 16) != 0
    except (subprocess.SubprocessError, IndexError, ValueError):
        return None
