"""Machine resource probes shared by the queue stats endpoint and the governor.

GPU memory is read via `nvidia-smi`, deliberately NOT via
torch.cuda.mem_get_info(): the latter initialises a CUDA context in whatever
process calls it, and the Flask parent has none. That context costs ~300 MiB
of the very VRAM we are trying to protect. nvidia-smi costs ~45 ms and nothing
resident, so results are cached briefly for pollers.
"""
import os
import shutil
import subprocess
import threading
import time

_CACHE_TTL = float(os.environ.get("SYSINFO_CACHE_TTL", "2.0"))
_gpu_cache = {"t": 0.0, "val": None}
_gpu_lock = threading.Lock()


def gpu_memory():
    """(free_mib, total_mib) or (None, None) when there's no usable GPU."""
    with _gpu_lock:
        now = time.time()
        if _gpu_cache["val"] is not None and now - _gpu_cache["t"] < _CACHE_TTL:
            return _gpu_cache["val"]
        val = (None, None)
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=True).stdout
            # One line per card. Only the first is read: since 2026-10-11 the
            # second card holds the Indic ASR alone (INDIC_ASR_GPU), whose VRAM
            # is set by its batch/concurrency, not by the pool — and under
            # ASR_ENGINE=indic the governor's VRAM floor is off anyway.
            free, total = out.strip().splitlines()[0].split(",")
            val = (int(free), int(total))
        except Exception:
            pass
        _gpu_cache.update(t=now, val=val)
        return val


def mem_available_mib():
    """MemAvailable from /proc/meminfo — what can actually be handed out
    without swapping, unlike MemFree."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return None


def load_ratio():
    """1-minute load average divided by core count; 1.0 means fully committed."""
    try:
        return round(os.getloadavg()[0] / (os.cpu_count() or 1), 3)
    except Exception:
        return None


def disk_free_gib(path):
    try:
        return round(shutil.disk_usage(path).free / (1 << 30), 2)
    except Exception:
        return None


def snapshot(spool_dir=None):
    """Everything the stats endpoint and the governor need, in one call."""
    free_mib, total_mib = gpu_memory()
    return {
        "gpu_free_mib":  free_mib,
        "gpu_total_mib": total_mib,
        "mem_available_mib": mem_available_mib(),
        "load_ratio":    load_ratio(),
        "cpu_count":     os.cpu_count(),
        "disk_free_gib": disk_free_gib(spool_dir) if spool_dir else None,
    }
