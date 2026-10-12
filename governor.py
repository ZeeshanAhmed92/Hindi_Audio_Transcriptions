"""Adaptive concurrency control for the transcription pool.

Answers one question on a 5-second tick: how many slots should be in flight
right now? Baseline is a target fraction of the worker pool; live resource
pressure can pull it down, and sustained calm lets it climb back.

An important limitation, stated plainly because it shapes everything here:
throttling in-flight work does NOT free VRAM. Each pool worker loads its model
on first use and holds it for the life of the process (app._ensure_model only
unloads on a language change), so VRAM is a function of the worker COUNT and
is fixed once every worker has run once. The real VRAM control is therefore
plan_workers(), applied at startup. The runtime VRAM check here is a circuit
breaker for the unexpected — another process taking the GPU, a fragmentation
spike — not the primary defence.

TARGET_UTIL now defaults to 1.0 — every worker in the pool is kept busy. The
earlier 0.80 held one worker of a four-worker pool in reserve as a shock
absorber: a worker switching language is out of service while it loads a 523 MB
checkpoint, and a slot retried after an OOM needs somewhere to run. That
reserve was measured to cost real wall-clock (a 55-slot job packed only 2.86
workers deep against a base target of 3), and an idle worker holds its ~2 GB of
VRAM anyway, so it was never free. Running at 1.0 gives up the absorber, not
the safety net: the circuit breakers below still shrink the target the moment
VRAM, RAM, load or disk crosses a floor. Language switches and OOM retries now
queue behind a busy worker instead of finding an idle one.
"""
import os
import threading
import time

import sysinfo

TICK_SEC = float(os.environ.get("ASR_GOVERNOR_TICK", "5"))
TARGET_UTIL = float(os.environ.get("ASR_TARGET_UTIL", "1.0"))

# Circuit-breaker floors. Crossing one shrinks the target immediately.
# The VRAM floor has to cover the activation memory a newly admitted slot will
# demand, not just a token margin — several concurrent batch-4 decodes want
# well over a gigabyte between them, so tripping at a few hundred MiB would
# fire only after an OOM had already happened.
VRAM_FLOOR_MIB = int(os.environ.get("ASR_VRAM_FLOOR_MIB", "1536"))
RAM_FLOOR_MIB = int(os.environ.get("ASR_RAM_FLOOR_MIB", "8192"))
DISK_FLOOR_GIB = float(os.environ.get("ASR_DISK_FLOOR_GIB", "20"))
LOAD_CEIL = float(os.environ.get("ASR_LOAD_CEIL", "0.85"))
LOAD_FLOOR = float(os.environ.get("ASR_LOAD_FLOOR", "0.60"))

# Shrink on the first bad tick, grow only after this many consecutive clean
# ones. Asymmetric on purpose: backing off late risks an OOM, growing early
# risks oscillation.
GROW_TICKS = int(os.environ.get("ASR_GROW_TICKS", "3"))

# VRAM budgeting for plan_workers().
WORKER_VRAM_MIB = int(os.environ.get("ASR_WORKER_VRAM_MIB", "2048"))
BATCH_VRAM_MIB = int(os.environ.get("ASR_BATCH_VRAM_MIB", "128"))
VRAM_RESERVE_MIB = int(os.environ.get("ASR_VRAM_RESERVE_MIB", "1536"))

_lock = threading.Lock()
_state = {
    "ceiling": 1,        # the most we'd ever run (from the worker count)
    "target": 1,         # what we're willing to run right now
    "clean_ticks": 0,
    "reasons": [],       # why the target is below the ceiling
    "spool_dir": None,
    "last": {},          # latest resource snapshot
}


def plan_workers(requested, batch_size=1):
    """How many pool workers actually fit in VRAM.

    This is the only control that genuinely bounds VRAM, since every worker
    keeps its own copy of the model resident. Returns (workers, explanation).
    """
    per_worker = WORKER_VRAM_MIB + batch_size * BATCH_VRAM_MIB
    # FREE, not total. The card is never empty when this runs: english_asr,
    # translate and translit are all started before the dashboard and were
    # holding 5.4 GB of the 12 GB when this was measured (2026-09-19). Sizing
    # the pool against `total` planned 4 workers into room for 3, and the
    # damage was not only the ASR OOMs in the ingest log — the last ~2 GB is
    # what /romanize needs to load its indic->en checkpoint lazily, and with
    # the card full it answered "engine unavailable: CUDA out of memory".
    # _variant_bands then takes its "transliteration service down — not
    # ranked" path and bands EVERY spelling BAND_EXACT, so a full GPU quietly
    # turns banding off across the whole product and the Exact tab stops
    # meaning anything.
    #
    # sysinfo.gpu_memory() has always returned (free, total) — the free half
    # was read and thrown away here.
    free, total = sysinfo.gpu_memory()
    if not total:
        return requested, ("no GPU detected; leaving workers at "
                           f"{requested} (CPU inference)")
    have = min(free if free is not None else total, total)
    usable = max(0, have - VRAM_RESERVE_MIB)
    fits = max(1, usable // per_worker)
    workers = max(1, min(requested, fits))
    why = (f"{have} MiB free of {total} - {VRAM_RESERVE_MIB} reserve = "
           f"{usable} usable; ~{per_worker} MiB per worker at batch "
           f"{batch_size} -> room for {fits}; requested {requested} -> "
           f"using {workers}")
    return workers, why


def configure(num_workers, spool_dir=None, gpu_in_pool=True):
    """Set the ceiling from the pool size actually created.

    gpu_in_pool=False when the workers hold no model (ASR_ENGINE=indic: every
    decode runs in the :5007/:5006 services). The VRAM floor is then switched
    off, because the in-flight count no longer moves VRAM: Indic requests queue
    on the service's _infer_lock. That holds only while an English decode never
    overlaps an Indic one — English grows 2570 -> 3352 MiB for its whole decode,
    and together with an Indic peak (5930) plus translate/translit (2972) that
    is ~12.4 GB on a 12 GB card. Free VRAM drops to ~700 MiB at every Indic
    peak on its own (measured 2026-10-06), so leaving the floor on pinned the
    target at 1. With two cards (INDIC_ASR_GPU != ENGLISH_ASR_GPU) the two do
    overlap — ingest runs the lanes side by side — and the floor stays off:
    the service cards' VRAM is fixed by their batch/concurrency settings, not
    by how many slots are in flight."""
    with _lock:
        _state["ceiling"] = max(1, int(num_workers))
        _state["target"] = _base_target(_state["ceiling"])
        _state["spool_dir"] = spool_dir
        _state["gpu_in_pool"] = gpu_in_pool
    return _state["target"]


def _base_target(ceiling):
    return max(1, round(ceiling * TARGET_UTIL))


def _evaluate():
    """One tick: read the machine, decide the new target."""
    snap = sysinfo.snapshot(_state["spool_dir"])
    reasons = []

    gpu_free = snap.get("gpu_free_mib")
    if (_state.get("gpu_in_pool", True) and gpu_free is not None
            and gpu_free < VRAM_FLOOR_MIB):
        reasons.append(f"gpu_free {gpu_free}MiB < {VRAM_FLOOR_MIB}")

    ram = snap.get("mem_available_mib")
    if ram is not None and ram < RAM_FLOOR_MIB:
        reasons.append(f"ram_available {ram}MiB < {RAM_FLOOR_MIB}")

    load = snap.get("load_ratio")
    if load is not None and load > LOAD_CEIL:
        reasons.append(f"load {load} > {LOAD_CEIL}")

    disk = snap.get("disk_free_gib")
    if disk is not None and disk < DISK_FLOOR_GIB:
        reasons.append(f"disk_free {disk}GiB < {DISK_FLOOR_GIB}")

    with _lock:
        ceiling = _state["ceiling"]
        base = _base_target(ceiling)
        target = _state["target"]

        if reasons:
            target = max(1, target - 1)
            _state["clean_ticks"] = 0
        else:
            calm = load is None or load < LOAD_FLOOR
            if target < base and calm:
                _state["clean_ticks"] += 1
                if _state["clean_ticks"] >= GROW_TICKS:
                    target += 1
                    _state["clean_ticks"] = 0
            else:
                _state["clean_ticks"] = 0

        _state["target"] = max(1, min(target, base))
        _state["reasons"] = reasons
        _state["last"] = snap
        return _state["target"], reasons


def target_inflight() -> int:
    with _lock:
        return _state["target"]


def status() -> dict:
    with _lock:
        return {
            "target": _state["target"],
            "ceiling": _state["ceiling"],
            "base_target": _base_target(_state["ceiling"]),
            "target_util": TARGET_UTIL,
            "throttle_reasons": list(_state["reasons"]),
            "resources": dict(_state["last"]),
        }


def _loop(log):
    prev = target_inflight()
    while True:
        try:
            target, reasons = _evaluate()
            if target != prev:
                if reasons:
                    log(f"governor: target {prev} -> {target} ({'; '.join(reasons)})")
                else:
                    log(f"governor: target {prev} -> {target} (resources recovered)")
                prev = target
        except Exception as e:
            log(f"governor tick failed: {e}")
        time.sleep(TICK_SEC)


def start(num_workers, spool_dir=None, log=print, gpu_in_pool=True):
    target = configure(num_workers, spool_dir, gpu_in_pool)
    threading.Thread(target=_loop, args=(log,), daemon=True,
                     name="asr-governor").start()
    vram = f"{VRAM_FLOOR_MIB}MiB" if gpu_in_pool else "off (workers hold no model)"
    log(f"governor: {num_workers} workers, target {target} "
         f"({TARGET_UTIL:.0%} util), floors: vram {vram} "
         f"ram {RAM_FLOOR_MIB}MiB load {LOAD_CEIL} disk {DISK_FLOOR_GIB}GiB")
    return target
