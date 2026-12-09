"""A model larger than RAM on Apple M4 (requirements A6): throughput should be limited by the disk, not thrashing.

Builds (once, then reuses) a TYLE model of SME2 Q4_0 layers, 16384 x 4096 each (36 MiB packed), one per
exec_order_index, sized at least 1.5x the machine's RAM by default. tyle.write streams tensors to disk, so writing
it needs no more memory than one layer. A token is one pass over every layer with one SME2 GEMV each: dense
decode reads every weight once per token, so the upper bound is disk bandwidth / model bytes.

Each mode runs in a fresh process on an evicted file (msync MS_INVALIDATE, checked with mincore) for TOKENS tokens:

    mmap      plain mmap, weights read by page faults
    prefetch  tyle.Prefetcher with F_RDADVISE, W = 16, no release
    release   tyle.Prefetcher with F_RDADVISE, W = 16, and release_behind: finished layers are dropped from the
              page cache with msync(MS_INVALIDATE)

Reported per mode: tok/s and its fraction of the disk bound (cold sequential read speed of the file, measured
first), major page faults per token (getrusage), the file's resident fraction after each token (mincore), and the
growth of system swap (sysctl vm.swapusage), which shows whether other memory was pushed out.

Acceptance (A6, judged only when the model is at least 1.5x RAM): the release mode reaches at least 75% of the
disk bound with less than 1 GiB of swap growth. Exits 1 otherwise.

This writes a large file (by default about 1.5x RAM) to build/large_model/ and pushes the system into memory
pressure while it runs. Use --size-gib for another size, and --quick (2 GiB, 1 token) to check the mechanics.

Usage (from the repo root, after `pip install -e .`):
    python tools/bench_larger_than_ram.py [--size-gib N] [--tokens T] [--quick]
Needs an SME2 CPU and the KleidiAI source (see tools/run_kleidiai_kernels.py).
"""

import argparse
import dataclasses
import json
import math
import os
import re
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import bench_prefetch as bp  # noqa: E402  (disk description)
import check_zero_repack as zr  # noqa: E402  (RUsageInfoV0)
import run_kleidiai_kernels as kernels  # noqa: E402

WORK = ROOT / "build" / "large_model"
N, K = 16384, 4096
WINDOW = 16
MODES = ("mmap", "prefetch", "release")
BOUND_FRACTION = 0.75
SWAP_LIMIT = 1 << 30


def ram_bytes() -> int:
    return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True,
                              stdin=subprocess.DEVNULL).stdout)


def swap_used() -> int:
    """Bytes of swap in use, from sysctl vm.swapusage ("total = ... used = 123.45M ...")."""
    text = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True,
                          stdin=subprocess.DEVNULL).stdout
    m = re.search(r"used = ([0-9.]+)([KMG])", text)
    if not m:
        raise ValueError(f"cannot parse vm.swapusage: {text!r}")
    return int(float(m[1]) * {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}[m[2]])


def gib(n: float) -> str:
    return f"{n / (1 << 30):.1f} GiB"


import ctypes  # noqa: E402


class RUsageInfoV2(ctypes.Structure):
    """struct rusage_info_v2 from <sys/resource.h>: v0, then the v1 child counters, then disk I/O bytes."""

    _fields_ = zr.RUsageInfoV0._fields_ + [
        (name, ctypes.c_uint64) for name in (
            "ri_child_user_time", "ri_child_system_time", "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups",
            "ri_child_pageins", "ri_child_elapsed_abstime", "ri_diskio_bytesread", "ri_diskio_byteswritten",
        )
    ]


def disk_bytes_read() -> int:
    """Bytes this process has read from storage (rusage_info_v2 ri_diskio_bytesread); page-cache hits are free.

    macOS counts a page fault on a file page as ru_majflt and as ri_pageins even when the page is already cached,
    so faults cannot tell streaming from thrashing. Bytes read from disk per token can: a clean pass reads each
    weight once, a thrashing one reads some of them again.
    """
    info = RUsageInfoV2()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    if libproc.proc_pid_rusage(os.getpid(), 2, ctypes.byref(info)) != 0:  # 2 = RUSAGE_INFO_V2
        raise OSError(ctypes.get_errno(), "proc_pid_rusage(RUSAGE_INFO_V2) failed")
    return int(info.ri_diskio_bytesread)


# ---- one mode, in a fresh process -----------------------------------------------------------------------

def child(mode: str, model: Path, tokens: int) -> int:
    import tyle

    lib = kernels.build_library(kernels.kleidiai_source())
    x = np.load(WORK / "x.npy")
    y = np.zeros(N, dtype=np.float32)
    tyle.evict_page_cache(str(model))
    result = {"mode": mode, "resident_before": tyle.resident_fraction(str(model)), "tokens": []}
    swap_before = swap_used()
    tf = tyle.load(str(model))
    steps = tyle.exec_order_steps(tf)
    layers = [tf.tensor(s.tensors[0]).data.ctypes.data for s in steps]
    for _ in range(tokens):
        faults_before = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
        read_before = disk_bytes_read()
        start = time.perf_counter()
        prefetcher = None
        if mode != "mmap":
            prefetcher = tyle.Prefetcher(tf, window=WINDOW, release_behind=(mode == "release")).__enter__()
        try:
            for i, ptr in enumerate(layers):
                if prefetcher is not None:
                    prefetcher.begin(i)
                if lib.tyle_gemv_q4_0_sme2(ptr, N, K, x.ctypes.data, y.ctypes.data) != 0:
                    raise SystemExit("kernel failed to allocate its activation buffer")
        finally:
            if prefetcher is not None:
                prefetcher.close()
        seconds = time.perf_counter() - start
        result["tokens"].append({
            "seconds": seconds,
            "major_faults": resource.getrusage(resource.RUSAGE_SELF).ru_majflt - faults_before,
            "disk_read": disk_bytes_read() - read_before,
            "resident_after": tyle.resident_fraction(str(model)),
            "released_bytes": prefetcher.released_bytes if prefetcher is not None else 0,
        })
    result["swap_growth"] = swap_used() - swap_before
    result["checksum"] = float(np.float64(y).sum())
    print(json.dumps(result))
    return 0


# ---- driver ----------------------------------------------------------------------------------------------

def build_model(tyle, size: int, svl: int) -> Path:
    """Write the model (or reuse it if a model with the same parameters exists). Returns its path."""
    WORK.mkdir(parents=True, exist_ok=True)
    layer_bytes = N * (K // 32) * 18
    layers = max(1, math.ceil(size / layer_bytes))
    path = WORK / f"model_{layers}x{N}x{K}.tyle"
    spec = {"layers": layers, "n": N, "k": K, "svl": svl}
    spec_path = path.with_suffix(".json")
    rng = np.random.default_rng(11)
    x_path = WORK / "x.npy"
    if not x_path.exists():
        np.save(x_path, rng.standard_normal(K).astype(np.float32))
    if path.exists() and spec_path.exists() and json.loads(spec_path.read_text()) == spec:
        return path
    template = tyle.make_q4_0_kleidiai_sme2_tensor("blk.0", kernels.random_q4_0(rng, N, K), N, K, svl)
    tensors = [dataclasses.replace(template, name=f"blk.{i}", exec_order_index=i, extras=dict(template.extras))
               for i in range(layers)]
    md = {
        "tyle.arch": "test", "tyle.name": "larger-than-ram", "tyle.context_length": tyle.Typed(tyle.constants.VT_U32, 1),
        "tyle.embedding_length": tyle.Typed(tyle.constants.VT_U32, K),
        "tyle.block_count": tyle.Typed(tyle.constants.VT_U32, layers),
        "tyle.head_count": tyle.Typed(tyle.constants.VT_U32, 1), "tyle.head_count_kv": tyle.Typed(tyle.constants.VT_U32, 1),
        "tyle.target_isa": ["sme2"], "tyle.tokenizer.model": "none", "tyle.tokenizer.tokens": ["a"],
    }
    if spec_path.exists():
        spec_path.unlink()
    tyle.write(tyle.TyleFile(metadata=md, tensors=tensors, flags=tyle.constants.FLAG_EXEC_ORDER), str(path))
    spec_path.write_text(json.dumps(spec))
    return path


def cold_read_speed(tyle, path: Path, sample: int = 8 << 30) -> float:
    """GB/s of a cold sequential read of the first `sample` bytes of the file."""
    tyle.evict_page_cache(str(path))
    start, total = time.perf_counter(), 0
    with open(path, "rb", buffering=0) as f:
        while total < sample:
            chunk = f.read(16 << 20)
            if not chunk:
                break
            total += len(chunk)
    seconds = time.perf_counter() - start
    tyle.evict_page_cache(str(path))
    return total / seconds / 1e9


def main() -> int:
    if len(sys.argv) == 5 and sys.argv[1] == "--child":
        return child(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size-gib", type=float, help="model size (default: 1.5x RAM, rounded up)")
    parser.add_argument("--tokens", type=int, default=2)
    parser.add_argument("--quick", action="store_true", help="2 GiB, 1 token: mechanics only")
    args = parser.parse_args()
    if not kernels.has_sme2():
        print("skip: this CPU has no SME2")
        return 0
    import tyle

    ram = ram_bytes()
    size = int((2 if args.quick else args.size_gib or math.ceil(1.5 * ram / (1 << 30))) * (1 << 30))
    tokens = 1 if args.quick else args.tokens
    lib = kernels.build_library(kernels.kleidiai_source())
    svl = int(lib.tyle_svl_bytes()) * 8
    start = time.perf_counter()
    model = build_model(tyle, size, svl)
    model_bytes = model.stat().st_size
    print(f"model  {gib(model_bytes)} ({model_bytes / ram:.2f}x RAM of {gib(ram)}), "
          f"{model_bytes // (N * (K // 32) * 18)} SME2 Q4_0 layers of {N}x{K}, ready in {time.perf_counter() - start:.0f} s")
    speed = cold_read_speed(tyle, model)
    bound = speed * 1e9 / model_bytes
    print(f"disk   {bp.disk_description(model)}, cold sequential read {speed:.1f} GB/s -> bound {bound:.3f} tok/s")

    results, failures = {}, 0
    for mode in MODES:
        out = subprocess.run([sys.executable, __file__, "--child", mode, str(model), str(tokens)], capture_output=True,
                             text=True, check=True, cwd=ROOT, stdin=subprocess.DEVNULL)
        results[mode] = json.loads(out.stdout.strip().splitlines()[-1])
        if results[mode]["resident_before"] >= 0.01:
            print(f"FAIL {mode}: run was not cold ({results[mode]['resident_before']:.1%} resident)")
            failures += 1
    if len({r["checksum"] for r in results.values()}) != 1:
        print("FAIL outputs differ between modes")
        failures += 1

    print(f"{'mode':9s} {'tok/s':>7s} {'of bound':>8s} {'s/token':>8s} {'disk read/token':>15s} "
          f"{'faults/token':>12s} {'resident after':>14s} {'swap growth':>11s}")
    for mode, r in results.items():
        per_token = statistics.median(t["seconds"] for t in r["tokens"])
        amplification = statistics.median(t["disk_read"] for t in r["tokens"]) / model_bytes
        faults = statistics.median(t["major_faults"] for t in r["tokens"])
        resident = max(t["resident_after"] for t in r["tokens"])
        r["tok_s"], r["read_amplification"] = 1 / per_token, amplification
        print(f"{mode:9s} {r['tok_s']:7.3f} {r['tok_s'] / bound:7.0%} {per_token:8.2f} {amplification:14.2f}x "
              f"{faults:12.0f} {resident:13.1%} {gib(r['swap_growth']):>11s}")
    print("       disk read/token: bytes read from storage per token / model bytes (ri_diskio_bytesread; 1.00x = "
          "each weight read once, more = thrashing); faults: macOS ru_majflt, which counts every first touch of a "
          "file page, cached or not")

    larger = model_bytes >= 1.5 * ram
    rel = results["release"]
    ok = rel["tok_s"] >= BOUND_FRACTION * bound and rel["swap_growth"] < SWAP_LIMIT
    if larger:
        print(f"{'ok  ' if ok else 'FAIL'} release mode: {rel['tok_s']:.3f} tok/s = {rel['tok_s'] / bound:.0%} of the "
              f"disk bound (need {BOUND_FRACTION:.0%}), swap growth {gib(rel['swap_growth'])} (need < {gib(SWAP_LIMIT)})")
        failures += not ok
    else:
        print(f"info   model is {model_bytes / ram:.2f}x RAM, below 1.5x: acceptance not judged "
              f"(release mode {rel['tok_s'] / bound:.0%} of the disk bound)")
    print("ALL PASS" if not failures else f"{failures} FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
