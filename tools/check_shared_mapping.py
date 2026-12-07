"""Cross-process sharing check on Apple M4 (requirements A5): N processes on one TYLE file hold one weight copy.

Uses the 35 MiB SME2 model of tools/check_zero_repack.py (Q4_0, Q8_0, Q6_K and Q4_K tensors, K = 4096). For
N = 1, 2 and 4, N processes run at the same time. Each one loads the weights, runs one SME2 GEMV per tensor, then
waits until all N are ready and measures itself while the others are still alive:

    tyle    tyle.load maps model.tyle read-only and shared; the kernels read the mapping directly.
    repack  the llama.cpp way: map the raw ggml blocks and repack them into private buffers (CPU_REPACK).

macOS has no PSS, so the check reads each mapping with proc_pidinfo(PROC_PIDREGIONINFO):

    VM object id         the kernel object behind the mapping; the same id in every process means the same pages
    private resident     pages only this process holds (a private copy-on-write copy would show here)
    shared resident      resident pages of the shared object

and defines a PSS equivalent for the weights as sum over processes of (private + shared / N) pages. It also sums
each process's phys_footprint growth, which counts private dirty memory such as repack buffers.

Pass (tyle path, for every N): all N processes map the same VM object, no mapping has a shadow (copy-on-write)
object or dirtied pages, the summed PSS equivalent is within 5% of one copy of the packed weights, and the summed
footprint growth is under 5% of one copy. A mapping held by one process alone is reported by macOS as PRIVATE
with its resident pages counted as private, even though they are clean file pages, so private page counts are
shown but not used as the copy test. The repack path is reported for comparison: each process holds its own copy.

Usage (from the repo root, after `pip install -e .`):
    python tools/check_shared_mapping.py
"""

import ctypes
import json
import os
import resource
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import check_zero_repack as zr  # noqa: E402  (model, packers, phys_footprint)
import run_kleidiai_kernels as kernels  # noqa: E402

PROCESS_COUNTS = (1, 2, 4)
TOLERANCE = 0.05  # A5: within 5% of one copy
PAGE = resource.getpagesize()  # 16 KiB on Apple silicon
PROC_PIDREGIONINFO = 7
SHARE_MODES = {1: "COW", 2: "PRIVATE", 3: "EMPTY", 4: "SHARED", 5: "TRUESHARED", 6: "PRIVATE_ALIASED",
               7: "SHARED_ALIASED", 8: "LARGE_PAGE"}


class ProcRegionInfo(ctypes.Structure):
    """struct proc_regioninfo from <sys/proc_info.h>."""

    _fields_ = [
        ("pri_protection", ctypes.c_uint32), ("pri_max_protection", ctypes.c_uint32),
        ("pri_inheritance", ctypes.c_uint32), ("pri_flags", ctypes.c_uint32), ("pri_offset", ctypes.c_uint64),
        ("pri_behavior", ctypes.c_uint32), ("pri_user_wired_count", ctypes.c_uint32),
        ("pri_user_tag", ctypes.c_uint32), ("pri_pages_resident", ctypes.c_uint32),
        ("pri_pages_shared_now_private", ctypes.c_uint32), ("pri_pages_swapped_out", ctypes.c_uint32),
        ("pri_pages_dirtied", ctypes.c_uint32), ("pri_ref_count", ctypes.c_uint32),
        ("pri_shadow_depth", ctypes.c_uint32), ("pri_share_mode", ctypes.c_uint32),
        ("pri_private_pages_resident", ctypes.c_uint32), ("pri_shared_pages_resident", ctypes.c_uint32),
        ("pri_obj_id", ctypes.c_uint32), ("pri_depth", ctypes.c_uint32), ("pri_address", ctypes.c_uint64),
        ("pri_size", ctypes.c_uint64),
    ]


def regions(start: int, end: int):
    """proc_regioninfo of every region of this process that overlaps [start, end)."""
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    libproc.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    out, address = [], start
    while address < end:
        info = ProcRegionInfo()
        n = libproc.proc_pidinfo(os.getpid(), PROC_PIDREGIONINFO, address, ctypes.byref(info), ctypes.sizeof(info))
        if n != ctypes.sizeof(info):
            raise OSError(ctypes.get_errno(), f"proc_pidinfo(PROC_PIDREGIONINFO) returned {n} at {address:#x}")
        if info.pri_address >= end:
            break
        out.append({
            "address": info.pri_address, "size": info.pri_size, "obj_id": info.pri_obj_id,
            "share_mode": SHARE_MODES.get(info.pri_share_mode, str(info.pri_share_mode)),
            "resident": info.pri_pages_resident, "private": info.pri_private_pages_resident,
            "shared": info.pri_shared_pages_resident, "ref_count": info.pri_ref_count,
            "protection": info.pri_protection, "shadow_depth": info.pri_shadow_depth,
            "dirtied": info.pri_pages_dirtied,
        })
        address = info.pri_address + info.pri_size
    return out


# ---- one process ----------------------------------------------------------------------------------------

def child(mode: str) -> int:
    """Load and run, say "ready", measure on "measure", exit on EOF. Talks to the parent over stdin/stdout."""
    import mmap

    import tyle

    lib = kernels.build_library(kernels.kleidiai_source())
    svl = int(lib.tyle_svl_bytes()) * 8
    xs = {q: np.load(zr.WORK / f"x_{q}.npy") for q, _, _ in zr.TENSORS}
    ys = {q: np.zeros(n, dtype=np.float32) for q, _, n in zr.TENSORS}
    before = zr.phys_footprint()
    if mode == "control":
        # A loader that patches tensors in place: private copy-on-write mapping, one write per tensor. The copy
        # test must flag this, or the clean result of the tyle path would prove nothing.
        tf = tyle.load(str(zr.WORK / "model.tyle"))
        with open(zr.WORK / "model.tyle", "rb") as f:
            cow = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
        base_ro = np.frombuffer(tf.mapping, np.uint8, count=1).ctypes.data
        for t in tf.tensors:
            off = t.data.ctypes.data - base_ro
            cow[off] = cow[off]  # same value, but the page is copied
        base = np.frombuffer(cow, np.uint8, count=1).ctypes.data
        print("ready", flush=True)
        if sys.stdin.readline().strip() != "measure":
            return 1
        print(json.dumps({"mode": mode, "pid": os.getpid(), "footprint_growth": zr.phys_footprint() - before,
                          "private_weight_bytes": 0, "checksum": None,
                          "regions": regions(base, base + len(cow))}), flush=True)
        sys.stdin.read()
        return 0
    if mode == "tyle":
        tf = tyle.load(str(zr.WORK / "model.tyle"))
        weights = {q: tf.tensor(f"w.{q}").data for q, _, _ in zr.TENSORS}
        base = np.frombuffer(tf.mapping, np.uint8, count=1).ctypes.data
        span = (base, base + len(tf.mapping))
    else:
        weights, maps = {}, []
        for q, _, n in zr.TENSORS:
            with open(zr.WORK / f"raw_{q}.bin", "rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            maps.append(mm)
            weights[q] = np.ascontiguousarray(zr.pack(tyle, q, memoryview(mm), n, svl))
        span = None
    private_weight_bytes = 0 if mode == "tyle" else int(sum(w.nbytes for w in weights.values()))
    for q, _, n in zr.TENSORS:
        if zr.kernel_function(lib, q)(weights[q].ctypes.data, n, zr.K, xs[q].ctypes.data, ys[q].ctypes.data) != 0:
            raise SystemExit(f"kernel for {q} failed")
    print("ready", flush=True)
    if sys.stdin.readline().strip() != "measure":
        return 1
    result = {"mode": mode, "pid": os.getpid(), "footprint_growth": zr.phys_footprint() - before,
              "private_weight_bytes": private_weight_bytes,
              "checksum": float(sum(np.float64(y).sum() for y in ys.values()))}
    if span is not None:
        result["regions"] = regions(*span)
    print(json.dumps(result), flush=True)
    sys.stdin.read()  # stay alive, with the weights mapped, until the parent has measured everyone
    return 0


# ---- driver ----------------------------------------------------------------------------------------------

def run_group(mode: str, count: int):
    """Start `count` processes, wait until all are ready, then have each measure itself while all are alive."""
    procs = [subprocess.Popen([sys.executable, __file__, "--child", mode], cwd=ROOT, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) for _ in range(count)]
    try:
        for p in procs:
            line = p.stdout.readline().strip()
            if line != "ready":
                raise SystemExit(f"{mode} process {p.pid} did not get ready: {line!r}")
        results = []
        for p in procs:
            p.stdin.write("measure\n")
            p.stdin.flush()
            results.append(json.loads(p.stdout.readline()))
    finally:
        for p in procs:
            if p.stdin and not p.stdin.closed:
                p.stdin.close()
        for p in procs:
            p.wait(timeout=60)
    if any(p.returncode != 0 for p in procs):
        raise SystemExit(f"{mode} processes exited with {[p.returncode for p in procs]}")
    return results


def mib(n: float) -> str:
    return f"{n / (1 << 20):6.1f} MiB"


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        return child(sys.argv[2])
    if not kernels.has_sme2():
        print("skip: this CPU has no SME2")
        return 0
    import tyle

    lib = kernels.build_library(kernels.kleidiai_source())
    svl = int(lib.tyle_svl_bytes()) * 8
    _, packed = zr.prepare(tyle, svl)
    print(f"model  {len(zr.TENSORS)} SME2 tensors, {mib(packed)} packed, page {PAGE // 1024} KiB")

    failures, checksums = 0, set()
    print(f"     {'path':6s} {'N':>2s}  {'PSS-equiv.':>10s} {'vs 1 copy':>9s}  {'footprint +':>11s} {'vs 1 copy':>9s}  "
          f"{'weight copies':>13s}  objects  shadow/dirtied  share mode")
    for mode in ("tyle", "repack"):
        for count in PROCESS_COUNTS:
            results = run_group(mode, count)
            checksums.update(r["checksum"] for r in results)  # every process must compute the same outputs
            footprint = sum(r["footprint_growth"] for r in results)
            copies = sum(r["private_weight_bytes"] for r in results)
            if mode == "tyle":
                regs = [reg for r in results for reg in r["regions"]]
                objects = {reg["obj_id"] for reg in regs}
                # A copy of the weights would show as a shadow (copy-on-write) object or as dirtied pages. Note:
                # macOS reports a mapping held by a single process as PRIVATE with "private" resident pages even
                # though they are clean file pages, so private page counts are not used as a copy test.
                shadowed = sum(reg["shadow_depth"] for reg in regs)
                dirtied = sum(reg["dirtied"] for reg in regs)
                pss = sum((reg["private"] + reg["shared"] / count) * PAGE for reg in regs)
                modes = sorted({reg["share_mode"] for reg in regs})
                ok = (len(objects) == 1 and shadowed == 0 and dirtied == 0
                      and abs(pss - packed) <= TOLERANCE * packed and footprint < TOLERANCE * packed)
                failures += not ok
                print(f"{'ok  ' if ok else 'FAIL'} {mode:6s} {count:2d}  {mib(pss):>10s} {pss / packed:8.2f}x  "
                      f"{mib(footprint):>11s} {footprint / packed:8.2f}x  {mib(copies):>13s}  {len(objects):7d}  "
                      f"{shadowed:6d}/{dirtied:<7d}  {','.join(modes)}")
            else:
                print(f"info {mode:6s} {count:2d}  {'-':>10s} {'-':>9s}  {mib(footprint):>11s} {footprint / packed:8.2f}x  "
                      f"{mib(copies):>13s}  {'-':>7s}  {'-':>14s}  private buffers")
    if len(checksums) != 1:
        print(f"FAIL outputs differ between processes: {sorted(checksums)}")
        failures += 1
    control = run_group("control", 2)
    regs = [reg for r in control for reg in r["regions"]]
    shadowed, dirtied = sum(reg["shadow_depth"] for reg in regs), sum(reg["dirtied"] for reg in regs)
    detected = shadowed > 0 or dirtied > 0
    print(f"{'ok  ' if detected else 'FAIL'} control: 2 processes patching tensors through copy-on-write mappings "
          f"are flagged (shadow depth {shadowed}, dirtied pages {dirtied}, "
          f"share mode {','.join(sorted({reg['share_mode'] for reg in regs}))})")
    failures += not detected
    print("ALL PASS" if not failures else f"{failures} FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
