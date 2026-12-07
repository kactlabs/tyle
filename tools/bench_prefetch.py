"""First-token latency on a cold page cache, with and without exec_order prefetch (requirements A3), on Apple M4.

Builds a model of LAYERS SME2 Q4_0 tensors (4096 x 4096 each, about 9 MiB packed), one per exec_order_index,
written with FLAG_EXEC_ORDER so each step's weights are contiguous. A "first token" is tyle.load plus one SME2 GEMV
per layer in execution order, reading every weight once, as one decode step of a dense model does.

Every timed run is a fresh process that first evicts the file from the page cache (msync MS_INVALIDATE, no root
needed) and checks with mincore that less than 1% of it is still resident. Modes:

    off        plain mmap: weights are read by page faults as the kernels touch them
    rd W=1/4/16  tyle.Prefetcher with F_RDADVISE (macOS read-ahead), that many steps ahead of the kernel loop
    wn W=4     tyle.Prefetcher with MADV_WILLNEED, the Linux technique, for comparison
    rd all     F_RDADVISE on the whole file at load (reference)

Modes are run round-robin, REPEATS times each, and the median is reported. Also reported: a warm run (all pages
resident, so compute only), the disk's cold sequential read speed, and the device from diskutil.

Acceptance (A3): the best window's median beats `off`. The script exits 1 if it does not, or if any run was not
cold. Needs an SME2 CPU and the KleidiAI source (see tools/run_kleidiai_kernels.py).

Usage (from the repo root, after `pip install -e .`):
    python tools/bench_prefetch.py            # 96 layers (about 900 MiB), 5 repeats
    python tools/bench_prefetch.py --quick    # 12 layers, 2 repeats, for the test suite
"""

import dataclasses
import json
import os
import plistlib
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import run_kleidiai_kernels as kernels  # noqa: E402

WORK = ROOT / "build" / "prefetch"
N = K = 4096
WINDOWS = (1, 4, 16)
COLD_LIMIT = 0.01  # a run counts as cold if less than 1% of the file is resident before it starts


def modes():
    return ["off"] + [f"rd W={w}" for w in WINDOWS] + ["wn W=4", "rd all"]


# ---- one timed run, in a fresh process ------------------------------------------------------------------

def child(mode: str, model: Path) -> int:
    import tyle

    lib = kernels.build_library(kernels.kleidiai_source())  # built by the parent: this only loads it
    x = np.load(WORK / "x.npy")
    y = np.zeros(N, dtype=np.float32)
    result = {"mode": mode}
    if mode == "warm":
        with open(model, "rb") as f:
            while f.read(64 << 20):
                pass
    else:
        tyle.evict_page_cache(str(model))
    result["resident_before"] = tyle.resident_fraction(str(model))

    start = time.perf_counter()
    tf = tyle.load(str(model))
    steps = tyle.exec_order_steps(tf)
    layers = [tf.tensor(s.tensors[0]) for s in steps]
    if mode == "rd all":
        fd = os.open(str(model), os.O_RDONLY)
        tyle.prefetch.rdadvise(fd, 0, len(tf.mapping))
        os.close(fd)
    prefetcher = None
    if mode.startswith(("rd W=", "wn W=")):
        method = "rdadvise" if mode.startswith("rd") else "willneed"
        prefetcher = tyle.Prefetcher(tf, window=int(mode.split("=")[1]), method=method)
    if prefetcher is not None:
        prefetcher.__enter__()
    try:
        for i, t in enumerate(layers):
            if prefetcher is not None:
                prefetcher.begin(i)
            if lib.tyle_gemv_q4_0_sme2(t.data.ctypes.data, N, K, x.ctypes.data, y.ctypes.data) != 0:
                raise SystemExit("kernel failed to allocate its activation buffer")
    finally:
        if prefetcher is not None:
            prefetcher.close()
    result["seconds"] = time.perf_counter() - start
    result["checksum"] = float(np.float64(y).sum())  # the last layer's output, to compare modes
    print(json.dumps(result))
    return 0


# ---- driver ----------------------------------------------------------------------------------------------

def build_model(tyle, layers: int, svl: int) -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    blocks = kernels.random_q4_0(rng, N, K)
    template = tyle.make_q4_0_kleidiai_sme2_tensor("blk.0.ffn", blocks, N, K, svl)
    tensors = [dataclasses.replace(template, name=f"blk.{i}.ffn", exec_order_index=i, extras=dict(template.extras))
               for i in range(layers)]
    np.save(WORK / "x.npy", rng.standard_normal(K).astype(np.float32))
    md = {
        "tyle.arch": "test", "tyle.name": "prefetch-bench", "tyle.context_length": tyle.Typed(tyle.constants.VT_U32, 1),
        "tyle.embedding_length": tyle.Typed(tyle.constants.VT_U32, K),
        "tyle.block_count": tyle.Typed(tyle.constants.VT_U32, layers),
        "tyle.head_count": tyle.Typed(tyle.constants.VT_U32, 1), "tyle.head_count_kv": tyle.Typed(tyle.constants.VT_U32, 1),
        "tyle.target_isa": ["sme2"], "tyle.tokenizer.model": "none", "tyle.tokenizer.tokens": ["a"],
    }
    path = WORK / f"model_{layers}.tyle"
    tyle.write(tyle.TyleFile(metadata=md, tensors=tensors, flags=tyle.constants.FLAG_EXEC_ORDER), str(path))
    return path


def disk_description(path: Path) -> str:
    """Device that holds `path`, from df and diskutil."""
    device = subprocess.run(["df", str(path)], capture_output=True, text=True, check=True,
                            stdin=subprocess.DEVNULL).stdout.splitlines()[-1].split()[0]
    def diskutil(dev):
        return plistlib.loads(subprocess.run(["diskutil", "info", "-plist", dev], capture_output=True, check=True,
                                             stdin=subprocess.DEVNULL).stdout)

    info = diskutil(device)
    # an APFS volume has no media name of its own: follow it to the physical store that holds the container
    stores = info.get("APFSPhysicalStores") or []
    physical = diskutil(stores[0]["APFSPhysicalStore"]) if stores else info
    if physical.get("ParentWholeDisk") and physical.get("ParentWholeDisk") != physical.get("DeviceIdentifier"):
        physical = diskutil(physical["ParentWholeDisk"])  # the partition's whole disk carries the drive model
    name = physical.get("MediaName") or physical.get("IORegistryEntryName") or physical.get("DeviceIdentifier", "?")
    kind = "SSD" if physical.get("SolidState", info.get("SolidState")) else "rotational disk"
    where = "internal" if physical.get("Internal", info.get("Internal")) else "external"
    return f"{name} ({physical.get('BusProtocol', info.get('BusProtocol', '?'))} {kind}, {where})"


def cold_read_speed(tyle, path: Path) -> float:
    """GB/s of a cold sequential read of the whole file with 16 MiB read() calls."""
    tyle.evict_page_cache(str(path))
    start = time.perf_counter()
    total = 0
    with open(path, "rb", buffering=0) as f:
        while True:
            chunk = f.read(16 << 20)
            if not chunk:
                break
            total += len(chunk)
    return total / (time.perf_counter() - start) / 1e9


def run_child(mode: str, model: Path) -> dict:
    out = subprocess.run([sys.executable, __file__, "--child", mode, str(model)], capture_output=True, text=True,
                         check=True, cwd=ROOT, stdin=subprocess.DEVNULL)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--child":
        return child(sys.argv[2], Path(sys.argv[3]))
    quick = "--quick" in sys.argv[1:]
    layers, repeats = (12, 2) if quick else (96, 5)
    if not kernels.has_sme2():
        print("skip: this CPU has no SME2")
        return 0
    import tyle

    lib = kernels.build_library(kernels.kleidiai_source())
    svl = int(lib.tyle_svl_bytes()) * 8
    model = build_model(tyle, layers, svl)
    size = model.stat().st_size
    print(f"model  {layers} layers of SME2 Q4_0 {N}x{K}, {size / (1 << 20):.0f} MiB, SVL={svl}")
    print(f"disk   {disk_description(model)}, cold sequential read {cold_read_speed(tyle, model):.1f} GB/s")

    runs = {m: [] for m in modes() + ["warm"]}
    failures = 0
    for _ in range(repeats):
        for mode in modes() + ["warm"]:
            r = run_child(mode, model)
            if mode != "warm" and r["resident_before"] >= COLD_LIMIT:
                print(f"FAIL {mode}: run was not cold, {r['resident_before']:.1%} of the file was resident")
                failures += 1
            runs[mode].append(r)
    checksums = {r["checksum"] for rs in runs.values() for r in rs}
    if len(checksums) != 1:
        print(f"FAIL outputs differ between runs: {sorted(checksums)}")
        failures += 1

    median = {m: statistics.median(r["seconds"] for r in rs) for m, rs in runs.items()}
    print(f"{'mode':8s} {'median':>9s} {'min':>9s} {'max':>9s}  vs off   resident before (max)")
    for mode, rs in runs.items():
        times = [r["seconds"] * 1e3 for r in rs]
        print(f"{mode:8s} {median[mode] * 1e3:7.1f}ms {min(times):7.1f}ms {max(times):7.1f}ms  "
              f"{median['off'] / median[mode]:5.2f}x  {max(r['resident_before'] for r in rs):.1%}")
    best = min((f"rd W={w}" for w in WINDOWS), key=lambda m: median[m])
    beats = median[best] < median["off"]
    print(f"{'ok  ' if beats else 'FAIL'} best window {best}: {median[best] * 1e3:.1f} ms against {median['off'] * 1e3:.1f} ms "
          f"without prefetch ({median['off'] / median[best]:.2f}x)")
    failures += not beats
    print("ALL PASS" if not failures else f"{failures} FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
