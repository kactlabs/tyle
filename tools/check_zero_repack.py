"""Zero-repack load check on Apple M4 (requirements A2, with the measurements A3 asks for).

Shows that TYLE-packed weights are used straight from a read-only file mapping, with no fix-up pass and no
private copy, and compares that with loading the same weights the llama.cpp way (raw ggml blocks from a mapped
file, repacked into a private buffer at load, like the CPU_REPACK buffer).

1. Writes a model with four KleidiAI SME2 tensors (Q4_0, Q8_0, Q6_K, Q4_K, 4096 columns each) to
   build/zero_repack/model.tyle, and the same weights as raw ggml blocks to build/zero_repack/raw_*.bin.
2. In a fresh process ("tyle"): tyle.load maps the file PROT_READ, and each SME2 GEMV kernel reads its weights
   through the tensor's own mmap address. Afterwards the process inspects itself with vmmap and proc_pid_rusage.
   It passes only if
   - every mapping of model.tyle is read-only and has 0 dirty bytes (no copy-on-write page),
   - every weight pointer handed to a kernel lies inside a mapping of model.tyle (no copy), and
   - the process footprint (dirty private memory) grew by less than 2% of the packed weight bytes.
3. In another fresh process ("repack"): maps the raw blocks read-only, repacks them with tyle's packers into
   new buffers, and runs the same kernels. Its footprint growth is the repack buffer; its load time includes
   the repack. This is reported for comparison, not judged.
4. Both processes must produce bit-identical outputs, and those must match an exact model of the kernels
   (relative error below 1e-5, see tools/run_kleidiai_kernels.py).

Needs an SME2 CPU (Apple M4) and the KleidiAI source (downloaded and MD5-checked like run_kleidiai_kernels.py).

Usage (from the repo root, after `pip install -e .`):
    python tools/check_zero_repack.py
"""

import ctypes
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import run_kleidiai_kernels as kernels  # noqa: E402

WORK = ROOT / "build" / "zero_repack"
K = 4096
# name, ggml block generator, rows, tyle packer kind
TENSORS = [
    ("q4_0", kernels.random_q4_0, 4096),
    ("q8_0", kernels.random_q8_0, 2048),
    ("q6_K", kernels.random_q6_K, 2048),
    ("q4_K", kernels.random_q4_K, 4096),
]
FOOTPRINT_LIMIT = 0.02  # tyle path: allowed footprint growth as a fraction of the packed weight bytes


# ---- process introspection (macOS) ---------------------------------------------------------------------

class RUsageInfoV0(ctypes.Structure):
    """struct rusage_info_v0 from <sys/resource.h>."""

    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in (
            "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups", "ri_pageins",
            "ri_wired_size", "ri_resident_size", "ri_phys_footprint", "ri_proc_start_abstime",
            "ri_proc_exit_abstime",
        )
    ]


def phys_footprint() -> int:
    """Dirty private memory of this process in bytes (what Activity Monitor calls Memory). Clean file-backed
    pages, such as a read-only weight mapping, are not counted."""
    info = RUsageInfoV0()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    if libproc.proc_pid_rusage(os.getpid(), 0, ctypes.byref(info)) != 0:  # 0 = RUSAGE_INFO_V0
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    return int(info.ri_phys_footprint)


_SIZE = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
_REGION = re.compile(
    r"^(?P<type>.+?)\s+(?P<start>[0-9a-f]+)-(?P<end>[0-9a-f]+)\s+\[\s*(?P<vsize>\S+)\s+(?P<rsdnt>\S+)\s+"
    r"(?P<dirty>\S+)\s+(?P<swap>\S+)\]\s+(?P<prot>\S+)\s+(?P<share>\S+)\s+(?P<detail>.*)$"
)


def _bytes(text: str) -> int:
    return int(round(float(text[:-1]) * _SIZE[text[-1]])) if text[-1] in _SIZE else int(text)


def file_mappings(path: Path):
    """This process's mappings of `path`, from vmmap: dicts with start, end, resident, dirty, swapped, prot.

    vmmap redacts home-directory paths (`/Users/USER/*/model.tyle`), so regions are matched on the file name,
    which is unique inside WORK.
    """
    out = subprocess.run(["vmmap", "-wide", str(os.getpid())], capture_output=True, text=True,
                         stdin=subprocess.DEVNULL, check=True).stdout
    name = Path(path).name
    regions = []
    for line in out.splitlines():
        m = _REGION.match(line)
        detail = m["detail"].strip() if m else ""
        if m and (detail == name or detail.endswith("/" + name)):
            regions.append({
                "start": int(m["start"], 16), "end": int(m["end"], 16), "resident": _bytes(m["rsdnt"]),
                "dirty": _bytes(m["dirty"]), "swapped": _bytes(m["swap"]), "prot": m["prot"],
            })
    return regions


# ---- the two loading strategies (each runs in a fresh process) -----------------------------------------

def _data_offset(path: Path) -> int:
    """Byte offset of the tensor data section, from the TYLE header (`data_off` field)."""
    import struct

    with open(path, "rb") as f:
        header = f.read(64)
    return struct.unpack_from("<4sHHQQQQQIIQ", header)[7]


def kernel_function(lib, quant: str):
    return lib.tyle_gemv_q4_k_sme2 if quant == "q4_K" else lib.tyle_gemv_q4_0_sme2 if quant == "q4_0" else lib.tyle_gemv_q8_sme2


def pack(tyle, quant: str, blocks, n: int, svl: int) -> np.ndarray:
    if quant == "q4_0":
        return tyle.pack_q4_0_kleidiai_sme2(blocks, n, K, svl)
    if quant == "q8_0":
        return tyle.pack_q8_0_kleidiai(blocks, n, K, "sme", svl)
    if quant == "q6_K":
        return tyle.pack_q6_K_kleidiai(blocks, n, K, "sme", svl)
    return tyle.pack_q4_K_kleidiai(blocks, n, K, svl)


def child(mode: str) -> int:
    import tyle

    lib = kernels.build_library(kernels.kleidiai_source())  # already built by the parent: just loads it
    svl = int(lib.tyle_svl_bytes()) * 8
    xs = {q: np.load(WORK / f"x_{q}.npy") for q, _, _ in TENSORS}
    ys = {q: np.zeros(n, dtype=np.float32) for q, _, n in TENSORS}
    result = {"mode": mode}

    footprint_before = phys_footprint()
    start = time.perf_counter()
    pointers, mapped_files = {}, []
    if mode == "control":
        # What a loader with a fix-up pass does: a private writable mapping and one write per tensor. The checks
        # must see this as dirty, writable memory, or the 0-dirty result of the tyle path would prove nothing.
        import mmap

        tf = tyle.load(str(WORK / "model.tyle"))
        offsets = [t.data.ctypes.data - tf.tensors[0].data.ctypes.data for t in tf.tensors]
        base = _data_offset(WORK / "model.tyle")
        with open(WORK / "model.tyle", "rb") as f:
            cow = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
        for off in offsets:
            cow[base + off] = cow[base + off]  # same value, but the write still copies the page
        mapped_files.append(WORK / "model.tyle")
        regions = [r for r in file_mappings(WORK / "model.tyle") if r["prot"].split("/")[0] != "r--"]
        result["regions"] = regions
        result["tensors_written"] = len(offsets)
        (WORK / f"result_{mode}.json").write_text(json.dumps(result, indent=1))
        return 0
    if mode == "tyle":
        tf = tyle.load(str(WORK / "model.tyle"))
        weights = {}
        for q, _, n in TENSORS:
            t = tf.tensor(f"w.{q}")
            if t.data.flags.writeable:
                raise SystemExit(f"tensor w.{q} is writeable: the loader did not map it read-only")
            weights[q] = t.data
        mapped_files.append(WORK / "model.tyle")
    else:
        import mmap

        weights, raw_maps = {}, []
        for q, _, n in TENSORS:
            path = WORK / f"raw_{q}.bin"
            with open(path, "rb") as f:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            raw_maps.append(mm)
            weights[q] = np.ascontiguousarray(pack(tyle, q, memoryview(mm), n, svl))  # the CPU_REPACK copy
            mapped_files.append(path)
    result["load_seconds"] = time.perf_counter() - start
    result["private_weight_bytes"] = 0 if mode == "tyle" else int(sum(w.nbytes for w in weights.values()))

    for q, _, n in TENSORS:
        w = weights[q]
        pointers[q] = int(w.ctypes.data)
        rc = kernel_function(lib, q)(pointers[q], n, K, xs[q].ctypes.data, ys[q].ctypes.data)
        if rc != 0:
            raise SystemExit(f"kernel for {q} failed to allocate its activation buffer")
    result["first_pass_seconds"] = time.perf_counter() - start
    result["footprint_growth"] = phys_footprint() - footprint_before

    regions = [r for p in mapped_files for r in file_mappings(p)]
    result["regions"] = regions
    result["pointers"] = pointers
    result["pointer_in_mapping"] = {
        q: any(r["start"] <= p < r["end"] for r in regions) for q, p in pointers.items()
    }
    for q, y in ys.items():
        np.save(WORK / f"y_{mode}_{q}.npy", y)
    (WORK / f"result_{mode}.json").write_text(json.dumps(result, indent=1))
    return 0


# ---- driver ----------------------------------------------------------------------------------------------

def prepare(tyle, svl: int):
    """Write raw ggml blocks, activations and the packed model. Returns {quant: (blocks, n)} and the packed bytes."""
    WORK.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    data, tensors, packed_bytes = {}, [], 0
    for i, (q, make_blocks, n) in enumerate(TENSORS):
        blocks = make_blocks(rng, n, K)
        blocks.tofile(WORK / f"raw_{q}.bin")
        np.save(WORK / f"x_{q}.npy", rng.standard_normal(K).astype(np.float32))
        data[q] = (blocks, n)
        if q == "q4_0":
            t = tyle.make_q4_0_kleidiai_sme2_tensor(f"w.{q}", blocks, n, K, svl, exec_order_index=i)
        elif q == "q8_0":
            t = tyle.make_q8_0_kleidiai_tensor(f"w.{q}", blocks, n, K, "sme", svl, exec_order_index=i)
        elif q == "q6_K":
            t = tyle.make_q6_K_kleidiai_tensor(f"w.{q}", blocks, n, K, "sme", svl, exec_order_index=i)
        else:
            t = tyle.make_q4_K_kleidiai_tensor(f"w.{q}", blocks, n, K, svl, exec_order_index=i)
        tyle.check_layout(t)  # every scale, offset and sum sits inside its unit
        packed_bytes += np.asarray(t.data).nbytes
        tensors.append(t)
    md = {
        "tyle.arch": "test", "tyle.name": "zero-repack", "tyle.context_length": tyle.Typed(tyle.constants.VT_U32, 1),
        "tyle.embedding_length": tyle.Typed(tyle.constants.VT_U32, K), "tyle.block_count": tyle.Typed(tyle.constants.VT_U32, 1),
        "tyle.head_count": tyle.Typed(tyle.constants.VT_U32, 1), "tyle.head_count_kv": tyle.Typed(tyle.constants.VT_U32, 1),
        "tyle.target_isa": ["sme2"], "tyle.tokenizer.model": "none", "tyle.tokenizer.tokens": ["a"],
    }
    tyle.write(tyle.TyleFile(metadata=md, tensors=tensors, flags=tyle.constants.FLAG_EXEC_ORDER), str(WORK / "model.tyle"))
    return data, packed_bytes


def reference(tyle, quant: str, blocks, x):
    if quant == "q4_0":
        return kernels.q4_0_reference(blocks, x)[0]
    if quant == "q8_0":
        return kernels.q8_0_reference(tyle, blocks, x)[0]
    if quant == "q6_K":
        return kernels.q6_K_reference(tyle, blocks, x)[0]
    return kernels.q4_K_reference(blocks, x)[0]


def mib(n: int) -> str:
    return f"{n / (1 << 20):.1f} MiB"


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        return child(sys.argv[2])
    if not kernels.has_sme2():
        print("skip: this CPU has no SME2")
        return 0
    import tyle

    lib = kernels.build_library(kernels.kleidiai_source())
    svl = int(lib.tyle_svl_bytes()) * 8
    data, packed_bytes = prepare(tyle, svl)
    print(f"model  {len(TENSORS)} SME2 tensors, K={K}, SVL={svl}, {mib(packed_bytes)} packed")

    for mode in ("tyle", "repack", "control"):
        subprocess.run([sys.executable, __file__, "--child", mode], check=True, cwd=ROOT, stdin=subprocess.DEVNULL)
    results = {m: json.loads((WORK / f"result_{m}.json").read_text()) for m in ("tyle", "repack", "control")}

    failures = 0
    t = results["tyle"]
    dirty = sum(r["dirty"] for r in t["regions"])
    resident = sum(r["resident"] for r in t["regions"])
    read_only = bool(t["regions"]) and all(r["prot"].split("/")[0] == "r--" for r in t["regions"])
    in_mapping = all(t["pointer_in_mapping"].values())
    growth_ok = t["footprint_growth"] < FOOTPRINT_LIMIT * packed_bytes
    checks = [
        ("model.tyle mapped read-only", read_only, ", ".join(sorted({r["prot"] for r in t["regions"]}))),
        ("0 dirty bytes in the mapping", dirty == 0, f"dirty {dirty} B, resident {mib(resident)}"),
        ("kernels read weights from the mapping", in_mapping, str(t["pointer_in_mapping"])),
        (f"footprint grew < {FOOTPRINT_LIMIT:.0%} of the weights", growth_ok, mib(t["footprint_growth"])),
    ]
    for q, (blocks, n) in data.items():
        y_tyle = np.load(WORK / f"y_tyle_{q}.npy")
        y_repack = np.load(WORK / f"y_repack_{q}.npy")
        x = np.load(WORK / f"x_{q}.npy")
        err = kernels.relative_error(y_tyle.astype(np.float64), reference(tyle, q, blocks, x))
        same = np.array_equal(y_tyle.view(np.uint32), y_repack.view(np.uint32))
        checks.append((f"{q}: output identical to repack path, matches exact model",
                       same and err < kernels.EXACT_TOLERANCE, f"bitwise equal={same}, error {err:.1e}"))
    c = results["control"]
    control_dirty = sum(r["dirty"] for r in c["regions"])
    checks.append((
        "control: a copy-on-write fix-up is detected as writable, dirty memory",
        bool(c["regions"]) and control_dirty >= c["tensors_written"] * 4096,
        f"{c['tensors_written']} one-byte writes -> {control_dirty} B dirty, "
        f"prot {', '.join(sorted({r['prot'] for r in c['regions']})) or 'none'}",
    ))
    for label, ok, detail in checks:
        print(f"{'ok  ' if ok else 'FAIL'} {label}  ({detail})")
        failures += not ok

    r = results["repack"]
    print(f"info   tyle  : load {t['load_seconds'] * 1e3:7.1f} ms, load + first pass {t['first_pass_seconds'] * 1e3:7.1f} ms, "
          f"footprint +{mib(t['footprint_growth'])}, private weight copies {mib(t['private_weight_bytes'])}")
    print(f"info   repack: load {r['load_seconds'] * 1e3:7.1f} ms, load + first pass {r['first_pass_seconds'] * 1e3:7.1f} ms, "
          f"footprint +{mib(r['footprint_growth'])}, private weight copies {mib(r['private_weight_bytes'])} "
          f"(numpy packers; the rest of the footprint is retained temporaries, and llama.cpp's C repack is faster)")
    print("ALL PASS" if not failures else f"{failures} FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
