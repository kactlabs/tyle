"""Byte-exact check of tyle's KleidiAI Q4_0 packers against KleidiAI's own pack routines.

1. Compiles KleidiAI v1.32.0's pack routines (tyle/src/kleidiai_ref/, copied unchanged, the version llama.cpp
   pins) into shared libraries. They are plain C (the SME2 one uses NEON intrinsics), so they build natively.
2. Calls them the way llama.cpp does (bl=32, sr=2, lhs_zero_point=1, rhs_zero_point=8):
   - kai_run_rhs_pack_nxk_qsi4c32pscalef16_qsu4c32s16s0 for the NEON dotprod / i8mm and SVE recipes
   - kai_run_rhs_pack_nxk_qsi4c32ps1s0scalef16_qsu4c32s16s0_neon for SME2, with kr=4 and nr = 4 * (SVL / 32)
3. Packs the same random ggml Q4_0 blocks with tyle and compares the bytes and the packed size, including N
   values that are not a multiple of nr. For SME2 the unwritten rows of a final partial group are zero in the
   reference buffer, which is what tyle writes.

The SME2 routine only compiles on AArch64, so that part is skipped elsewhere. It checks the packing only: the
SME2 micro-kernels themselves need SME2 hardware and are not run.

Usage (from the repo root, after `pip install -e .`):
    python tools/verify_kleidiai.py
Env: CC (default clang).
"""

import ctypes
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "tyle" / "src" / "kleidiai_ref"
PACK_DIR = REF / "kai" / "ukernels" / "matmul" / "pack"
BUILD = ROOT / "build"

NEON_SYMBOL = "rhs_pack_nxk_qsi4c32pscalef16_qsu4c32s16s0"  # suffix of the kai_run_ / kai_get_ function names
SME2_SYMBOL = "rhs_pack_nxk_qsi4c32ps1s0scalef16_qsu4c32s16s0_neon"
SVL_BITS = (128, 256, 512, 1024, 2048)


class PackParams(ctypes.Structure):
    """struct kai_rhs_pack_qs4cxs1s0_param from kai_common.h"""

    _fields_ = [("lhs_zero_point", ctypes.c_int8), ("rhs_zero_point", ctypes.c_uint8)]


def build_library(symbol: str) -> ctypes.CDLL:
    """Compile PACK_DIR/kai_<symbol>.c and bind its kai_run_ and kai_get_rhs_packed_size_ functions."""
    BUILD.mkdir(exist_ok=True)
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib = BUILD / f"libkleidiai_{symbol}_ref{suffix}"
    cmd = [
        os.environ.get("CC", "clang"), "-std=c11", "-O1", "-shared", "-fPIC", "-w",
        f"-I{REF}", str(PACK_DIR / f"kai_{symbol}.c"), "-o", str(lib),
    ]
    subprocess.run(cmd, check=True)
    ref = ctypes.CDLL(str(lib))
    size_t = ctypes.c_size_t
    run = getattr(ref, f"kai_run_{symbol}")
    run.argtypes = [
        size_t, size_t, size_t, size_t, size_t, size_t, size_t, ctypes.c_char_p,
        ctypes.c_void_p, ctypes.c_void_p, size_t, ctypes.POINTER(PackParams),
    ]
    run.restype = None
    get_size = getattr(ref, f"kai_get_rhs_packed_size_{symbol}")
    get_size.argtypes = [size_t] * 5
    get_size.restype = size_t
    return ref


def compare(label: str, got: bytes, want: bytes, got_size: int, want_size: int) -> int:
    """Print one result line. Returns the number of failures (0 or 1)."""
    if got_size != want_size or len(got) != want_size:
        print(f"FAIL {label}: size tyle={len(got)}/{got_size} kleidiai={want_size}")
        return 1
    if got == want:
        print(f"ok   {label}  {want_size} bytes identical")
        return 0
    bad = np.flatnonzero(np.frombuffer(got, np.uint8) != np.frombuffer(want, np.uint8))
    print(f"FAIL {label}: {bad.size} bytes differ, first at {bad[:8].tolist()}")
    return 1


def verify_neon(tyle, rng, params) -> int:
    from tyle.arm import BLOCK_BYTES, QK4_0
    from tyle.kleidiai import RECIPES

    ref = build_library(NEON_SYMBOL)
    run, get_size = getattr(ref, f"kai_run_{NEON_SYMBOL}"), getattr(ref, f"kai_get_rhs_packed_size_{NEON_SYMBOL}")
    failures = 0
    for name, r in RECIPES.items():
        for n, kb in [(r.nr, 1), (r.nr * 3, 2), (r.nr + 1, 2), (r.nr * 2 + 3, 3), (1, 1), (5, 4)]:
            k = QK4_0 * kb
            raw = rng.integers(0, 256, size=n * kb * BLOCK_BYTES, dtype=np.uint8).tobytes()
            want_size = get_size(n, k, r.nr, r.kr, r.bl)
            out = ctypes.create_string_buffer(want_size)
            run(1, n, k, r.nr, r.kr, r.sr, r.bl, raw, None, out, 0, ctypes.byref(params))
            got = tyle.pack_q4_0_kleidiai(raw, n, k, name)
            failures += compare(f"{name:4s} N={n:3d} K={k:4d}", got.tobytes(), out.raw,
                                tyle.kleidiai_packed_size(n, k, name), want_size)
    return failures


def verify_sme2(tyle, rng, params) -> int:
    from tyle.arm import BLOCK_BYTES, QK4_0
    from tyle.kleidiai import SME2_KR, SME2_SR

    ref = build_library(SME2_SYMBOL)
    run, get_size = getattr(ref, f"kai_run_{SME2_SYMBOL}"), getattr(ref, f"kai_get_rhs_packed_size_{SME2_SYMBOL}")
    failures = 0
    for svl in SVL_BITS:
        nr = tyle.sme2_nr(svl)
        for n, kb in [(nr, 1), (nr * 2, 3), (nr + 1, 2), (nr + 5, 2), (nr * 2 - 1, 1), (3, 2), (1, 1)]:
            k = QK4_0 * kb
            raw = rng.integers(0, 256, size=n * kb * BLOCK_BYTES, dtype=np.uint8).tobytes()
            want_size = get_size(n, k, nr, SME2_KR, QK4_0)
            out = ctypes.create_string_buffer(want_size)  # zero-filled: KleidiAI skips rows past N
            run(1, n, k, nr, SME2_KR, SME2_SR, QK4_0, raw, None, out, 0, ctypes.byref(params))
            got = tyle.pack_q4_0_kleidiai_sme2(raw, n, k, svl)
            failures += compare(f"sme2 SVL={svl:4d} nr={nr:3d} N={n:3d} K={k:4d}", got.tobytes(), out.raw,
                                tyle.kleidiai_sme2_packed_size(n, k, svl), want_size)
    return failures


def main() -> int:
    sys.path.insert(0, str(ROOT))
    import tyle
    from tyle.kleidiai import LHS_ZERO_POINT, RHS_ZERO_POINT

    params = PackParams(LHS_ZERO_POINT, RHS_ZERO_POINT)
    rng = np.random.default_rng(12345)
    failures = verify_neon(tyle, rng, params)
    if platform.machine().lower() in ("arm64", "aarch64"):
        failures += verify_sme2(tyle, rng, params)
    else:
        print(f"skip sme2: its pack routine only builds on AArch64 (this machine is {platform.machine()})")
    print("ALL MATCH" if not failures else f"{failures} FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
