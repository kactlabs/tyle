"""Byte-exact check of tyle's KleidiAI Q4_0 packer against KleidiAI's own pack routine.

1. Compiles tyle/src/kleidiai_ref/.../kai_rhs_pack_nxk_qsi4c32pscalef16_qsu4c32s16s0.c (KleidiAI v1.32.0,
   copied unchanged, the version llama.cpp pins) into a shared library. It is plain C, so it builds natively.
2. Calls kai_run_rhs_pack_nxk_qsi4c32pscalef16_qsu4c32s16s0 the way llama.cpp does (bl=32, sr=2,
   lhs_zero_point=1, rhs_zero_point=8) with the nr/kr of each recipe.
3. Packs the same random ggml Q4_0 blocks with tyle.pack_q4_0_kleidiai and compares the bytes and the packed
   size, including N values that are not a multiple of nr.

Usage (from the repo root, after `pip install -e .`):
    python tools/verify_kleidiai.py
Env: CC (default clang).
"""

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "tyle" / "src" / "kleidiai_ref"
PACK_C = REF / "kai" / "ukernels" / "matmul" / "pack" / "kai_rhs_pack_nxk_qsi4c32pscalef16_qsu4c32s16s0.c"
BUILD = ROOT / "build"
SYMBOL = "rhs_pack_nxk_qsi4c32pscalef16_qsu4c32s16s0"  # suffix of the kai_run_ / kai_get_ function names


class PackParams(ctypes.Structure):
    """struct kai_rhs_pack_qs4cxs1s0_param from kai_common.h"""

    _fields_ = [("lhs_zero_point", ctypes.c_int8), ("rhs_zero_point", ctypes.c_uint8)]


def build_reference() -> ctypes.CDLL:
    BUILD.mkdir(exist_ok=True)
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib = BUILD / f"libkleidiai_pack_ref{suffix}"
    cmd = [
        os.environ.get("CC", "clang"), "-std=c11", "-O1", "-shared", "-fPIC", "-w",
        f"-I{REF}", str(PACK_C), "-o", str(lib),
    ]
    subprocess.run(cmd, check=True)
    ref = ctypes.CDLL(str(lib))
    size_t = ctypes.c_size_t
    run = getattr(ref, f"kai_run_{SYMBOL}")
    run.argtypes = [
        size_t, size_t, size_t, size_t, size_t, size_t, size_t, ctypes.c_char_p,
        ctypes.c_void_p, ctypes.c_void_p, size_t, ctypes.POINTER(PackParams),
    ]
    run.restype = None
    get_size = getattr(ref, f"kai_get_rhs_packed_size_{SYMBOL}")
    get_size.argtypes = [size_t] * 5
    get_size.restype = size_t
    return ref


def main() -> int:
    sys.path.insert(0, str(ROOT))
    import tyle
    from tyle.arm import BLOCK_BYTES, QK4_0
    from tyle.kleidiai import LHS_ZERO_POINT, RECIPES, RHS_ZERO_POINT

    ref = build_reference()
    run = getattr(ref, f"kai_run_{SYMBOL}")
    get_size = getattr(ref, f"kai_get_rhs_packed_size_{SYMBOL}")
    params = PackParams(LHS_ZERO_POINT, RHS_ZERO_POINT)
    rng = np.random.default_rng(12345)
    failures = 0
    for name, r in RECIPES.items():
        for n, kb in [(r.nr, 1), (r.nr * 3, 2), (r.nr + 1, 2), (r.nr * 2 + 3, 3), (1, 1), (5, 4)]:
            k = QK4_0 * kb
            raw = rng.integers(0, 256, size=n * kb * BLOCK_BYTES, dtype=np.uint8).tobytes()
            want_size = get_size(n, k, r.nr, r.kr, r.bl)
            out = ctypes.create_string_buffer(want_size)
            run(1, n, k, r.nr, r.kr, r.sr, r.bl, raw, None, out, 0, ctypes.byref(params))
            got = tyle.pack_q4_0_kleidiai(raw, n, k, name)
            label = f"{name} N={n:3d} K={k:4d}"
            if tyle.kleidiai_packed_size(n, k, name) != want_size or got.nbytes != want_size:
                print(f"FAIL {label}: size tyle={got.nbytes}/{tyle.kleidiai_packed_size(n, k, name)} kleidiai={want_size}")
                failures += 1
            elif got.tobytes() == out.raw:
                print(f"ok   {label}  {want_size} bytes identical")
            else:
                bad = np.flatnonzero(got.reshape(-1) != np.frombuffer(out.raw, np.uint8))
                print(f"FAIL {label}: {bad.size} bytes differ, first at {bad[:8].tolist()}")
                failures += 1
    print("ALL MATCH" if not failures else f"{failures} FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
