"""Byte-exact check of tyle's KleidiAI Q8_0 packer against llama.cpp and KleidiAI.

llama.cpp prepares Q8_0 weights for KleidiAI in two steps, and each is checked against the original code:

1. Requantization. The loop that turns block_q8_0 rows into per-row int8 data and one float scale per row is
   cut verbatim out of tyle/src/kleidiai_llamacpp_ref.cpp (llama.cpp ggml-cpu/kleidiai/kleidiai.cpp), compiled
   with tyle/src/verify_kleidiai_q8.cpp, and compared with tyle.requantize_q8_0_per_channel (int8 data and the
   float scale bits).
2. Packing. KleidiAI v1.32.0's kai_run_rhs_pack_nxk_qsi8cxp_qsi8cx_neon (tyle/src/kleidiai_ref/, copied
   unchanged) is compiled and called the way llama.cpp calls it (sr=1, lhs_zero_point=1, no bias), and compared
   with tyle.pack_q8_0_kleidiai bytes and packed size for every recipe, including N that is not a multiple of nr.

Both are plain C or C++ and build natively. Only the packing is checked: no KleidiAI micro-kernel is run.

Usage (from the repo root, after `pip install -e .`):
    python tools/verify_kleidiai_q8.py
Env: CC (default clang), CXX (default clang++).
"""

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "tyle" / "src"
REF = SRC / "kleidiai_ref"
BUILD = ROOT / "build"
PACK_C = REF / "kai" / "ukernels" / "matmul" / "pack" / "kai_rhs_pack_nxk_qsi8cxp_qsi8cx_neon.c"
SYMBOL = "rhs_pack_nxk_qsi8cxp_qsi8cx_neon"  # suffix of the kai_run_ / kai_get_ function names

# llama.cpp commit that tyle/src/kleidiai_llamacpp_ref.cpp was copied from
LLAMACPP_COMMIT = "56354d960f6da37d0de1d52f3cc5254b24298423"
SVL_BITS = (128, 256, 512, 1024, 2048)


class PackParams(ctypes.Structure):
    """struct kai_rhs_pack_qsi8cx_params from kai_common.h"""

    _fields_ = [("lhs_zero_point", ctypes.c_int32), ("scale_multiplier", ctypes.c_float)]


def between(text: str, start: str, end: str) -> str:
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


def extract_requantize_code() -> Path:
    """Write llama.cpp's Q8_0 requantization fragment, verbatim, to build/llamacpp_kleidiai_q8_extract.inc."""
    text = (SRC / "kleidiai_llamacpp_ref.cpp").read_text()
    fragment = between(text, "if (want_q8 && slot_total > 0) {", "if (want_f32 && slot_total > 0) {")
    BUILD.mkdir(exist_ok=True)
    out = BUILD / "llamacpp_kleidiai_q8_extract.inc"
    out.write_text(
        f"// generated from tyle/src/kleidiai_llamacpp_ref.cpp (llama.cpp {LLAMACPP_COMMIT}) "
        f"by tools/verify_kleidiai_q8.py\n{fragment}"
    )
    return out


def shared_suffix() -> str:
    return ".dylib" if sys.platform == "darwin" else ".so"


def build_requantizer() -> ctypes.CDLL:
    extract_requantize_code()
    lib = BUILD / f"libllamacpp_kleidiai_q8_ref{shared_suffix()}"
    cmd = [
        os.environ.get("CXX", "clang++"), "-std=c++17", "-O1", "-shared", "-fPIC", "-w",
        f"-I{SRC}", f"-I{BUILD}", str(SRC / "verify_kleidiai_q8.cpp"), "-o", str(lib),
    ]
    subprocess.run(cmd, check=True)
    ref = ctypes.CDLL(str(lib))
    ref.ref_requantize_q8_0.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    ref.ref_requantize_q8_0.restype = ctypes.c_int
    return ref


def build_packer() -> ctypes.CDLL:
    lib = BUILD / f"libkleidiai_{SYMBOL}_ref{shared_suffix()}"
    cmd = [
        os.environ.get("CC", "clang"), "-std=c11", "-O1", "-shared", "-fPIC", "-w",
        f"-I{REF}", str(PACK_C), "-o", str(lib),
    ]
    subprocess.run(cmd, check=True)
    ref = ctypes.CDLL(str(lib))
    size_t = ctypes.c_size_t
    run = getattr(ref, f"kai_run_{SYMBOL}")
    run.argtypes = [
        size_t, size_t, size_t, size_t, size_t, size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, size_t, ctypes.POINTER(PackParams),
    ]
    run.restype = None
    get_size = getattr(ref, f"kai_get_rhs_packed_size_{SYMBOL}")
    get_size.argtypes = [size_t] * 5
    get_size.restype = size_t
    return ref


def random_q8_0(rng, n: int, k: int, zero_rows=()) -> bytes:
    """Random ggml block_q8_0 rows: fp16 scales of mixed magnitude and sign, int8 quants including -128."""
    kb = k // 32
    d = (rng.uniform(0.001, 3.0, size=(n, kb)) * rng.choice([-1.0, 1.0], size=(n, kb))).astype("<f2")
    qs = rng.integers(-128, 128, size=(n, kb, 32), dtype=np.int8)
    raw = np.empty((n, kb, 34), dtype=np.uint8)
    raw[..., :2] = d.view(np.uint8).reshape(n, kb, 2)
    raw[..., 2:] = qs.view(np.uint8)
    for row in zero_rows:
        raw[row, :, :2] = 0  # fp16 zero scale: the row has no magnitude, scale must come out 0
    return raw.tobytes()


def verify_requantization(tyle, rng) -> int:
    ref = build_requantizer()
    failures = 0
    for n, k, zero_rows in [(1, 32, ()), (4, 64, ()), (5, 96, (2,)), (9, 160, ()), (16, 256, (0, 15)), (3, 32, (0, 1, 2))]:
        raw = random_q8_0(rng, n, k, zero_rows)
        want_q = ctypes.create_string_buffer(n * k)
        want_s = (ctypes.c_float * n)()
        ref.ref_requantize_q8_0(raw, n, k, want_q, want_s)
        got_q, got_s = tyle.requantize_q8_0_per_channel(raw, n, k)
        want_s_bits = np.frombuffer(bytes(want_s), dtype=np.uint32)
        same_q = got_q.tobytes() == want_q.raw
        same_s = np.array_equal(got_s.view(np.uint32), want_s_bits)
        label = f"requantize N={n:3d} K={k:4d}"
        if same_q and same_s:
            print(f"ok   {label}  {n * k} int8 values and {n} scales identical")
        else:
            bad_q = np.flatnonzero(got_q.reshape(-1) != np.frombuffer(want_q.raw, np.int8))
            print(f"FAIL {label}: {bad_q.size} int8 values differ (first at {bad_q[:6].tolist()}), scales equal={same_s}")
            failures += 1
    return failures


def recipes():
    yield "dotprod", None
    yield "i8mm", None
    yield "sve", None
    for svl in SVL_BITS:
        yield "sme", svl


def verify_packing(tyle, rng) -> int:
    ref = build_packer()
    run, get_size = getattr(ref, f"kai_run_{SYMBOL}"), getattr(ref, f"kai_get_rhs_packed_size_{SYMBOL}")
    params = PackParams(1, 1.0)  # what llama.cpp passes: lhs_zero_point = 1, scale_multiplier = 1.0f
    failures = 0
    for name, svl in recipes():
        r = tyle.q8_recipe(name, svl)
        tag = name if svl is None else f"{name} SVL={svl:4d}"
        for n, k in [(r.nr, 32), (r.nr * 2, 96), (r.nr + 1, 64), (r.nr * 2 + 3, 32), (1, 32), (5, 128)]:
            raw = random_q8_0(rng, n, k)
            qdata, scales = tyle.requantize_q8_0_per_channel(raw, n, k)  # step 1 is verified separately above
            want_size = get_size(n, k, r.nr, r.kr, r.sr)
            out = ctypes.create_string_buffer(want_size)
            q_buf = np.ascontiguousarray(qdata)
            s_buf = np.ascontiguousarray(scales)
            run(1, n, k, r.nr, r.kr, r.sr, q_buf.ctypes.data, None, s_buf.ctypes.data, out, 0, ctypes.byref(params))
            got = tyle.pack_q8_0_kleidiai(raw, n, k, name, svl)
            label = f"pack {tag:14s} nr={r.nr:3d} kr={r.kr} N={n:3d} K={k:4d}"
            if got.nbytes != want_size or tyle.q8_packed_size(n, k, r) != want_size:
                print(f"FAIL {label}: size tyle={got.nbytes}/{tyle.q8_packed_size(n, k, r)} kleidiai={want_size}")
                failures += 1
            elif got.tobytes() == out.raw:
                print(f"ok   {label}  {want_size} bytes identical")
            else:
                bad = np.flatnonzero(got.reshape(-1) != np.frombuffer(out.raw, np.uint8))
                print(f"FAIL {label}: {bad.size} bytes differ, first at {bad[:8].tolist()}")
                failures += 1
    return failures


def main() -> int:
    sys.path.insert(0, str(ROOT))
    import tyle

    rng = np.random.default_rng(12345)
    failures = verify_requantization(tyle, rng) + verify_packing(tyle, rng)
    print("ALL MATCH" if not failures else f"{failures} FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
