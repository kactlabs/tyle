"""Byte-exact check of tyle's KleidiAI Q8_0 and Q6_K packers against llama.cpp and KleidiAI.

llama.cpp prepares Q8_0 and Q6_K weights for KleidiAI in two steps, and each is checked against the original code:

1. Requantization. The loop that turns block_q8_0 or block_q6_K rows into per-row int8 data and one float scale
   per row is cut verbatim out of tyle/src/kleidiai_llamacpp_ref.cpp (llama.cpp ggml-cpu/kleidiai/kleidiai.cpp),
   compiled with tyle/src/verify_kleidiai_q8.cpp, and compared with tyle.requantize_q8_0_per_channel and
   tyle.requantize_q6_K_per_channel (int8 data and the float scale bits). For Q6_K the loop calls ggml's
   dequantize_row_q6_K, cut verbatim out of tyle/src/ggml_quants_ref.c (ggml-quants.c); tyle.dequantize_q6_K is
   compared with it on the float32 bits.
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


def extract_dequantize_q6_K() -> Path:
    """Write ggml's dequantize_row_q6_K, verbatim, to build/ggml_quants_dequantize_q6_K_extract.inc."""
    text = (SRC / "ggml_quants_ref.c").read_text()
    function = between(text, "void dequantize_row_q6_K(", "static void quantize_row_q6_K_impl")
    BUILD.mkdir(exist_ok=True)
    out = BUILD / "ggml_quants_dequantize_q6_K_extract.inc"
    out.write_text(
        f"// generated from tyle/src/ggml_quants_ref.c (llama.cpp {LLAMACPP_COMMIT}) by tools/verify_kleidiai_q8.py\n"
        f"{function}"
    )
    return out


def shared_suffix() -> str:
    return ".dylib" if sys.platform == "darwin" else ".so"


def build_requantizer() -> ctypes.CDLL:
    extract_requantize_code()
    extract_dequantize_q6_K()
    lib = BUILD / f"libllamacpp_kleidiai_q8_ref{shared_suffix()}"
    cmd = [
        os.environ.get("CXX", "clang++"), "-std=c++17", "-O1", "-shared", "-fPIC", "-w",
        f"-I{SRC}", f"-I{BUILD}", str(SRC / "verify_kleidiai_q8.cpp"), "-o", str(lib),
    ]
    subprocess.run(cmd, check=True)
    ref = ctypes.CDLL(str(lib))
    for name in ("ref_requantize_q8_0", "ref_requantize_q6_K"):
        fn = getattr(ref, name)
        fn.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = ctypes.c_int
    ref.ref_dequantize_q6_K.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    ref.ref_dequantize_q6_K.restype = None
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


def random_q6_K(rng, n: int, k: int, zero_rows=()) -> bytes:
    """Random ggml block_q6_K rows (210 B: ql[128], qh[64], int8 scales[16], fp16 d)."""
    kb = k // 256
    raw = np.empty((n, kb, 210), dtype=np.uint8)
    raw[..., :192] = rng.integers(0, 256, size=(n, kb, 192), dtype=np.uint8)
    raw[..., 192:208] = rng.integers(-128, 128, size=(n, kb, 16), dtype=np.int8).view(np.uint8)
    d = (rng.uniform(0.0005, 0.5, size=(n, kb)) * rng.choice([-1.0, 1.0], size=(n, kb))).astype("<f2")
    raw[..., 208:210] = d.view(np.uint8).reshape(n, kb, 2)
    for row in zero_rows:
        raw[row, :, 208:210] = 0  # fp16 zero d: every dequantized value is 0
    return raw.tobytes()


def check_requantization(label: str, got_q, got_s, want_q_raw: bytes, want_s) -> int:
    want_s_bits = np.frombuffer(bytes(want_s), dtype=np.uint32)
    same_q = got_q.tobytes() == want_q_raw
    same_s = np.array_equal(got_s.view(np.uint32), want_s_bits)
    n, k = got_q.shape
    if same_q and same_s:
        print(f"ok   {label}  {n * k} int8 values and {n} scales identical")
        return 0
    bad_q = np.flatnonzero(got_q.reshape(-1) != np.frombuffer(want_q_raw, np.int8))
    print(f"FAIL {label}: {bad_q.size} int8 values differ (first at {bad_q[:6].tolist()}), scales equal={same_s}")
    return 1


def verify_requantization(tyle, rng) -> int:
    ref = build_requantizer()
    failures = 0
    for n, k, zero_rows in [(1, 32, ()), (4, 64, ()), (5, 96, (2,)), (9, 160, ()), (16, 256, (0, 15)), (3, 32, (0, 1, 2))]:
        raw = random_q8_0(rng, n, k, zero_rows)
        want_q = ctypes.create_string_buffer(n * k)
        want_s = (ctypes.c_float * n)()
        ref.ref_requantize_q8_0(raw, n, k, want_q, want_s)
        got_q, got_s = tyle.requantize_q8_0_per_channel(raw, n, k)
        failures += check_requantization(f"requantize q8_0 N={n:3d} K={k:4d}", got_q, got_s, want_q.raw, want_s)
    for n, k, zero_rows in [(1, 256, ()), (4, 256, ()), (5, 512, (2,)), (9, 768, ()), (16, 1024, (0, 15)), (3, 256, (0, 1, 2))]:
        raw = random_q6_K(rng, n, k, zero_rows)
        want_f = (ctypes.c_float * (n * k))()
        ref.ref_dequantize_q6_K(raw, n, k, want_f)
        got_f = tyle.dequantize_q6_K(raw, n, k)
        if got_f.view(np.uint32).tobytes() == bytes(want_f):
            print(f"ok   dequantize q6_K N={n:3d} K={k:4d}  {n * k} float32 values identical")
        else:
            bad = np.flatnonzero(got_f.reshape(-1).view(np.uint32) != np.frombuffer(bytes(want_f), np.uint32))
            print(f"FAIL dequantize q6_K N={n} K={k}: {bad.size} values differ, first at {bad[:6].tolist()}")
            failures += 1
        want_q = ctypes.create_string_buffer(n * k)
        want_s = (ctypes.c_float * n)()
        ref.ref_requantize_q6_K(raw, n, k, want_q, want_s)
        got_q, got_s = tyle.requantize_q6_K_per_channel(raw, n, k)
        failures += check_requantization(f"requantize q6_K N={n:3d} K={k:4d}", got_q, got_s, want_q.raw, want_s)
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
    # (source name, raw block generator, tyle requantizer, tyle packer, K for each of the six N below)
    sources = [
        ("q8_0", random_q8_0, tyle.requantize_q8_0_per_channel, tyle.pack_q8_0_kleidiai, (32, 96, 64, 32, 32, 128)),
        ("q6_K", random_q6_K, tyle.requantize_q6_K_per_channel, tyle.pack_q6_K_kleidiai, (256, 512, 256, 256, 256, 768)),
    ]
    for source, make_raw, requantize, pack, ks in sources:
        for name, svl in recipes():
            r = tyle.q8_recipe(name, svl)
            tag = name if svl is None else f"{name} SVL={svl:4d}"
            for n, k in zip((r.nr, r.nr * 2, r.nr + 1, r.nr * 2 + 3, 1, 5), ks):
                raw = make_raw(rng, n, k)
                qdata, scales = requantize(raw, n, k)  # step 1 is verified separately above
                want_size = get_size(n, k, r.nr, r.kr, r.sr)
                out = ctypes.create_string_buffer(want_size)
                q_buf = np.ascontiguousarray(qdata)
                s_buf = np.ascontiguousarray(scales)
                run(1, n, k, r.nr, r.kr, r.sr, q_buf.ctypes.data, None, s_buf.ctypes.data, out, 0, ctypes.byref(params))
                got = pack(raw, n, k, name, svl)
                label = f"pack {source} {tag:14s} nr={r.nr:3d} kr={r.kr} N={n:3d} K={k:4d}"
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
