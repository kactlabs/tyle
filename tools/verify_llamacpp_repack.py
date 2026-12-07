"""Byte-exact check of tyle's interleaved Q4_0 packer against llama.cpp's own repack code.

1. Cuts make_block_q4_0x4/x8, repack_q4_0_to_q4_0_4_bl/_8_bl and the `block<K, N>` struct out of
   tyle/src/repack_ref.cpp and repack_ref.h verbatim (no retyping).
2. Compiles them with tyle/src/verify_repack.cpp. The code is scalar C++, so it runs natively on any CPU.
3. Repacks the same random ggml Q4_0 blocks with llama.cpp's code and with tyle.pack_q4_0_interleaved
   for the 4x4, 4x8 and 8x8 variants, and compares the bytes.

Usage (from the repo root, after `pip install -e .`):
    python tools/verify_llamacpp_repack.py
Env: CXX (default clang++).
"""

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "tyle" / "src"
BUILD = ROOT / "build"

# llama.cpp commit that tyle/src/repack_ref.cpp and repack_ref.h were copied from
REPACK_REF_COMMIT = "56354d960f6da37d0de1d52f3cc5254b24298423"


def between(text: str, start: str, end: str) -> str:
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


def extract_repack_code() -> Path:
    """Write the verbatim llama.cpp fragments the harness needs to build/llamacpp_repack_extract.inc."""
    cpp = (SRC / "repack_ref.cpp").read_text()
    hdr = (SRC / "repack_ref.h").read_text()
    parts = [
        between(hdr, "template <int K, int N> struct block {", "};") + "};\n",
        "using block_q4_0x4 = block<4, 4>;\nusing block_q4_0x8 = block<4, 8>;\n",
        between(cpp, "static block_q4_0x4 make_block_q4_0x4", "static block_q4_0x16 make_block_q4_0x16"),
        between(cpp, "static int repack_q4_0_to_q4_0_4_bl", "static int repack_q4_K_to_q4_K_8_bl"),
        between(cpp, "static int repack_q4_0_to_q4_0_8_bl", "static int repack_q8_0_to_q8_0_4_bl"),
    ]
    BUILD.mkdir(exist_ok=True)
    out = BUILD / "llamacpp_repack_extract.inc"
    out.write_text(
        f"// generated from tyle/src/repack_ref.* (llama.cpp {REPACK_REF_COMMIT}) by tools/verify_llamacpp_repack.py\n"
        + "\n".join(parts)
    )
    return out


def build_reference() -> ctypes.CDLL:
    extract_repack_code()
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib = BUILD / f"libllamacpp_repack_ref{suffix}"
    cmd = [
        os.environ.get("CXX", "clang++"), "-std=c++17", "-O1", "-shared", "-fPIC", "-w",
        f"-I{SRC}", f"-I{BUILD}", str(SRC / "verify_repack.cpp"), "-o", str(lib),
    ]
    subprocess.run(cmd, check=True)
    ref = ctypes.CDLL(str(lib))
    ref.ref_repack_q4_0.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p,
    ]
    ref.ref_repack_q4_0.restype = ctypes.c_int
    return ref


def main() -> int:
    sys.path.insert(0, str(ROOT))
    import tyle
    from tyle.arm import BLOCK_BYTES, QK4_0, VARIANTS

    ref = build_reference()
    rng = np.random.default_rng(12345)
    failures = 0
    for variant, (rows, inter) in VARIANTS.items():
        tile = tyle.q4_0_tile_bytes(variant)
        for n, kb in [(rows, 1), (rows * 2, 3), (rows * 5, 4)]:
            k = QK4_0 * kb
            raw = rng.integers(0, 256, size=n * kb * BLOCK_BYTES, dtype=np.uint8).tobytes()
            out = ctypes.create_string_buffer(len(raw))
            rc = ref.ref_repack_q4_0(rows, inter, raw, n, k, out)
            if rc != 0:
                print(f"FAIL {variant} N={n} K={k}: llama.cpp returned {rc}")
                failures += 1
                continue
            got = tyle.pack_q4_0_interleaved(raw, n, k, variant)
            if got.shape != (n // rows, kb, tile):
                print(f"FAIL {variant} N={n} K={k}: shape {got.shape}, expected {(n // rows, kb, tile)}")
                failures += 1
                continue
            want = np.frombuffer(out.raw, np.uint8)
            if got.tobytes() == out.raw:
                print(f"ok   {variant} N={n:3d} K={k:4d} block={tile}B  {len(raw)} bytes identical")
            else:
                bad = np.flatnonzero(got.reshape(-1) != want)
                print(f"FAIL {variant} N={n} K={k}: {bad.size} bytes differ, first at {bad[:8].tolist()}")
                failures += 1
    print("ALL MATCH" if not failures else f"{failures} FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
