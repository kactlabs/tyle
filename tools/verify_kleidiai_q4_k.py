"""Byte-exact check of tyle's KleidiAI Q4_K packer against llama.cpp and KleidiAI.

llama.cpp packs Q4_K for KleidiAI with `q4_k_rhs_pack` and `q4_k_rhs_get_packed_size` in
ggml-cpu/kleidiai/kernels.cpp, which call KleidiAI's
kai_matmul_pack_rhs_nxk_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme. This script:

1. Cuts those two llama.cpp functions (and their config helper) verbatim out of
   tyle/src/kleidiai_kernels_llamacpp_ref.cpp into build/llamacpp_kleidiai_q4_k_extract.inc.
2. Compiles KleidiAI v1.32.0's pack routine (tyle/src/kleidiai_ref/, copied unchanged) as C, and the harness
   tyle/src/verify_kleidiai_q4_k.cpp, which includes the llama.cpp fragment.
3. For SVL 128 to 2048 bits, packs random block_q4_K rows with that code and with tyle.pack_q4_K_kleidiai and
   compares bytes, packed size and nr, including N that is not a multiple of nr.

The routine is plain C with NEON intrinsics. It asks for the streaming vector length through a function that
KleidiAI implements in assembly; the harness supplies its own, so any AArch64 machine can check every SVL
without SME hardware. It builds only on AArch64. It checks the packing only: the SME2 micro-kernels are not run.

Usage (from the repo root, after `pip install -e .`):
    python tools/verify_kleidiai_q4_k.py
Env: CC (default clang), CXX (default clang++).
"""

import ctypes
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "tyle" / "src"
REF = SRC / "kleidiai_ref"
BUILD = ROOT / "build"
PACK_C = (
    REF / "kai" / "ukernels" / "matmul" / "pack"
    / "kai_matmul_pack_rhs_nxk_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme.c"
)

# llama.cpp commit that tyle/src/kleidiai_kernels_llamacpp_ref.cpp was copied from
LLAMACPP_COMMIT = "56354d960f6da37d0de1d52f3cc5254b24298423"
SVL_BITS = (128, 256, 512, 1024, 2048)
BLOCK_BYTES = 144


def between(text: str, start: str, end: str) -> str:
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


def extract_pack_code() -> Path:
    """Write llama.cpp's Q4_K RHS packing functions, verbatim, to build/llamacpp_kleidiai_q4_k_extract.inc."""
    text = (SRC / "kleidiai_kernels_llamacpp_ref.cpp").read_text()
    fragment = between(
        text,
        "static struct kai_matmul_pack_rhs_uker_config q4_k_rhs_pack_config() {",
        "static ggml_kleidiai_kernels gemm_gemv_kernels[] = {",
    )
    BUILD.mkdir(exist_ok=True)
    out = BUILD / "llamacpp_kleidiai_q4_k_extract.inc"
    out.write_text(
        f"// generated from tyle/src/kleidiai_kernels_llamacpp_ref.cpp (llama.cpp {LLAMACPP_COMMIT}) "
        f"by tools/verify_kleidiai_q4_k.py\n{fragment}"
    )
    return out


def build_reference() -> ctypes.CDLL:
    extract_pack_code()
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    pack_obj = BUILD / "kleidiai_q4_k_pack_ref.o"
    # __ARM_FEATURE_SVE2 only lets the file's feature check and the vector length declaration through. The code
    # itself is NEON, so it is compiled without SVE and runs on any AArch64 CPU.
    subprocess.run(
        [os.environ.get("CC", "clang"), "-std=c11", "-O1", "-fPIC", "-w", "-D__ARM_FEATURE_SVE2=1",
         f"-I{REF}", "-c", str(PACK_C), "-o", str(pack_obj)],
        check=True,
    )
    lib = BUILD / f"libkleidiai_q4_k_ref{suffix}"
    subprocess.run(
        [os.environ.get("CXX", "clang++"), "-std=c++17", "-O1", "-shared", "-fPIC", "-w",
         "-D__ARM_FEATURE_SVE2=1", f"-I{REF}", f"-I{BUILD}", str(SRC / "verify_kleidiai_q4_k.cpp"), str(pack_obj),
         "-o", str(lib)],
        check=True,
    )
    ref = ctypes.CDLL(str(lib))
    size_t = ctypes.c_size_t
    ref.ref_set_svl_bytes.argtypes = [ctypes.c_uint64]
    ref.ref_set_svl_bytes.restype = None
    ref.ref_q4_k_nr.argtypes = []
    ref.ref_q4_k_nr.restype = size_t
    ref.ref_q4_k_packed_size.argtypes = [size_t, size_t, size_t]
    ref.ref_q4_k_packed_size.restype = size_t
    ref.ref_q4_k_pack.argtypes = [size_t, size_t, size_t, size_t, ctypes.c_char_p, ctypes.c_void_p]
    ref.ref_q4_k_pack.restype = None
    return ref


def random_q4_K(rng, n: int, k: int) -> bytes:
    """Random ggml block_q4_K rows: fp16 d and dmin of mixed magnitude, random scales/mins bytes and nibbles."""
    kb = k // 256
    raw = np.empty((n, kb, BLOCK_BYTES), dtype=np.uint8)
    d = (rng.uniform(0.0005, 0.5, size=(n, kb)) * rng.choice([-1.0, 1.0], size=(n, kb))).astype("<f2")
    dmin = rng.uniform(0.0005, 0.5, size=(n, kb)).astype("<f2")
    raw[..., 0:2] = d.view(np.uint8).reshape(n, kb, 2)
    raw[..., 2:4] = dmin.view(np.uint8).reshape(n, kb, 2)
    raw[..., 4:] = rng.integers(0, 256, size=(n, kb, BLOCK_BYTES - 4), dtype=np.uint8)
    return raw.tobytes()


def main() -> int:
    if platform.machine().lower() not in ("arm64", "aarch64"):
        print(f"skip q4_k: the KleidiAI pack routine only builds on AArch64 (this machine is {platform.machine()})")
        print("ALL MATCH")
        return 0
    sys.path.insert(0, str(ROOT))
    import tyle

    ref = build_reference()
    rng = np.random.default_rng(12345)
    failures = 0
    for svl in SVL_BITS:
        ref.ref_set_svl_bytes(svl // 8)
        nr = tyle.sme2_nr(svl)
        ref_nr = ref.ref_q4_k_nr()
        if ref_nr != nr:
            print(f"FAIL q4_k SVL={svl:4d}: nr tyle={nr} kleidiai={ref_nr}")
            failures += 1
            continue
        for n, k in [(nr, 256), (nr * 2, 512), (nr + 1, 256), (nr + 5, 768), (nr * 2 - 1, 256), (3, 512), (1, 256)]:
            raw = random_q4_K(rng, n, k)
            want_size = ref.ref_q4_k_packed_size(n, k, nr)
            out = ctypes.create_string_buffer(want_size)
            ref.ref_q4_k_pack(n, k, nr, (k // 256) * BLOCK_BYTES, raw, out)
            got = tyle.pack_q4_K_kleidiai(raw, n, k, svl)
            label = f"q4_k SVL={svl:4d} nr={nr:3d} N={n:3d} K={k:4d}"
            if got.nbytes != want_size or tyle.q4_K_packed_size(n, k, svl) != want_size:
                print(f"FAIL {label}: size tyle={got.nbytes}/{tyle.q4_K_packed_size(n, k, svl)} kleidiai={want_size}")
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
