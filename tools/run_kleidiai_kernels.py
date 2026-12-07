"""Run real KleidiAI SME2 micro-kernels on weights packed by tyle, and check the results.

The verify_* tools prove that tyle's packed bytes equal llama.cpp's and KleidiAI's. This one goes one step
further: it executes KleidiAI's own matmul kernels on tyle's bytes and compares the output vector with a
reference computed in numpy from the original ggml blocks.

1. Downloads the KleidiAI v1.32.0 source archive into build/ (or uses KLEIDIAI_SRC) and checks the MD5 that
   llama.cpp pins. The kernels are compiled from it unchanged.
2. Compiles tyle/src/run_kleidiai_kernels.c with those kernels for SME2.
3. For each kernel: packs random ggml weights with tyle, runs y = W x with the kernel, and compares y with
   - an exact model of the kernel's arithmetic (same activation quantization, same integer dot products):
     relative error must stay below 1e-5, which only float summation order can explain, and
   - the plain float product of the dequantized weights and x, as a sanity bound.
   A negative control packs the weights with two rows swapped and must fail the exact comparison, which shows
   the check can see a wrong layout.

Needs an AArch64 CPU with SME2 (for example Apple M4, or Linux with `sme2` in /proc/cpuinfo); otherwise the
script prints a skip line and exits 0.

Usage (from the repo root, after `pip install -e .`):
    python tools/run_kleidiai_kernels.py
Env: KLEIDIAI_SRC (unpacked kleidiai-v1.32.0 directory), CC (default clang).
"""

import ctypes
import hashlib
import os
import platform
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "tyle" / "src"
BUILD = ROOT / "build"

KLEIDIAI_VERSION = "v1.32.0"
KLEIDIAI_URL = f"https://github.com/ARM-software/kleidiai/releases/download/{KLEIDIAI_VERSION}/kleidiai-{KLEIDIAI_VERSION}-src.tar.gz"
KLEIDIAI_MD5 = "05f1953428ffe8e8c7f585dc6d508887"  # the hash llama.cpp's CMakeLists.txt pins for this archive

EXACT_TOLERANCE = 1e-5  # relative: float summation order only
FLOAT_TOLERANCE = 2e-2  # relative: int8 activation quantization against a pure float product

KERNEL_SOURCES = [
    "kai/kai_common_sme_asm.S",
    # Q4_0
    "kai/ukernels/matmul/matmul_clamp_f32_qsi8d32p_qsi4c32p/kai_matmul_clamp_f32_qsi8d32p1x4_qsi4c32p4vlx4_1x4vl_sme2_sdot.c",
    "kai/ukernels/matmul/pack/kai_lhs_quant_pack_qsi8d32p_f32_neon.c",
    # Q8_0 and Q6_K
    "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi8cxp/kai_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4vlx4_1x4vl_sme2_dot.c",
    "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi8cxp/kai_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4vlx4_1x4vl_sme2_dot_asm.S",
    "kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.c",
    # Q4_K
    "kai/ukernels/matmul/matmul_clamp_f32_qsi8d32p_qai4c32p/kai_matmul_clamp_f32_qsi8d32p1x4_qai4c32p16vsx4s1s0sf16_1x16vs_sme2_dot.c",
    "kai/ukernels/matmul/matmul_clamp_f32_qsi8d32p_qai4c32p/kai_matmul_clamp_f32_qsi8d32p1x4_qai4c32p16vsx4s1s0sf16_1x16vs_sme2_dot_asm.S",
    "kai/ukernels/matmul/pack/kai_matmul_pack_lhs_mxk_qsi8d32p1x4sf16_f32_neon.c",
]


def has_sme2() -> bool:
    if platform.machine().lower() not in ("arm64", "aarch64"):
        return False
    if sys.platform == "darwin":
        r = subprocess.run(["sysctl", "-n", "hw.optional.arm.FEAT_SME2"], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL)
        return r.returncode == 0 and r.stdout.strip() == "1"
    try:
        return any(line.startswith("Features") and " sme2" in line for line in Path("/proc/cpuinfo").read_text().splitlines())
    except OSError:
        return False


def kleidiai_source() -> Path:
    env = os.environ.get("KLEIDIAI_SRC")
    if env:
        return Path(env)
    target = BUILD / f"kleidiai-{KLEIDIAI_VERSION}"
    if target.exists():
        return target
    BUILD.mkdir(exist_ok=True)
    archive = BUILD / f"kleidiai-{KLEIDIAI_VERSION}-src.tar.gz"
    if not archive.exists():
        urllib.request.urlretrieve(KLEIDIAI_URL, archive)
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != KLEIDIAI_MD5:
        raise SystemExit(f"{archive} has MD5 {digest}, expected {KLEIDIAI_MD5}")
    with tarfile.open(archive) as tar:
        tar.extractall(BUILD, filter="data")
    if not target.exists():
        raise SystemExit(f"{archive} did not unpack to {target}")
    return target


# CPUs such as Apple M4 execute SVE instructions only in streaming mode, so ordinary C code must not contain any.
# The micro-kernels need SVE2/SME2 enabled for their streaming-mode assembly, so they are compiled with it, but
# with auto-vectorization off so the compiler adds no SVE of its own. Everything else is plain NEON.
KERNEL_FLAGS = ["-march=armv9.2-a+sme2", "-fno-vectorize", "-fno-slp-vectorize"]
NEON_FLAGS = ["-march=armv8.6-a+fp16+dotprod+i8mm"]


def build_library(kai: Path) -> ctypes.CDLL:
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib = BUILD / f"libtyle_kleidiai_kernels{suffix}"
    obj_dir = BUILD / "kleidiai_kernel_objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    cc = os.environ.get("CC", "clang")
    objects = []
    sources = [(SRC / "run_kleidiai_kernels.c", NEON_FLAGS)]
    for s in KERNEL_SOURCES:
        is_kernel = "/matmul_clamp_" in s or s.endswith("kai_common_sme_asm.S")
        sources.append((kai / s, KERNEL_FLAGS if is_kernel else NEON_FLAGS))
    for path, flags in sources:
        obj = obj_dir / (path.name + ".o")
        std = [] if path.suffix == ".S" else ["-std=c11"]
        subprocess.run([cc, *std, "-O2", "-fPIC", "-w", *flags, f"-I{kai}", "-c", str(path), "-o", str(obj)],
                       check=True, stdin=subprocess.DEVNULL)
        objects.append(str(obj))
    subprocess.run([cc, "-shared", "-o", str(lib), *objects], check=True, stdin=subprocess.DEVNULL)
    ref = ctypes.CDLL(str(lib))
    ref.tyle_svl_bytes.restype = ctypes.c_uint64
    for name in ("tyle_gemv_q4_0_sme2", "tyle_gemv_q8_sme2", "tyle_gemv_q4_k_sme2"):
        fn = getattr(ref, name)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        getattr(ref, name + "_nr").restype = ctypes.c_size_t
    ref.tyle_gemv_q8_sme2_kr.restype = ctypes.c_size_t
    return ref


# ---- references ---------------------------------------------------------------------------------------

def fp16_bytes_to_f32(b: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(b).view("<f2").astype(np.float32)


def quantize_activation_q8_32(x: np.ndarray):
    """kai_lhs_quant_pack_qsi8d32p_f32_neon: per 32 values sf = amax/127 (stored fp16), q = roundf(x / sf)."""
    blocks = x.astype(np.float32).reshape(-1, 32)
    amax = np.abs(blocks).max(axis=1)
    sf = (amax / np.float32(127)).astype(np.float32)
    inv = np.zeros_like(sf)
    np.divide(np.float32(1), sf, out=inv, where=sf != 0)
    scaled = (blocks * inv[:, None]).astype(np.float64)
    q = (np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)).astype(np.int32)  # roundf: half away from zero
    return q, sf.astype(np.float16).astype(np.float32)


def q4_0_reference(blocks: np.ndarray, x: np.ndarray):
    """(exact model of the SME2 Q4_0 kernel, plain float product). blocks: uint8 (N, KB, 18)."""
    d = fp16_bytes_to_f32(blocks[..., :2]).reshape(blocks.shape[:2])  # (N, KB)
    qs = blocks[..., 2:]
    w = np.concatenate([qs & 0x0F, qs >> 4], axis=-1).astype(np.int32) - 8  # (N, KB, 32): ggml order
    xq, sx = quantize_activation_q8_32(x)  # (KB, 32), (KB,)
    dots = np.einsum("nbi,bi->nb", w, xq).astype(np.float64)  # exact integers
    exact = (dots * d.astype(np.float64) * sx.astype(np.float64)[None, :]).sum(axis=1)
    plain = (w.astype(np.float64) * d[..., None]).reshape(w.shape[0], -1) @ x.astype(np.float64)
    return exact, plain


def round_half_away(v: np.ndarray) -> np.ndarray:
    """C roundf / NEON vcvta: round to nearest, ties away from zero."""
    v = v.astype(np.float64)
    return (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int64)


def quantize_activation_qai8dx(x: np.ndarray):
    """kai_lhs_quant_pack_qai8dxp_f32 for one row, kr/sr = 4: asymmetric int8 with a per-row zero point.

    Returns (q int64 (K,), zero_point, recip_scale float32).
    """
    f32 = np.float32
    x = x.astype(f32)
    rmin = min(f32(0), f32(x.min()))
    rmax = max(f32(0), f32(x.max()))
    scale = f32(1) if rmin == rmax else f32(f32(255) / f32(rmax - rmin))
    recip = f32(1) / scale if scale else f32(0)
    descaled_min, descaled_max = f32(rmin * scale), f32(rmax * scale)
    if f32(f32(-128) + descaled_min) + f32(f32(127) + descaled_max) > 0:
        zero_point = f32(f32(-128) - descaled_min)
    else:
        zero_point = f32(f32(127) - descaled_max)
    zero_point = min(max(zero_point, f32(-128)), f32(127))
    nudged = int(np.rint(zero_point))  # rintf: ties to even
    q = np.clip(round_half_away(x * scale) + nudged, -128, 127)
    return q, nudged, recip


def quantize_activation_qsi8d32_sf16(x: np.ndarray):
    """kai_matmul_pack_lhs_mxk_qsi8d32p1x4sf16_f32_neon: per 32 values q = vcvtn(x * 127/amax) (ties to even),
    with the dequantization scale and the dequantized block sum both stored as fp16.

    Returns (q int64 (KB, 32), scale float32 (KB,), block_sum float32 (KB,)).
    """
    f32 = np.float32
    blocks = x.astype(f32).reshape(-1, 32)
    amax = np.abs(blocks).max(axis=1)
    qscale = np.zeros_like(amax)
    np.divide(f32(127), amax, out=qscale, where=amax != 0)
    dscale = np.zeros_like(amax)
    np.divide(f32(1), qscale, out=dscale, where=qscale != 0)
    q = np.clip(np.rint(blocks * qscale[:, None]).astype(np.int64), -128, 127)
    block_sum = (q.sum(axis=1).astype(f32) * dscale).astype(np.float16).astype(f32)
    return q, dscale.astype(np.float16).astype(f32), block_sum


def q4_0_reference(blocks: np.ndarray, x: np.ndarray):
    """(exact model of the SME2 Q4_0 kernel, plain float product). blocks: uint8 (N, KB, 18)."""
    d = fp16_bytes_to_f32(blocks[..., :2]).reshape(blocks.shape[:2])  # (N, KB)
    qs = blocks[..., 2:]
    w = np.concatenate([qs & 0x0F, qs >> 4], axis=-1).astype(np.int32) - 8  # (N, KB, 32): ggml order
    xq, sx = quantize_activation_q8_32(x)  # (KB, 32), (KB,)
    dots = np.einsum("nbi,bi->nb", w, xq).astype(np.float64)  # exact integers
    exact = (dots * d.astype(np.float64) * sx.astype(np.float64)[None, :]).sum(axis=1)
    plain = (w.astype(np.float64) * d[..., None]).reshape(w.shape[0], -1) @ x.astype(np.float64)
    return exact, plain


def int8_per_row_exact(qdata: np.ndarray, scales: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Exact model of the SME2 qai8dxp x qsi8cxp kernel: y = w_scale * x_recip * sum(q_w * (q_x - zp))."""
    q, zero_point, recip = quantize_activation_qai8dx(x)
    dots = qdata.astype(np.int64) @ (q - zero_point)  # exact integers
    return scales.astype(np.float64) * float(recip) * dots.astype(np.float64)


def q8_0_reference(tyle, blocks: np.ndarray, x: np.ndarray):
    n, kb, _ = blocks.shape
    qdata, scales = tyle.requantize_q8_0_per_channel(blocks, n, kb * 32)
    d = fp16_bytes_to_f32(blocks[..., :2]).reshape(n, kb)
    w = (np.ascontiguousarray(blocks[..., 2:]).view(np.int8).astype(np.float64) * d[..., None]).reshape(n, -1)
    return int8_per_row_exact(qdata, scales, x), w @ x.astype(np.float64)


def q6_K_reference(tyle, blocks: np.ndarray, x: np.ndarray):
    n, kb, _ = blocks.shape
    qdata, scales = tyle.requantize_q6_K_per_channel(blocks, n, kb * 256)
    w = tyle.dequantize_q6_K(blocks, n, kb * 256).astype(np.float64)
    return int8_per_row_exact(qdata, scales, x), w @ x.astype(np.float64)


def q4_K_reference(blocks: np.ndarray, x: np.ndarray):
    """Exact model of the SME2 Q4_K kernel, and the plain float product of the dequantized Q4_K weights.

    Weight w of sub-block b is s_b * w4 + o_b, with s_b = fp16(d * scale6) and o_b = fp16(-(dmin * min6)) as packed.
    """
    from tyle.kleidiai_q4k import _decode_scales_and_mins

    n, kb, _ = blocks.shape
    f32 = np.float32
    d = fp16_bytes_to_f32(blocks[..., 0:2]).reshape(n, kb)
    dmin = fp16_bytes_to_f32(blocks[..., 2:4]).reshape(n, kb)
    scale6, min6 = _decode_scales_and_mins(blocks[..., 4:16])  # (N, KB, 8)
    qs = blocks[..., 16:].reshape(n, kb, 4, 32)
    w4 = np.stack([qs & 0x0F, qs >> 4], axis=3).reshape(n, kb * 8, 32).astype(np.int64)  # sub-block order
    s = (d[..., None] * scale6.astype(f32)).astype(np.float16).astype(np.float64).reshape(n, kb * 8)
    o = (-(dmin[..., None] * min6.astype(f32))).astype(np.float16).astype(np.float64).reshape(n, kb * 8)
    xq, sx, xsum = quantize_activation_qsi8d32_sf16(x)
    dots = np.einsum("nbi,bi->nb", w4, xq).astype(np.float64)
    exact = (s * sx.astype(np.float64) * dots + o * xsum.astype(np.float64)).sum(axis=1)
    s_exact = (d.astype(np.float64)[..., None] * scale6).reshape(n, kb * 8)
    o_exact = -(dmin.astype(np.float64)[..., None] * min6).reshape(n, kb * 8)
    w = (s_exact[..., None] * w4 + o_exact[..., None]).reshape(n, -1)
    return exact, w @ x.astype(np.float64)


def relative_error(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-30))


# ---- random ggml blocks -------------------------------------------------------------------------------

def random_q4_0(rng, n: int, k: int) -> np.ndarray:
    kb = k // 32
    raw = np.empty((n, kb, 18), dtype=np.uint8)
    d = (rng.uniform(0.001, 0.1, size=(n, kb)) * rng.choice([-1.0, 1.0], size=(n, kb))).astype("<f2")
    raw[..., :2] = d.view(np.uint8).reshape(n, kb, 2)
    raw[..., 2:] = rng.integers(0, 256, size=(n, kb, 16), dtype=np.uint8)
    return raw


def random_q8_0(rng, n: int, k: int) -> np.ndarray:
    kb = k // 32
    raw = np.empty((n, kb, 34), dtype=np.uint8)
    d = rng.uniform(0.001, 0.02, size=(n, kb)).astype("<f2")  # similar magnitudes, as in a real weight row
    raw[..., :2] = d.view(np.uint8).reshape(n, kb, 2)
    raw[..., 2:] = rng.integers(-127, 128, size=(n, kb, 32), dtype=np.int8).view(np.uint8)
    return raw


def random_q6_K(rng, n: int, k: int) -> np.ndarray:
    kb = k // 256
    raw = np.empty((n, kb, 210), dtype=np.uint8)
    raw[..., :192] = rng.integers(0, 256, size=(n, kb, 192), dtype=np.uint8)
    raw[..., 192:208] = rng.integers(16, 64, size=(n, kb, 16), dtype=np.int8).view(np.uint8)
    raw[..., 208:210] = rng.uniform(0.0005, 0.002, size=(n, kb)).astype("<f2").view(np.uint8).reshape(n, kb, 2)
    return raw


def random_q4_K(rng, n: int, k: int) -> np.ndarray:
    kb = k // 256
    raw = np.empty((n, kb, 144), dtype=np.uint8)
    raw[..., 0:2] = rng.uniform(0.0005, 0.005, size=(n, kb)).astype("<f2").view(np.uint8).reshape(n, kb, 2)
    raw[..., 2:4] = rng.uniform(0.0005, 0.005, size=(n, kb)).astype("<f2").view(np.uint8).reshape(n, kb, 2)
    raw[..., 4:] = rng.integers(0, 256, size=(n, kb, 140), dtype=np.uint8)
    return raw


# ---- kernel runs ---------------------------------------------------------------------------------------

def run_kernel(fn, packed: np.ndarray, n: int, k: int, x: np.ndarray) -> np.ndarray:
    packed = np.ascontiguousarray(packed)
    y = np.zeros(n, dtype=np.float32)
    if fn(packed.ctypes.data, n, k, x.ctypes.data, y.ctypes.data) != 0:
        raise SystemExit("activation buffer allocation failed")
    return y.astype(np.float64)


def check_kernel(name: str, nr: int, cases, make_blocks, pack, kernel, reference, rng) -> int:
    """Run `kernel` on tyle-packed weights for each (n, k) and compare with `reference`.

    Also packs the weights with rows 0 and 1 swapped: that output must be far from the exact model.
    """
    failures = 0
    for n, k in cases:
        blocks = make_blocks(rng, n, k)
        x = rng.standard_normal(k).astype(np.float32)
        exact, plain = reference(blocks, x)
        y = run_kernel(kernel, pack(blocks, n, k), n, k, x)
        swapped = blocks.copy()
        swapped[[0, 1]] = swapped[[1, 0]]
        y_control = run_kernel(kernel, pack(swapped, n, k), n, k, x)
        e_exact, e_plain, e_control = relative_error(y, exact), relative_error(y, plain), relative_error(y_control, exact)
        ok = e_exact < EXACT_TOLERANCE and e_plain < FLOAT_TOLERANCE and e_control > 100 * EXACT_TOLERANCE
        print(f"{'ok  ' if ok else 'FAIL'} {name} nr={nr} N={n:3d} K={k:4d}  err vs exact model {e_exact:.1e}, "
              f"vs float {e_plain:.1e}, swapped-rows control {e_control:.1e}")
        failures += not ok
    return failures


def main() -> int:
    if not has_sme2():
        print(f"skip: this CPU has no SME2 ({platform.machine()}, {sys.platform})")
        return 0
    sys.path.insert(0, str(ROOT))
    import tyle

    ref = build_library(kleidiai_source())
    svl = int(ref.tyle_svl_bytes()) * 8
    print(f"cpu  SME2, streaming vector length {svl} bits")
    rng = np.random.default_rng(12345)
    failures = 0

    # Every kernel's nr (and kr for the int8 one) must equal what tyle packs for this SVL.
    q8_recipe = tyle.q8_recipe("sme", svl)
    expected = {
        "q4_0": (ref.tyle_gemv_q4_0_sme2_nr(), tyle.sme2_nr(svl)),
        "q8": (ref.tyle_gemv_q8_sme2_nr(), q8_recipe.nr),
        "q8 kr": (ref.tyle_gemv_q8_sme2_kr(), q8_recipe.kr),
        "q4_K": (ref.tyle_gemv_q4_k_sme2_nr(), tyle.sme2_nr(svl)),
    }
    for what, (kernel_value, tyle_value) in expected.items():
        if kernel_value != tyle_value:
            print(f"FAIL {what}: kernel {kernel_value}, tyle {tyle_value}")
            failures += 1
    if failures:
        print(f"{failures} FAILURES")
        return 1

    nr = tyle.sme2_nr(svl)
    failures += check_kernel(
        f"q4_0 sme2 SVL={svl}", nr, [(nr, 256), (nr * 2 + 3, 512), (7, 1024), (nr + 1, 4096)], random_q4_0,
        lambda b, n, k: tyle.pack_q4_0_kleidiai_sme2(b, n, k, svl), ref.tyle_gemv_q4_0_sme2, q4_0_reference, rng,
    )
    failures += check_kernel(
        f"q8_0 sme  SVL={svl}", q8_recipe.nr, [(q8_recipe.nr, 256), (q8_recipe.nr * 2 + 3, 512), (7, 1024)],
        random_q8_0, lambda b, n, k: tyle.pack_q8_0_kleidiai(b, n, k, "sme", svl), ref.tyle_gemv_q8_sme2,
        lambda b, x: q8_0_reference(tyle, b, x), rng,
    )
    failures += check_kernel(
        f"q6_K sme  SVL={svl}", q8_recipe.nr, [(q8_recipe.nr, 256), (q8_recipe.nr + 5, 512), (7, 1024)],
        random_q6_K, lambda b, n, k: tyle.pack_q6_K_kleidiai(b, n, k, "sme", svl), ref.tyle_gemv_q8_sme2,
        lambda b, x: q6_K_reference(tyle, b, x), rng,
    )
    failures += check_kernel(
        f"q4_K sme2 SVL={svl}", nr, [(nr, 256), (nr * 2 + 3, 512), (7, 1024), (nr + 1, 4096)], random_q4_K,
        lambda b, n, k: tyle.pack_q4_K_kleidiai(b, n, k, svl), ref.tyle_gemv_q4_k_sme2, q4_K_reference, rng,
    )
    print("ALL PASS" if not failures else f"{failures} FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
