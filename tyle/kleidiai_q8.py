"""KleidiAI Q8_0 and Q6_K weight packing for Arm CPUs, spec §4.2 (SIMD_BLOCKED).

Port of what llama.cpp does for Q8_0 and Q6_K weights before calling its KleidiAI int8 kernels:

1. Requantize (lossy). KleidiAI's Q8 kernels take one scale per output row, but ggml Q8_0 has one scale per
   32 weights and Q6_K has 6-bit values with 16 sub-block scales. llama.cpp (`kleidiai.cpp`, `repack`)
   dequantizes each row to float32 (Q8_0: `d * q`; Q6_K: ggml `dequantize_row_q6_K`), takes
   `scale = max|value| / 127` over the whole row and re-rounds every value to int8 in [-127, 127].
   `requantize_q8_0_per_channel` and `requantize_q6_K_per_channel` reproduce this in float32, so the result
   differs from the source whenever block scales differ. Q6_K data also grows from 6 to 8 bits per weight.
2. Pack. `kai_run_rhs_pack_nxk_qsi8cxp_qsi8cx_neon` (KleidiAI v1.32.0) with `sr=1` and `lhs_zero_point=1`.
   `pack_qsi8cx` reproduces it. For each group of `nr` rows the packed bytes are

       quants  {K/kr, nr, kr}  int8     kr consecutive weights of one row, rows interleaved
       sums    {nr}            int32    per-row sum of the quants (times lhs_zero_point)
       scales  {nr}            float32  per-row scale
       bias    {nr}            float32  zeros (llama.cpp passes no bias)

   If N is not a multiple of `nr`, the missing rows repeat the last row, as in KleidiAI.

Recipes, with the llama.cpp kernel that selects them (all call the same pack function):

    dotprod  nr=4  kr=4   qai8dxp4x4_qsi8cxp4x4
    i8mm     nr=4  kr=8   qai8dxp4x8_qsi8cxp4x8
    sve      nr=8  kr=8   SVE i8mm GEMM and SVE dot GEMV (256-bit SVE: nr must equal the GEMV's nr of 8)
    sme      nr=4*SVL/32, kr=4   qai8dxp1vlx4_qsi8cxp4vlx4, SME and SME2 (same bytes)

The `sve` row follows llama.cpp's `nr == gemv.nr` assertion for SVE Q8. It is read from the adapter table, not
run. The `sme` bytes depend on the CPU's streaming vector length, so the SVL is stored and checked.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from . import constants as C
from .kleidiai import KLEIDIAI_VERSION, sme2_nr
from .layout import layout_extras
from .types import Tensor

QK8_0 = 32
BLOCK_BYTES = 34  # fp16 d + 32 int8
QK_K = 256
Q6_K_BLOCK_BYTES = 210  # 128 B low nibbles + 64 B high bits + 16 int8 scales + fp16 d
PACK_FUNCTION = "kai_run_rhs_pack_nxk_qsi8cxp_qsi8cx_neon"
LHS_ZERO_POINT = 1
SR = 1
SUM_BYTES = 4
SCALE_BYTES = 4
BIAS_BYTES = 4


@dataclass(frozen=True)
class Q8Recipe:
    name: str
    nr: int
    kr: int
    sr: int = SR
    svl_bits: Optional[int] = None  # only for "sme"


_FIXED = {
    "dotprod": Q8Recipe("dotprod", nr=4, kr=4),
    "i8mm": Q8Recipe("i8mm", nr=4, kr=8),
    "sve": Q8Recipe("sve", nr=8, kr=8),
}
RECIPE_NAMES = tuple(_FIXED) + ("sme",)


def q8_recipe(name: str, svl_bits: Optional[int] = None) -> Q8Recipe:
    """Look up a recipe. `svl_bits` is required for "sme" and rejected for the others."""
    if name == "sme":
        if svl_bits is None:
            raise ValueError("recipe 'sme' needs svl_bits")
        return Q8Recipe("sme", nr=sme2_nr(svl_bits), kr=4, svl_bits=svl_bits)
    if name not in _FIXED:
        raise ValueError(f"unknown KleidiAI Q8_0 recipe {name!r}, expected one of {list(RECIPE_NAMES)}")
    if svl_bits is not None:
        raise ValueError(f"svl_bits only applies to recipe 'sme', not {name!r}")
    return _FIXED[name]


def requantize_q8_0_per_channel(blocks, n: int, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """llama.cpp's Q8_0 to per-row int8 conversion for KleidiAI.

    `blocks` holds N rows of K/32 ggml block_q8_0 (fp16 d, 32 int8). Returns (qdata int8 (N, K), scales float32 (N,)).
    """
    if n <= 0 or k <= 0 or k % QK8_0:
        raise ValueError(f"(N, K)=({n}, {k}) must be positive, with K a multiple of {QK8_0}")
    kb = k // QK8_0
    raw = np.frombuffer(blocks, dtype=np.uint8) if not isinstance(blocks, np.ndarray) else blocks.reshape(-1).view(np.uint8)
    if raw.size != n * kb * BLOCK_BYTES:
        raise ValueError(f"q8_0 blocks for (N, K)=({n}, {k}) need {n * kb * BLOCK_BYTES} bytes, got {raw.size}")
    raw = raw.reshape(n, kb, BLOCK_BYTES)
    d = np.ascontiguousarray(raw[..., :2]).view("<f2").reshape(n, kb).astype(np.float32)
    qs = np.ascontiguousarray(raw[..., 2:]).view(np.int8).reshape(n, kb, QK8_0)
    value = (d[..., None] * qs.astype(np.float32)).reshape(n, k)  # float32, as `d * (float) qs`
    return _requantize_rows(value)


def dequantize_q6_K(blocks, n: int, k: int) -> np.ndarray:
    """ggml `dequantize_row_q6_K` for N rows of K/256 block_q6_K (210 bytes each). Returns float32 (N, K)."""
    if n <= 0 or k <= 0 or k % QK_K:
        raise ValueError(f"(N, K)=({n}, {k}) must be positive, with K a multiple of {QK_K}")
    kb = k // QK_K
    raw = np.frombuffer(blocks, dtype=np.uint8) if not isinstance(blocks, np.ndarray) else blocks.reshape(-1).view(np.uint8)
    if raw.size != n * kb * Q6_K_BLOCK_BYTES:
        raise ValueError(f"q6_K blocks for (N, K)=({n}, {k}) need {n * kb * Q6_K_BLOCK_BYTES} bytes, got {raw.size}")
    raw = raw.reshape(n, kb, Q6_K_BLOCK_BYTES)
    ql = raw[..., :128].reshape(n, kb, 2, 64)  # two halves of 128 weights
    qh = raw[..., 128:192].reshape(n, kb, 2, 32)
    sc = np.ascontiguousarray(raw[..., 192:208]).view(np.int8).reshape(n, kb, 2, 8).astype(np.float32)
    d = np.ascontiguousarray(raw[..., 208:210]).view("<f2").reshape(n, kb).astype(np.float32)

    lo, hi = ql[..., :32], ql[..., 32:]  # ql[l] and ql[l + 32]
    q = np.stack(
        [
            (lo & 0xF) | (((qh >> 0) & 3) << 4),
            (hi & 0xF) | (((qh >> 2) & 3) << 4),
            (lo >> 4) | (((qh >> 4) & 3) << 4),
            (hi >> 4) | (((qh >> 6) & 3) << 4),
        ],
        axis=-2,
    ).astype(np.int8) - np.int8(32)  # (n, kb, 2, 4, 32): the four 32-weight groups of each half
    is_ = np.arange(32) // 16  # scale index within a group of 32
    scale_idx = (np.arange(4) * 2)[:, None] + is_[None, :]  # (4, 32): is + 0, 2, 4, 6
    s = sc[:, :, :, scale_idx]  # (n, kb, 2, 4, 32)
    y = (d[:, :, None, None, None] * s) * q.astype(np.float32)  # float32, as `d * sc * q`
    return y.reshape(n, k)


def requantize_q6_K_per_channel(blocks, n: int, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """llama.cpp's Q6_K to per-row int8 conversion for KleidiAI: dequantize, then the same step as Q8_0."""
    return _requantize_rows(dequantize_q6_K(blocks, n, k))


def _requantize_rows(value: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-row int8 requantization of float32 values (N, K), as llama.cpp does for Q8_0 and Q6_K."""
    n, k = value.shape
    max_abs = np.abs(value).max(axis=1)
    scales = np.where(max_abs > 0, max_abs / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    inv = np.zeros(n, dtype=np.float32)
    np.divide(np.float32(1.0), scales, out=inv, where=scales > 0)
    product = (value * inv[:, None]).astype(np.float64)  # float32 product, widened exactly
    rounded = np.sign(product) * np.floor(np.abs(product) + 0.5)  # std::lround: half away from zero
    qdata = np.clip(rounded, -127, 127).astype(np.int8)
    qdata[scales == 0] = 0
    return qdata, scales


def q8_packed_size(n: int, k: int, recipe: Q8Recipe) -> int:
    """Bytes of the packed weights, as `kai_get_rhs_packed_size_...` returns for (n, k, nr, kr, sr)."""
    k_internal = -(-k // 32) * 32
    return -(-n // recipe.nr) * recipe.nr * (k_internal + SCALE_BYTES + SUM_BYTES + BIAS_BYTES)


def pack_qsi8cx(qdata: np.ndarray, scales: np.ndarray, recipe: Q8Recipe) -> np.ndarray:
    """KleidiAI `kai_run_rhs_pack_nxk_qsi8cxp_qsi8cx_neon`: int8 (N, K) and float32 scales (N,) to packed groups.

    Returns uint8 (ceil(N/nr), nr * (K_internal + 12)), K_internal = K rounded up to a multiple of 32.
    """
    if qdata.dtype != np.int8 or qdata.ndim != 2:
        raise ValueError("qdata must be a 2-D int8 array")
    n, k = qdata.shape
    if scales.dtype != np.float32 or scales.shape != (n,):
        raise ValueError(f"scales must be float32 with shape {(n,)}, got {scales.dtype} {scales.shape}")
    if n == 0 or k == 0:
        raise ValueError("qdata must not be empty")
    nr, kr = recipe.nr, recipe.kr
    k_internal = -(-k // 32) * 32
    if k_internal % kr:
        raise ValueError(f"K rounded up to 32 ({k_internal}) must be a multiple of kr={kr}")
    groups = -(-n // nr)
    rows = np.zeros((groups * nr, k_internal), dtype=np.int8)
    rows[:n, :k] = qdata
    rows[n:, :k] = qdata[-1]
    row_scales = np.empty(groups * nr, dtype="<f4")
    row_scales[:n] = scales
    row_scales[n:] = scales[-1]

    quants = rows.reshape(groups, nr, k_internal // kr, kr).transpose(0, 2, 1, 3)  # (G, K/kr, nr, kr)
    sums = (rows.astype(np.int32).sum(axis=1) * LHS_ZERO_POINT).astype("<i4").reshape(groups, nr)

    out = np.zeros((groups, nr * (k_internal + SUM_BYTES + SCALE_BYTES + BIAS_BYTES)), dtype=np.uint8)
    quant_bytes = nr * k_internal
    out[:, :quant_bytes] = quants.reshape(groups, quant_bytes).view(np.uint8)
    out[:, quant_bytes : quant_bytes + nr * SUM_BYTES] = sums.view(np.uint8).reshape(groups, -1)
    out[:, quant_bytes + nr * SUM_BYTES : quant_bytes + nr * (SUM_BYTES + SCALE_BYTES)] = (
        row_scales.reshape(groups, nr).view(np.uint8).reshape(groups, -1)
    )
    return out  # the bias block stays zero


def pack_q8_0_kleidiai(blocks, n: int, k: int, recipe: str, svl_bits: Optional[int] = None) -> np.ndarray:
    """Requantize raw ggml Q8_0 blocks and pack them for a KleidiAI kernel, exactly as llama.cpp does."""
    r = q8_recipe(recipe, svl_bits)
    qdata, scales = requantize_q8_0_per_channel(blocks, n, k)
    return pack_qsi8cx(qdata, scales, r)


def pack_q6_K_kleidiai(blocks, n: int, k: int, recipe: str, svl_bits: Optional[int] = None) -> np.ndarray:
    """Dequantize raw ggml Q6_K blocks, requantize to per-row int8 and pack, exactly as llama.cpp does."""
    r = q8_recipe(recipe, svl_bits)
    qdata, scales = requantize_q6_K_per_channel(blocks, n, k)
    return pack_qsi8cx(qdata, scales, r)


def make_q8_0_kleidiai_tensor(
    name: str,
    blocks,
    n: int,
    k: int,
    recipe: str,
    svl_bits: Optional[int] = None,
    exec_order_index: int = 0,
    gpu_offload_score: int = 0,
) -> Tensor:
    """Build a TYLE tensor holding KleidiAI-packed Q8_0 weights. `dims` is the logical (N, K).

    The tensor is NOT lossless relative to the Q8_0 source: see `requantize_q8_0_per_channel`.
    """
    r = q8_recipe(recipe, svl_bits)
    packed = pack_q8_0_kleidiai(blocks, n, k, recipe, svl_bits)
    return _make_tensor(name, packed, n, k, r, recipe, "q8_0", exec_order_index, gpu_offload_score)


def make_q6_K_kleidiai_tensor(
    name: str,
    blocks,
    n: int,
    k: int,
    recipe: str,
    svl_bits: Optional[int] = None,
    exec_order_index: int = 0,
    gpu_offload_score: int = 0,
) -> Tensor:
    """Build a TYLE tensor holding KleidiAI-packed Q6_K weights. `dims` is the logical (N, K).

    The stored values are per-row int8, not 6-bit: the tensor is larger than the Q6_K source and NOT lossless.
    """
    r = q8_recipe(recipe, svl_bits)
    packed = pack_q6_K_kleidiai(blocks, n, k, recipe, svl_bits)
    return _make_tensor(name, packed, n, k, r, recipe, "q6_K", exec_order_index, gpu_offload_score)


def _make_tensor(
    name: str, packed: np.ndarray, n: int, k: int, r: Q8Recipe, recipe: str, source_quant: str,
    exec_order_index: int, gpu_offload_score: int,
) -> Tensor:
    extras = {
        "kleidiai.source_quant": source_quant,
        "kleidiai.version": KLEIDIAI_VERSION,
        "kleidiai.pack_function": PACK_FUNCTION,
        "kleidiai.recipe": recipe,
        "kleidiai.nr": r.nr,
        "kleidiai.kr": r.kr,
        "kleidiai.sr": r.sr,
        "kleidiai.lhs_zero_point": LHS_ZERO_POINT,
        "kleidiai.requantization": "per_channel_max_abs_127",
        "kleidiai.padding_rows": "repeat_last",
        # one panel = nr rows x K (K rounded up to 32): int8 weights, int32 row sums, float32 scales, float32 bias
        **layout_extras("panel", [
            ("weights", r.nr * (-(-k // 32) * 32)), ("sums", r.nr * SUM_BYTES),
            ("scales", r.nr * SCALE_BYTES), ("bias", r.nr * BIAS_BYTES),
        ]),
    }
    if r.svl_bits is not None:
        extras["kleidiai.svl_bits"] = r.svl_bits
    return Tensor(
        name=name, dims=(n, k), data=packed, encoding=C.ENC_GROUPWISE, quant_bits=8,
        tile_layout=C.LAYOUT_SIMD_BLOCKED, exec_order_index=exec_order_index,
        gpu_offload_score=gpu_offload_score, extras=extras,
    )


def q8_0_kleidiai_view(
    t: Tensor, expected_svl_bits: Optional[int] = None, expected_version: str = KLEIDIAI_VERSION
) -> np.ndarray:
    """Reshape a loaded KleidiAI Q8_0 tensor to (ceil(N/nr), nr * (K + 12)), zero-copy.

    For the "sme" recipe `expected_svl_bits` is the streaming vector length of the running CPU, and a different
    stored value is rejected. A different KleidiAI version is rejected for every recipe.
    """
    return _view(t, "q8_0", "Q8_0", expected_svl_bits, expected_version)


def q6_K_kleidiai_view(
    t: Tensor, expected_svl_bits: Optional[int] = None, expected_version: str = KLEIDIAI_VERSION
) -> np.ndarray:
    """Reshape a loaded KleidiAI Q6_K tensor to (ceil(N/nr), nr * (K + 12)), zero-copy. Checks as for Q8_0."""
    return _view(t, "q6_K", "Q6_K", expected_svl_bits, expected_version)


def _view(t: Tensor, source_quant: str, label: str, expected_svl_bits: Optional[int], expected_version: str) -> np.ndarray:
    if t.encoding != C.ENC_GROUPWISE or t.extras.get("kleidiai.source_quant") != source_quant:
        raise ValueError(f"tensor {t.name!r} is not a KleidiAI {label} tensor")
    if t.extras.get("kleidiai.pack_function") != PACK_FUNCTION:
        raise ValueError(f"tensor {t.name!r} was packed with {t.extras.get('kleidiai.pack_function')}, not {PACK_FUNCTION}")
    stored_version = t.extras.get("kleidiai.version")
    if stored_version != expected_version:
        raise ValueError(f"tensor {t.name!r} was packed for KleidiAI {stored_version}, runtime expects {expected_version}")
    stored_svl = t.extras.get("kleidiai.svl_bits")
    recipe_name = t.extras.get("kleidiai.recipe")
    if recipe_name == "sme" and stored_svl != expected_svl_bits:
        raise ValueError(f"tensor {t.name!r} was packed for SVL {stored_svl} bits, this CPU has {expected_svl_bits}")
    r = q8_recipe(recipe_name, stored_svl if recipe_name == "sme" else None)
    if (t.extras.get("kleidiai.nr"), t.extras.get("kleidiai.kr"), t.extras.get("kleidiai.sr")) != (r.nr, r.kr, r.sr):
        raise ValueError(f"tensor {t.name!r} has inconsistent KleidiAI recipe metadata")
    n, k = t.dims
    k_internal = -(-k // 32) * 32
    return np.asarray(t.data).reshape(-(-n // r.nr), r.nr * (k_internal + SUM_BYTES + SCALE_BYTES + BIAS_BYTES))
