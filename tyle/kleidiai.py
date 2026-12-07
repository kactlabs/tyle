"""KleidiAI Q4_0 weight packing for Arm CPUs, spec §4.2 (SIMD_BLOCKED).

Port of the RHS packing llama.cpp calls for Q4_0 weights: KleidiAI
`kai_run_rhs_pack_nxk_qsi4c32pscalef16_qsu4c32s16s0` (KleidiAI v1.32.0, the version llama.cpp pins),
called with `bl=32`, `sr=2`, `lhs_zero_point=1`, `rhs_zero_point=8` and `nr`/`kr` taken from the
micro-kernel that will consume the weights.

For every group of `nr` rows and every 32-column block the packed bytes are

    scales   {nr}                 fp16   the nr block scales
    qs       {16/(kr/2), nr, kr/2} uint8  quant bytes in segments of kr/2 bytes, each XOR 0x88

If N is not a multiple of `nr`, the missing rows repeat the last row (KleidiAI does the same).

Recipes (names follow KleidiAI's `qsi4c32p<nr>x<kr/2>`), with the llama.cpp kernel that selects them:

    4x4   nr=4  kr=8   NEON dotprod   (qsi8d32p4x4_qsi4c32p4x4)
    4x8   nr=4  kr=16  NEON i8mm      (qsi8d32p4x8_qsi4c32p4x8)
    8x8   nr=8  kr=16  SVE i8mm       (qsi8d32p4x8_qsi4c32p8x8)

For rows that are a multiple of `nr` these bytes equal llama.cpp's own `repack.cpp` Q4_0 interleave
(`tyle.arm`) for the same name.

SME2 (`pack_q4_0_kleidiai_sme2`) uses a different KleidiAI function,
`kai_run_rhs_pack_nxk_qsi4c32ps1s0scalef16_qsu4c32s16s0_neon`, with `nr = 4 * (SVL bits / 32)`, `kr=4`,
`sr=2`. The packed weights depend on the streaming vector length (SVL) of the CPU, so they are only valid on
machines with the same SVL. For each group of `nr` rows the packed bytes are

    quants   {KB, 8, nr}  uint16  per 32-column block, 8 words of 4 weights (4 bits each, natural order,
                                  no XOR: the kernel applies zero point 8), one word per row
    scales   {KB, nr}     fp16

KleidiAI leaves the rows of a final partial group unwritten. TYLE zero-fills them.
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np

from . import constants as C
from .arm import BLOCK_BYTES, QK4_0, block_layout_extras, pack_q4_0_interleaved, q4_0_tile_bytes
from .layout import layout_extras
from .types import Tensor

KLEIDIAI_VERSION = "v1.32.0"
PACK_FUNCTION = "kai_run_rhs_pack_nxk_qsi4c32pscalef16_qsu4c32s16s0"
LHS_ZERO_POINT = 1
RHS_ZERO_POINT = 8


@dataclass(frozen=True)
class KleidiaiRecipe:
    name: str
    nr: int
    kr: int
    sr: int = 2
    bl: int = QK4_0


RECIPES: Dict[str, KleidiaiRecipe] = {
    "4x4": KleidiaiRecipe("4x4", nr=4, kr=8),
    "4x8": KleidiaiRecipe("4x8", nr=4, kr=16),
    "8x8": KleidiaiRecipe("8x8", nr=8, kr=16),
}


def kleidiai_recipe(name: str) -> KleidiaiRecipe:
    try:
        return RECIPES[name]
    except KeyError:
        raise ValueError(f"unknown KleidiAI Q4_0 recipe {name!r}, expected one of {sorted(RECIPES)}") from None


def kleidiai_packed_size(n: int, k: int, recipe: str) -> int:
    """Bytes of the packed weights, as `kai_get_rhs_packed_size_...` returns for (n, k, nr, kr, bl)."""
    r = kleidiai_recipe(recipe)
    return -(-n // r.nr) * (k // QK4_0) * q4_0_tile_bytes(recipe)


def pack_q4_0_kleidiai(blocks, n: int, k: int, recipe: str) -> np.ndarray:
    """Pack raw ggml Q4_0 blocks (N rows of K/32 blocks, as in a GGUF tensor) for a KleidiAI kernel.

    Returns uint8 (ceil(N/nr), K/32, tile_bytes), byte-identical to KleidiAI's output.
    """
    r = kleidiai_recipe(recipe)
    if n <= 0 or k <= 0 or k % QK4_0 or k % r.kr:
        raise ValueError(f"(N, K)=({n}, {k}) must be positive, with K a multiple of {QK4_0} and kr={r.kr}")
    kb = k // QK4_0
    raw = np.frombuffer(blocks, dtype=np.uint8) if not isinstance(blocks, np.ndarray) else blocks.reshape(-1).view(np.uint8)
    if raw.size != n * kb * BLOCK_BYTES:
        raise ValueError(f"q4_0 blocks for (N, K)=({n}, {k}) need {n * kb * BLOCK_BYTES} bytes, got {raw.size}")
    rows = raw.reshape(n, kb * BLOCK_BYTES)
    n_padded = -(-n // r.nr) * r.nr
    if n_padded != n:
        rows = np.concatenate([rows, np.repeat(rows[-1:], n_padded - n, axis=0)])
    return pack_q4_0_interleaved(rows, n_padded, k, recipe)


def make_q4_0_kleidiai_tensor(
    name: str,
    blocks,
    n: int,
    k: int,
    recipe: str,
    exec_order_index: int = 0,
    gpu_offload_score: int = 0,
) -> Tensor:
    """Build a TYLE tensor holding KleidiAI-packed Q4_0 weights. `dims` is the logical (N, K)."""
    r = kleidiai_recipe(recipe)
    packed = pack_q4_0_kleidiai(blocks, n, k, recipe)
    return Tensor(
        name=name, dims=(n, k), data=packed, encoding=C.ENC_GROUPWISE, quant_bits=4,
        tile_layout=C.LAYOUT_SIMD_BLOCKED, exec_order_index=exec_order_index,
        gpu_offload_score=gpu_offload_score,
        extras={
            "kleidiai.source_quant": "q4_0",
            "kleidiai.version": KLEIDIAI_VERSION,
            "kleidiai.pack_function": PACK_FUNCTION,
            "kleidiai.recipe": recipe,
            "kleidiai.nr": r.nr,
            "kleidiai.kr": r.kr,
            "kleidiai.sr": r.sr,
            "kleidiai.bl": r.bl,
            "kleidiai.lhs_zero_point": LHS_ZERO_POINT,
            "kleidiai.rhs_zero_point": RHS_ZERO_POINT,
            **block_layout_extras(r.nr),
        },
    )


def q4_0_kleidiai_view(t: Tensor, expected_version: str = KLEIDIAI_VERSION) -> np.ndarray:
    """Reshape a loaded KleidiAI Q4_0 tensor to (ceil(N/nr), K/32, tile_bytes), zero-copy.

    The packed bytes are only valid for the KleidiAI kernels of the version they were built for, so a
    different stored `kleidiai.version` is rejected.
    """
    if t.encoding != C.ENC_GROUPWISE or t.extras.get("kleidiai.source_quant") != "q4_0":
        raise ValueError(f"tensor {t.name!r} is not a KleidiAI Q4_0 tensor")
    if t.extras.get("kleidiai.pack_function") != PACK_FUNCTION:
        raise ValueError(f"tensor {t.name!r} was packed with {t.extras.get('kleidiai.pack_function')}, not {PACK_FUNCTION}")
    stored = t.extras.get("kleidiai.version")
    if stored != expected_version:
        raise ValueError(f"tensor {t.name!r} was packed for KleidiAI {stored}, runtime expects {expected_version}")
    r = kleidiai_recipe(t.extras.get("kleidiai.recipe"))
    if (t.extras.get("kleidiai.nr"), t.extras.get("kleidiai.kr"), t.extras.get("kleidiai.sr"),
            t.extras.get("kleidiai.bl")) != (r.nr, r.kr, r.sr, r.bl):
        raise ValueError(f"tensor {t.name!r} has inconsistent KleidiAI recipe metadata")
    n, k = t.dims
    return np.asarray(t.data).reshape(-(-n // r.nr), k // QK4_0, q4_0_tile_bytes(r.name))


# ---- SME2 -------------------------------------------------------------------------------------------

PACK_FUNCTION_SME2 = "kai_run_rhs_pack_nxk_qsi4c32ps1s0scalef16_qsu4c32s16s0_neon"
SME2_KR = 4
SME2_SR = 2
SVL_BITS_CHOICES = tuple(128 * 2**i for i in range(5))  # 128 .. 2048, the architectural range


def sme2_nr(svl_bits: int) -> int:
    """Rows per group of the SME2 Q4_0 kernels: 4 * kai_get_sme_vector_length_u32() = 4 * (SVL bits / 32)."""
    if svl_bits not in SVL_BITS_CHOICES:
        raise ValueError(f"svl_bits must be one of {SVL_BITS_CHOICES}, got {svl_bits}")
    return svl_bits // 8


def kleidiai_sme2_packed_size(n: int, k: int, svl_bits: int) -> int:
    """Bytes of the SME2 packed weights, as `kai_get_rhs_packed_size_...neon` returns for (n, k, nr, kr, bl)."""
    nr = sme2_nr(svl_bits)
    return -(-n // nr) * nr * (k // QK4_0) * BLOCK_BYTES


def pack_q4_0_kleidiai_sme2(blocks, n: int, k: int, svl_bits: int) -> np.ndarray:
    """Pack raw ggml Q4_0 blocks (N rows of K/32 blocks) for the KleidiAI SME2 kernels.

    Returns uint8 (ceil(N/nr), nr * K/32 * 18), byte-identical to KleidiAI's output where KleidiAI writes it.
    Rows of a final partial group are zero (KleidiAI leaves them unwritten).
    """
    nr = sme2_nr(svl_bits)
    if n <= 0 or k <= 0 or k % QK4_0:
        raise ValueError(f"(N, K)=({n}, {k}) must be positive, with K a multiple of {QK4_0}")
    kb = k // QK4_0
    raw = np.frombuffer(blocks, dtype=np.uint8) if not isinstance(blocks, np.ndarray) else blocks.reshape(-1).view(np.uint8)
    if raw.size != n * kb * BLOCK_BYTES:
        raise ValueError(f"q4_0 blocks for (N, K)=({n}, {k}) need {n * kb * BLOCK_BYTES} bytes, got {raw.size}")
    groups = -(-n // nr)
    rows = np.zeros((groups * nr, kb, BLOCK_BYTES), dtype=np.uint8)
    rows[:n] = raw.reshape(n, kb, BLOCK_BYTES)
    rows = rows.reshape(groups, nr, kb, BLOCK_BYTES)

    scales = np.ascontiguousarray(rows[..., :2].transpose(0, 2, 1, 3))  # (G, KB, nr, 2)

    qs = rows[..., 2:]  # (G, nr, KB, 16): byte j holds weight j (low nibble) and weight j + 16 (high nibble)
    weights = np.concatenate([qs & 0x0F, qs >> 4], axis=-1)  # (G, nr, KB, 32) in natural order
    pairs = weights[..., 0::2] | (weights[..., 1::2] << 4)  # (G, nr, KB, 16): two weights per byte
    words = pairs.reshape(groups, nr, kb, 8, 2)  # 8 little-endian uint16 words of 4 weights
    quants = np.ascontiguousarray(words.transpose(0, 2, 3, 1, 4))  # (G, KB, 8, nr, 2): one word per row

    out = np.empty((groups, nr * kb * BLOCK_BYTES), dtype=np.uint8)
    quant_bytes = kb * 8 * nr * 2
    out[:, :quant_bytes] = quants.reshape(groups, quant_bytes)
    out[:, quant_bytes:] = scales.reshape(groups, kb * nr * 2)
    return out


def make_q4_0_kleidiai_sme2_tensor(
    name: str,
    blocks,
    n: int,
    k: int,
    svl_bits: int,
    exec_order_index: int = 0,
    gpu_offload_score: int = 0,
) -> Tensor:
    """Build a TYLE tensor holding SME2-packed Q4_0 weights for CPUs with this SVL. `dims` is (N, K)."""
    nr = sme2_nr(svl_bits)
    packed = pack_q4_0_kleidiai_sme2(blocks, n, k, svl_bits)
    return Tensor(
        name=name, dims=(n, k), data=packed, encoding=C.ENC_GROUPWISE, quant_bits=4,
        tile_layout=C.LAYOUT_SIMD_BLOCKED, exec_order_index=exec_order_index,
        gpu_offload_score=gpu_offload_score,
        extras={
            "kleidiai.source_quant": "q4_0",
            "kleidiai.version": KLEIDIAI_VERSION,
            "kleidiai.pack_function": PACK_FUNCTION_SME2,
            "kleidiai.recipe": "sme2",
            "kleidiai.svl_bits": svl_bits,
            "kleidiai.nr": nr,
            "kleidiai.kr": SME2_KR,
            "kleidiai.sr": SME2_SR,
            "kleidiai.bl": QK4_0,
            "kleidiai.lhs_zero_point": LHS_ZERO_POINT,
            "kleidiai.rhs_zero_point": RHS_ZERO_POINT,
            "kleidiai.padding_rows": "zero",
            # one panel = nr rows x K: all blocks' weights, then all blocks' fp16 scales
            **layout_extras("panel", [("weights", (k // QK4_0) * nr * 16), ("d", (k // QK4_0) * nr * 2)]),
        },
    )


def q4_0_kleidiai_sme2_view(
    t: Tensor, expected_svl_bits: int, expected_version: str = KLEIDIAI_VERSION
) -> np.ndarray:
    """Reshape a loaded SME2 Q4_0 tensor to (ceil(N/nr), nr * K/32 * 18), zero-copy.

    `expected_svl_bits` is the streaming vector length of the CPU running the kernel. The layout depends on
    it, so a different stored `kleidiai.svl_bits` (or KleidiAI version) is rejected.
    """
    if t.encoding != C.ENC_GROUPWISE or t.extras.get("kleidiai.source_quant") != "q4_0":
        raise ValueError(f"tensor {t.name!r} is not a KleidiAI Q4_0 tensor")
    if t.extras.get("kleidiai.pack_function") != PACK_FUNCTION_SME2:
        raise ValueError(f"tensor {t.name!r} was packed with {t.extras.get('kleidiai.pack_function')}, not {PACK_FUNCTION_SME2}")
    stored_version = t.extras.get("kleidiai.version")
    if stored_version != expected_version:
        raise ValueError(f"tensor {t.name!r} was packed for KleidiAI {stored_version}, runtime expects {expected_version}")
    stored_svl = t.extras.get("kleidiai.svl_bits")
    if stored_svl != expected_svl_bits:
        raise ValueError(f"tensor {t.name!r} was packed for SVL {stored_svl} bits, this CPU has {expected_svl_bits}")
    nr = sme2_nr(stored_svl)
    if (t.extras.get("kleidiai.nr"), t.extras.get("kleidiai.kr"), t.extras.get("kleidiai.sr"),
            t.extras.get("kleidiai.bl")) != (nr, SME2_KR, SME2_SR, QK4_0):
        raise ValueError(f"tensor {t.name!r} has inconsistent KleidiAI recipe metadata")
    n, k = t.dims
    return np.asarray(t.data).reshape(-(-n // nr), nr * (k // QK4_0) * BLOCK_BYTES)
