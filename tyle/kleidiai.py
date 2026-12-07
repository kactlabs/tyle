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
(`tyle.arm`) for the same name. Not covered: the SME and SME2 kernels, which use other KleidiAI pack
functions with vector-length dependent `nr`.
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np

from . import constants as C
from .arm import BLOCK_BYTES, QK4_0, pack_q4_0_interleaved, q4_0_tile_bytes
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
        },
    )


def q4_0_kleidiai_view(t: Tensor, expected_version: str = KLEIDIAI_VERSION) -> np.ndarray:
    """Reshape a loaded KleidiAI Q4_0 tensor to (ceil(N/nr), K/32, tile_bytes), zero-copy.

    The packed bytes are only valid for the KleidiAI kernels of the version they were built for, so a
    different stored `kleidiai.version` is rejected.
    """
    if t.encoding != C.ENC_GROUPWISE or t.extras.get("kleidiai.source_quant") != "q4_0":
        raise ValueError(f"tensor {t.name!r} is not a KleidiAI Q4_0 tensor")
    stored = t.extras.get("kleidiai.version")
    if stored != expected_version:
        raise ValueError(f"tensor {t.name!r} was packed for KleidiAI {stored}, runtime expects {expected_version}")
    r = kleidiai_recipe(t.extras.get("kleidiai.recipe"))
    if (t.extras.get("kleidiai.nr"), t.extras.get("kleidiai.kr"), t.extras.get("kleidiai.sr"),
            t.extras.get("kleidiai.bl")) != (r.nr, r.kr, r.sr, r.bl):
        raise ValueError(f"tensor {t.name!r} has inconsistent KleidiAI recipe metadata")
    n, k = t.dims
    return np.asarray(t.data).reshape(-(-n // r.nr), k // QK4_0, q4_0_tile_bytes(r.name))
