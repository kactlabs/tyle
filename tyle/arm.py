"""Interleaved Q4_0 packing for aarch64 / AVX2 CPUs, spec §4.2 (SIMD_BLOCKED).

Port of llama.cpp `ggml/src/ggml-cpu/repack.cpp` (`make_block_q4_0x4`, `make_block_q4_0x8`,
`repack_q4_0_to_q4_0_4_bl`, `repack_q4_0_to_q4_0_8_bl`).

R consecutive rows of ggml `block_q4_0` (18 B: fp16 d + 16 B of nibbles) are merged into one block:

    d    {R}                 fp16   the R block scales
    qs   {16/I, R, I}        uint8  quant bytes interleaved in chunks of I bytes, each XOR 0x88

The XOR turns the nibbles from offset-by-8 form into signed two's-complement form.
Variants (rows R x interleave I), named as in llama.cpp:

    4x4  NEON with dotprod        4x8  NEON with i8mm        8x8  AVX2, or SVE with 256-bit vectors

Blocks are stored in {row group, K block} order: output shape (N/R, K/32, 2R + 16R).
"""

from typing import Dict, Tuple

import numpy as np

from . import constants as C
from .layout import layout_extras
from .types import Tensor

QK4_0 = 32
BLOCK_BYTES = 18  # fp16 d + QK4_0 / 2 nibble bytes
QS_BYTES = QK4_0 // 2
XOR_MASK = 0x88

# variant -> (rows interleaved, interleave bytes)
VARIANTS: Dict[str, Tuple[int, int]] = {"4x4": (4, 4), "4x8": (4, 8), "8x8": (8, 8)}


def _variant(variant: str) -> Tuple[int, int]:
    try:
        return VARIANTS[variant]
    except KeyError:
        raise ValueError(f"unknown Q4_0 variant {variant!r}, expected one of {sorted(VARIANTS)}") from None


def q4_0_tile_bytes(variant: str) -> int:
    """Bytes of one interleaved block: R fp16 scales plus R * 16 quant bytes."""
    rows, _ = _variant(variant)
    return rows * (2 + QS_BYTES)


def pack_q4_0_interleaved(blocks, n: int, k: int, variant: str) -> np.ndarray:
    """Interleave raw ggml Q4_0 blocks (N rows of K/32 blocks, as in a GGUF tensor).

    Returns uint8 (N/R, K/32, tile_bytes), byte-identical to llama.cpp's repack output.
    """
    rows, inter = _variant(variant)
    if n <= 0 or k <= 0 or n % rows or k % QK4_0:
        raise ValueError(f"(N, K)=({n}, {k}) must be positive multiples of ({rows}, {QK4_0}) for variant {variant}")
    kb = k // QK4_0
    raw = np.frombuffer(blocks, dtype=np.uint8) if not isinstance(blocks, np.ndarray) else blocks.reshape(-1).view(np.uint8)
    if raw.size != n * kb * BLOCK_BYTES:
        raise ValueError(f"q4_0 blocks for (N, K)=({n}, {k}) need {n * kb * BLOCK_BYTES} bytes, got {raw.size}")
    g = n // rows
    blk = raw.reshape(g, rows, kb, BLOCK_BYTES)

    d = np.ascontiguousarray(blk[..., :2].transpose(0, 2, 1, 3))  # (G, KB, R, 2): the R scales of one block
    qs = blk[..., 2:].reshape(g, rows, kb, QS_BYTES // inter, inter)
    qs = np.ascontiguousarray(qs.transpose(0, 2, 3, 1, 4)) ^ np.uint8(XOR_MASK)  # (G, KB, 16/I, R, I)

    out = np.empty((g, kb, q4_0_tile_bytes(variant)), dtype=np.uint8)
    out[:, :, : rows * 2] = d.reshape(g, kb, rows * 2)
    out[:, :, rows * 2 :] = qs.reshape(g, kb, rows * QS_BYTES)
    return out


def make_q4_0_interleaved_tensor(
    name: str,
    blocks,
    n: int,
    k: int,
    variant: str,
    exec_order_index: int = 0,
    gpu_offload_score: int = 0,
) -> Tensor:
    """Build a TYLE tensor holding interleaved Q4_0 weights. `dims` is the logical (N, K)."""
    rows, inter = _variant(variant)
    packed = pack_q4_0_interleaved(blocks, n, k, variant)
    return Tensor(
        name=name, dims=(n, k), data=packed, encoding=C.ENC_GROUPWISE, quant_bits=4,
        tile_layout=C.LAYOUT_SIMD_BLOCKED, exec_order_index=exec_order_index,
        gpu_offload_score=gpu_offload_score,
        extras={
            "q4_0i.source_quant": "q4_0",
            "q4_0i.variant": variant,
            "q4_0i.rows": rows,
            "q4_0i.interleave": inter,
            "q4_0i.xor_mask": XOR_MASK,
            **block_layout_extras(rows),
        },
    )


def block_layout_extras(rows: int):
    """Layout descriptor of one interleaved block: R fp16 scales, then R * 16 quant bytes."""
    return layout_extras("block", [("d", 2 * rows), ("weights", QS_BYTES * rows)])


def q4_0_interleaved_view(t: Tensor) -> np.ndarray:
    """Reshape a loaded interleaved Q4_0 tensor to (N/R, K/32, tile_bytes), zero-copy."""
    if t.encoding != C.ENC_GROUPWISE or t.extras.get("q4_0i.source_quant") != "q4_0":
        raise ValueError(f"tensor {t.name!r} is not an interleaved Q4_0 tensor")
    variant = t.extras.get("q4_0i.variant")
    rows, inter = _variant(variant)
    if (t.extras.get("q4_0i.rows"), t.extras.get("q4_0i.interleave")) != (rows, inter):
        raise ValueError(f"tensor {t.name!r} has inconsistent variant {variant!r} metadata")
    n, k = t.dims
    return np.asarray(t.data).reshape(n // rows, k // QK4_0, q4_0_tile_bytes(variant))
