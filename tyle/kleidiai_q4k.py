"""KleidiAI Q4_K weight packing for Arm SME2 CPUs, spec §4.2 (SIMD_BLOCKED).

Port of the RHS packing llama.cpp runs for Q4_K weights: KleidiAI v1.32.0
`kai_matmul_pack_rhs_nxk_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme`, called through llama.cpp's
`q4_k_rhs_pack` with `bl=32`. Only SME2 kernels exist for Q4_K, so the layout depends on the CPU's streaming
vector length (SVL): `nr = SVL / 8` rows per panel.

Input is raw ggml `block_q4_K` rows (144 bytes per 256 weights: fp16 d, fp16 dmin, 12 bytes of packed 6-bit
scales and mins, 128 bytes of nibbles). For each panel of `nr` rows and each 32-weight sub-block (K/32 of
them, in order) the packed bytes are

    quants   {8, nr, 2}   uint8   4 weights per (row, k-group of 4) as 2 bytes, low nibble = earlier weight
    offsets  {nr}         fp16    -(dmin * min6), rows permuted: first half to even slots, second half to odd
    scales   {nr}         fp16    d * scale6, same permutation

Unlike Q4_0, the per-sub-block scales and offsets are folded into fp16 here, so the result is not bit-exact
to the Q4_K source: `d * scale6` and `dmin * min6` are rounded to fp16. The 4-bit weights themselves are
unchanged. Missing rows of a final partial panel repeat the last row.
"""

from typing import Optional

import numpy as np

from . import constants as C
from .kleidiai import KLEIDIAI_VERSION, sme2_nr
from .layout import layout_extras
from .types import Tensor

QK_K = 256
BLOCK_BYTES = 144  # fp16 d, fp16 dmin, 12 B scales, 128 B qs
SUBBLOCK = 32
SUBBLOCKS_PER_BLOCK = 8
PACK_FUNCTION = "kai_matmul_pack_rhs_nxk_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme"
KR = 4
SR = 2
BL = 32
SUBBLOCK_QUANT_BYTES_PER_ROW = 16
SUBBLOCK_META_BYTES_PER_ROW = 4  # fp16 offset + fp16 scale


def q4_K_packed_size(n: int, k: int, svl_bits: int) -> int:
    """Bytes of the packed weights, as the KleidiAI pack API's `get_rhs_packed_size` returns."""
    nr = sme2_nr(svl_bits)
    return -(-n // nr) * (k // SUBBLOCK) * nr * (SUBBLOCK_QUANT_BYTES_PER_ROW + SUBBLOCK_META_BYTES_PER_ROW)


def _decode_scales_and_mins(params: np.ndarray):
    """Decode ggml's packed 6-bit sub-block scales and mins. params: uint8 (..., 12). Returns two uint8 (..., 8)."""
    scale = np.empty(params.shape[:-1] + (SUBBLOCKS_PER_BLOCK,), dtype=np.uint8)
    mins = np.empty_like(scale)
    for sub in range(SUBBLOCKS_PER_BLOCK):
        lane = sub % 4
        scale_bits = params[..., lane]
        min_bits = params[..., lane + 4]
        if sub < 4:
            scale[..., sub] = scale_bits & 0x3F
            mins[..., sub] = min_bits & 0x3F
        else:
            low = params[..., lane + 8]
            scale[..., sub] = (low & 0x0F) | ((scale_bits & 0xC0) >> 2)
            mins[..., sub] = ((low >> 4) & 0x0F) | ((min_bits & 0xC0) >> 2)
    return scale, mins


def pack_q4_K_kleidiai(blocks, n: int, k: int, svl_bits: int) -> np.ndarray:
    """Pack raw ggml Q4_K blocks (N rows of K/256 blocks) for the KleidiAI SME2 Q4_K kernels.

    Returns uint8 (ceil(N/nr), K/32 * nr * 20). The scales and offsets are rounded to fp16 (see module docstring).
    """
    nr = sme2_nr(svl_bits)
    if n <= 0 or k <= 0 or k % QK_K:
        raise ValueError(f"(N, K)=({n}, {k}) must be positive, with K a multiple of {QK_K}")
    kb = k // QK_K
    raw = np.frombuffer(blocks, dtype=np.uint8) if not isinstance(blocks, np.ndarray) else blocks.reshape(-1).view(np.uint8)
    if raw.size != n * kb * BLOCK_BYTES:
        raise ValueError(f"q4_K blocks for (N, K)=({n}, {k}) need {n * kb * BLOCK_BYTES} bytes, got {raw.size}")
    groups = -(-n // nr)
    rows = raw.reshape(n, kb, BLOCK_BYTES)
    if groups * nr != n:
        rows = np.concatenate([rows, np.repeat(rows[-1:], groups * nr - n, axis=0)])
    rows = rows.reshape(groups, nr, kb, BLOCK_BYTES)

    # quants: sub-block 2p is the low nibbles of qs[32p : 32p + 32], sub-block 2p + 1 the high nibbles
    qs = rows[..., 16:].reshape(groups, nr, kb, 4, SUBBLOCK)
    weights = np.stack([qs & 0x0F, qs >> 4], axis=4).reshape(groups, nr, kb, SUBBLOCKS_PER_BLOCK, SUBBLOCK)
    pairs = weights[..., 0::2] | (weights[..., 1::2] << 4)  # (G, nr, KB, 8, 16): two weights per byte
    words = pairs.reshape(groups, nr, kb, SUBBLOCKS_PER_BLOCK, 8, 2)  # 8 k-groups of 2 bytes
    quants = np.ascontiguousarray(words.transpose(0, 2, 3, 4, 1, 5))  # (G, KB, 8, 8 k-groups, nr, 2)
    quants = quants.reshape(groups, kb * SUBBLOCKS_PER_BLOCK, nr * SUBBLOCK_QUANT_BYTES_PER_ROW)

    # metadata, in float32 as KleidiAI computes it, then rounded to fp16
    d = np.ascontiguousarray(rows[..., 0:2]).view("<f2").reshape(groups, nr, kb).astype(np.float32)
    dmin = np.ascontiguousarray(rows[..., 2:4]).view("<f2").reshape(groups, nr, kb).astype(np.float32)
    scale6, min6 = _decode_scales_and_mins(rows[..., 4:16])
    scales = (d[..., None] * scale6.astype(np.float32)).astype("<f2")  # (G, nr, KB, 8)
    offsets = (-(dmin[..., None] * min6.astype(np.float32))).astype("<f2")

    half = nr // 2
    destination = np.where(np.arange(nr) < half, 2 * np.arange(nr), 2 * (np.arange(nr) - half) + 1)
    meta = np.empty((groups, kb * SUBBLOCKS_PER_BLOCK, 2, nr), dtype="<f2")  # [offsets, scales] per sub-block
    for slot, values in enumerate((offsets, scales)):
        by_subblock = values.transpose(0, 2, 3, 1).reshape(groups, kb * SUBBLOCKS_PER_BLOCK, nr)
        meta[:, :, slot, destination] = by_subblock
    meta_bytes = meta.view(np.uint8).reshape(groups, kb * SUBBLOCKS_PER_BLOCK, nr * SUBBLOCK_META_BYTES_PER_ROW)

    out = np.concatenate([quants, meta_bytes], axis=2)
    return np.ascontiguousarray(out).reshape(groups, -1)


def make_q4_K_kleidiai_tensor(
    name: str,
    blocks,
    n: int,
    k: int,
    svl_bits: int,
    exec_order_index: int = 0,
    gpu_offload_score: int = 0,
) -> Tensor:
    """Build a TYLE tensor holding KleidiAI-packed Q4_K weights for SME2 CPUs with this SVL. `dims` is (N, K)."""
    nr = sme2_nr(svl_bits)
    packed = pack_q4_K_kleidiai(blocks, n, k, svl_bits)
    return Tensor(
        name=name, dims=(n, k), data=packed, encoding=C.ENC_GROUPWISE, quant_bits=4,
        tile_layout=C.LAYOUT_SIMD_BLOCKED, exec_order_index=exec_order_index,
        gpu_offload_score=gpu_offload_score,
        extras={
            "kleidiai.source_quant": "q4_K",
            "kleidiai.version": KLEIDIAI_VERSION,
            "kleidiai.pack_function": PACK_FUNCTION,
            "kleidiai.recipe": "sme2",
            "kleidiai.svl_bits": svl_bits,
            "kleidiai.nr": nr,
            "kleidiai.kr": KR,
            "kleidiai.sr": SR,
            "kleidiai.bl": BL,
            "kleidiai.scale_precision": "fp16",
            "kleidiai.padding_rows": "repeat_last",
            # one sub-block panel = nr rows x 32 columns: weights, then fp16 offsets, then fp16 scales
            **layout_extras("subblock_panel", [
                ("weights", nr * SUBBLOCK_QUANT_BYTES_PER_ROW), ("offsets", nr * 2), ("scales", nr * 2),
            ]),
        },
    )


def q4_K_kleidiai_view(
    t: Tensor, expected_svl_bits: Optional[int], expected_version: str = KLEIDIAI_VERSION
) -> np.ndarray:
    """Reshape a loaded KleidiAI Q4_K tensor to (ceil(N/nr), K/32 * nr * 20), zero-copy.

    `expected_svl_bits` is the streaming vector length of the CPU running the kernel. The layout depends on it,
    so a different stored `kleidiai.svl_bits` (or KleidiAI version) is rejected.
    """
    if t.encoding != C.ENC_GROUPWISE or t.extras.get("kleidiai.source_quant") != "q4_K":
        raise ValueError(f"tensor {t.name!r} is not a KleidiAI Q4_K tensor")
    if t.extras.get("kleidiai.pack_function") != PACK_FUNCTION:
        raise ValueError(f"tensor {t.name!r} was packed with {t.extras.get('kleidiai.pack_function')}, not {PACK_FUNCTION}")
    stored_version = t.extras.get("kleidiai.version")
    if stored_version != expected_version:
        raise ValueError(f"tensor {t.name!r} was packed for KleidiAI {stored_version}, runtime expects {expected_version}")
    stored_svl = t.extras.get("kleidiai.svl_bits")
    if stored_svl != expected_svl_bits:
        raise ValueError(f"tensor {t.name!r} was packed for SVL {stored_svl} bits, this CPU has {expected_svl_bits}")
    nr = sme2_nr(stored_svl)
    if (t.extras.get("kleidiai.nr"), t.extras.get("kleidiai.kr"), t.extras.get("kleidiai.sr"),
            t.extras.get("kleidiai.bl")) != (nr, KR, SR, BL):
        raise ValueError(f"tensor {t.name!r} has inconsistent KleidiAI recipe metadata")
    n, k = t.dims
    return np.asarray(t.data).reshape(-(-n // nr), (k // SUBBLOCK) * nr * (SUBBLOCK_QUANT_BYTES_PER_ROW + SUBBLOCK_META_BYTES_PER_ROW))
