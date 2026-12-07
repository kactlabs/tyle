"""Interleaved Q4_0 packer tests (aarch64 4x4 / 4x8 and AVX2 8x8)."""

import unittest

import numpy as np

import tyle
from tyle import constants as C
from tyle.arm import BLOCK_BYTES, QK4_0, VARIANTS

from .common import TmpDirTestCase


def random_blocks(n, kb, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(n, kb, BLOCK_BYTES), dtype=np.uint8)


def reference_pack(blocks, rows, inter):
    """Interleave with explicit loops, following llama.cpp make_block_q4_0x4 / x8.

    blocks: uint8 (N, KB, 18). Returns the bytes of the (N/rows, KB) grid of interleaved blocks.
    """
    n, kb, _ = blocks.shape
    out = bytearray()
    for group in range(n // rows):
        for x in range(kb):
            src = [blocks[group * rows + r, x] for r in range(rows)]
            for r in range(rows):
                out += bytes(src[r][:2])  # fp16 scale
            for i in range(QK4_0 // 2 * rows // inter):  # chunks of `inter` bytes
                src_id = i % rows
                src_offset = (i // rows) * inter
                chunk = src[src_id][2 + src_offset : 2 + src_offset + inter]
                out += bytes(b ^ 0x88 for b in chunk)
    return bytes(out)


class VariantTests(unittest.TestCase):
    def test_variant_table_matches_llama_cpp(self):
        self.assertEqual(VARIANTS, {"4x4": (4, 4), "4x8": (4, 8), "8x8": (8, 8)})

    def test_block_sizes(self):
        self.assertEqual(tyle.q4_0_tile_bytes("4x4"), 72)
        self.assertEqual(tyle.q4_0_tile_bytes("4x8"), 72)
        self.assertEqual(tyle.q4_0_tile_bytes("8x8"), 144)

    def test_unknown_variant(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            tyle.q4_0_tile_bytes("16x1")


class PackTests(unittest.TestCase):
    def test_matches_explicit_loop_reference(self):
        for variant, (rows, inter) in VARIANTS.items():
            for n, kb in [(rows, 1), (rows * 3, 2), (rows * 2, 5)]:
                blocks = random_blocks(n, kb, seed=n + kb)
                got = tyle.pack_q4_0_interleaved(blocks, n, kb * QK4_0, variant)
                self.assertEqual(got.tobytes(), reference_pack(blocks, rows, inter), f"{variant} N={n} KB={kb}")

    def test_output_shape_and_dtype(self):
        for variant, (rows, _) in VARIANTS.items():
            out = tyle.pack_q4_0_interleaved(random_blocks(rows * 2, 3), rows * 2, 96, variant)
            self.assertEqual(out.shape, (2, 3, tyle.q4_0_tile_bytes(variant)))
            self.assertEqual(out.dtype, np.uint8)

    def test_hand_computed_4x4_block(self):
        # row r: scale bytes (r, 0xA0 + r), quant byte j = 16 * r + j (so bytes differ per row and position)
        blocks = np.zeros((4, 1, BLOCK_BYTES), dtype=np.uint8)
        for r in range(4):
            blocks[r, 0, 0], blocks[r, 0, 1] = r, 0xA0 + r
            blocks[r, 0, 2:] = [16 * r + j for j in range(16)]
        out = tyle.pack_q4_0_interleaved(blocks, 4, 32, "4x4")[0, 0]
        self.assertEqual(out[:8].tolist(), [0, 0xA0, 1, 0xA1, 2, 0xA2, 3, 0xA3])
        # chunk 0..3 are bytes 0..3 of rows 0..3, chunk 4 is bytes 4..7 of row 0, and so on; every byte is XOR 0x88
        qs = out[8:]
        self.assertEqual(qs[0:4].tolist(), [j ^ 0x88 for j in range(4)])
        self.assertEqual(qs[4:8].tolist(), [(16 + j) ^ 0x88 for j in range(4)])
        self.assertEqual(qs[12:16].tolist(), [(48 + j) ^ 0x88 for j in range(4)])
        self.assertEqual(qs[16:20].tolist(), [(4 + j) ^ 0x88 for j in range(4)])

    def test_scales_are_copied_unchanged(self):
        blocks = random_blocks(8, 2, seed=11)
        out = tyle.pack_q4_0_interleaved(blocks, 8, 64, "8x8")
        for x in range(2):
            want = b"".join(bytes(blocks[r, x, :2]) for r in range(8))
            self.assertEqual(out[0, x, :16].tobytes(), want)

    def test_is_its_own_inverse_up_to_the_xor(self):
        # undoing the XOR and the interleave recovers the input quants
        blocks = random_blocks(4, 1, seed=12)
        out = tyle.pack_q4_0_interleaved(blocks, 4, 32, "4x8")[0, 0]
        qs = (out[8:] ^ np.uint8(0x88)).reshape(2, 4, 8)  # (chunk group, row, byte in chunk)
        recovered = qs.transpose(1, 0, 2).reshape(4, 16)
        np.testing.assert_array_equal(recovered, blocks[:, 0, 2:])

    def test_accepts_bytes_and_flat_arrays(self):
        blocks = random_blocks(4, 2, seed=13)
        from_array = tyle.pack_q4_0_interleaved(blocks, 4, 64, "4x4")
        np.testing.assert_array_equal(tyle.pack_q4_0_interleaved(blocks.tobytes(), 4, 64, "4x4"), from_array)
        np.testing.assert_array_equal(tyle.pack_q4_0_interleaved(blocks.reshape(-1), 4, 64, "4x4"), from_array)

    def test_rejects_rows_not_multiple_of_variant(self):
        with self.assertRaisesRegex(ValueError, "multiples"):
            tyle.pack_q4_0_interleaved(random_blocks(12, 1), 12, 32, "8x8")

    def test_rejects_k_not_multiple_of_32(self):
        with self.assertRaisesRegex(ValueError, "multiples"):
            tyle.pack_q4_0_interleaved(b"\0" * 100, 4, 40, "4x4")

    def test_rejects_wrong_byte_count(self):
        with self.assertRaisesRegex(ValueError, "need"):
            tyle.pack_q4_0_interleaved(b"\0" * 71, 4, 32, "4x4")

    def test_rejects_nonpositive_sizes(self):
        with self.assertRaises(ValueError):
            tyle.pack_q4_0_interleaved(b"", 0, 32, "4x4")


class TensorTests(TmpDirTestCase):
    def test_roundtrip_for_every_variant(self):
        for variant, (rows, inter) in VARIANTS.items():
            blocks = random_blocks(rows * 2, 3, seed=20)
            tensor = tyle.make_q4_0_interleaved_tensor(f"w_{variant}", blocks, rows * 2, 96, variant)
            t = self.write_and_load([tensor], path=self.path(f"{variant}.tyle")).tensor(f"w_{variant}")
            self.assertEqual((t.encoding, t.tile_layout, t.quant_bits), (C.ENC_GROUPWISE, C.LAYOUT_SIMD_BLOCKED, 4))
            self.assertEqual(t.dims, (rows * 2, 96))
            self.assertEqual(
                (t.extras["q4_0i.variant"], t.extras["q4_0i.rows"], t.extras["q4_0i.interleave"]),
                (variant, rows, inter),
            )
            self.assertEqual(t.extras["q4_0i.xor_mask"], 0x88)
            np.testing.assert_array_equal(
                tyle.q4_0_interleaved_view(t), tyle.pack_q4_0_interleaved(blocks, rows * 2, 96, variant)
            )

    def test_view_rejects_non_q4_0_tensor(self):
        with self.assertRaises(ValueError):
            tyle.q4_0_interleaved_view(tyle.Tensor("w", (4,), np.zeros(4, dtype=np.uint8)))

    def test_view_rejects_inconsistent_metadata(self):
        tensor = tyle.make_q4_0_interleaved_tensor("w", random_blocks(4, 1), 4, 32, "4x4")
        tensor.extras["q4_0i.interleave"] = 8
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            tyle.q4_0_interleaved_view(tensor)

    def test_view_rejects_unknown_variant_in_file(self):
        tensor = tyle.make_q4_0_interleaved_tensor("w", random_blocks(4, 1), 4, 32, "4x4")
        tensor.extras["q4_0i.variant"] = "2x2"
        with self.assertRaisesRegex(ValueError, "unknown"):
            tyle.q4_0_interleaved_view(tensor)
