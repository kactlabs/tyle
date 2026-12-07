"""KleidiAI Q4_K packer tests."""

import unittest

import numpy as np

import tyle
from tyle import constants as C
from tyle.kleidiai_q4k import BLOCK_BYTES

from .common import TmpDirTestCase


def random_blocks(n, kb, seed=0):
    rng = np.random.default_rng(seed)
    raw = np.empty((n, kb, BLOCK_BYTES), dtype=np.uint8)
    d = (rng.uniform(0.0005, 0.5, size=(n, kb)) * rng.choice([-1.0, 1.0], size=(n, kb))).astype("<f2")
    dmin = rng.uniform(0.0005, 0.5, size=(n, kb)).astype("<f2")
    raw[..., 0:2] = d.view(np.uint8).reshape(n, kb, 2)
    raw[..., 2:4] = dmin.view(np.uint8).reshape(n, kb, 2)
    raw[..., 4:] = rng.integers(0, 256, size=(n, kb, BLOCK_BYTES - 4), dtype=np.uint8)
    return raw


def decode_scale_min(params, sub):
    """ggml get_scale_min_k4 for sub-block `sub`: (scale6, min6)."""
    if sub < 4:
        return int(params[sub]) & 63, int(params[sub + 4]) & 63
    scale = (int(params[sub + 4]) & 0xF) | ((int(params[sub - 4]) >> 6) << 4)
    minimum = (int(params[sub + 4]) >> 4) | ((int(params[sub]) >> 6) << 4)
    return scale, minimum


def reference_pack(blocks, nr):
    """Scalar port of the KleidiAI Q4_K RHS pack (sub-block pairs, interleaved rows, permuted fp16 metadata)."""
    n, kb, _ = blocks.shape
    f32, f16 = np.float32, np.float16
    half = nr // 2
    out = bytearray()
    for panel in range(-(-n // nr)):
        rows = [min(panel * nr + r, n - 1) for r in range(nr)]
        for s in range(kb):
            for sub in range(8):
                pair, which = divmod(sub, 2)
                row_bytes = []
                for row in rows:
                    qs = blocks[row, s, 16 + pair * 32 : 16 + pair * 32 + 32]
                    w = [(int(b) & 0xF) if which == 0 else (int(b) >> 4) for b in qs]
                    row_bytes.append([w[2 * i] | (w[2 * i + 1] << 4) for i in range(16)])
                for j in range(8):  # k-group of 2 bytes
                    for r in range(nr):
                        out += bytes(row_bytes[r][2 * j : 2 * j + 2])
                offsets = np.zeros(nr, dtype=np.float16)
                scales = np.zeros(nr, dtype=np.float16)
                for r, row in enumerate(rows):
                    blk = blocks[row, s]
                    d = f32(blk[0:2].copy().view("<f2")[0])
                    dmin = f32(blk[2:4].copy().view("<f2")[0])
                    sc6, mn6 = decode_scale_min(blk[4:16], sub)
                    slot = 2 * r if r < half else 2 * (r - half) + 1
                    scales[slot] = f16(d * f32(sc6))
                    offsets[slot] = f16(-(dmin * f32(mn6)))
                out += offsets.astype("<f2").tobytes() + scales.astype("<f2").tobytes()
    return bytes(out)


def subblock_bytes(out_row, nr, sub):
    return out_row[sub * nr * 20 : (sub + 1) * nr * 20]


class PackTests(unittest.TestCase):
    def test_packed_size(self):
        self.assertEqual(tyle.q4_K_packed_size(16, 256, 128), 8 * 16 * 20)
        self.assertEqual(tyle.q4_K_packed_size(17, 256, 128), 2 * 8 * 16 * 20)
        self.assertEqual(tyle.q4_K_packed_size(1, 512, 512), 16 * 64 * 20)

    def test_matches_scalar_reference(self):
        for svl in (128, 256):
            nr = tyle.sme2_nr(svl)
            for n in (1, nr - 1, nr, nr + 1, nr * 2 + 3):
                for kb in (1, 2):
                    blocks = random_blocks(n, kb, seed=svl + n + kb)
                    got = tyle.pack_q4_K_kleidiai(blocks, n, kb * 256, svl)
                    self.assertEqual(got.tobytes(), reference_pack(blocks, nr), f"SVL={svl} N={n} KB={kb}")

    def test_output_shape(self):
        out = tyle.pack_q4_K_kleidiai(random_blocks(40, 2), 40, 512, 256)
        self.assertEqual(out.shape, (2, 16 * 32 * 20))
        self.assertEqual(out.nbytes, tyle.q4_K_packed_size(40, 512, 256))

    def test_quants_are_nibble_pairs_in_sub_block_order(self):
        blocks = np.zeros((1, 1, BLOCK_BYTES), dtype=np.uint8)
        blocks[0, 0, 16], blocks[0, 0, 17] = 0x2A, 0x5C  # weights 0, 1 of sub-blocks 0 (low) and 1 (high)
        out = tyle.pack_q4_K_kleidiai(blocks, 1, 256, 128)[0]
        self.assertEqual(int(subblock_bytes(out, 16, 0)[0]), 0xA | (0xC << 4))
        self.assertEqual(int(subblock_bytes(out, 16, 1)[0]), 0x2 | (0x5 << 4))

    def test_k_groups_are_stored_before_rows(self):
        # rows have distinct bytes; for k-group 0 the 16 rows' two bytes come first, then k-group 1
        blocks = np.zeros((16, 1, BLOCK_BYTES), dtype=np.uint8)
        for row in range(16):
            blocks[row, 0, 16 : 20] = [row, 0, row + 1, 0]  # sub-block 0 low nibbles: weights 0, 2 = row, row + 1
        out = tyle.pack_q4_K_kleidiai(blocks, 16, 256, 128)[0]
        quants = subblock_bytes(out, 16, 0)[: 16 * 16].reshape(8, 16, 2)  # (k-group, row, 2 bytes)
        self.assertEqual([int(quants[0, r, 0]) for r in range(16)], [r & 0xF for r in range(16)])  # w0 | w1 << 4, w1 = 0
        self.assertEqual([int(quants[0, r, 1]) for r in range(16)], [(r + 1) & 0xF for r in range(16)])  # w2 | w3 << 4
        self.assertFalse(quants[1:].any())  # later k-groups hold weights 4.., all zero here

    def test_metadata_for_the_first_four_sub_blocks(self):
        blocks = np.zeros((1, 1, BLOCK_BYTES), dtype=np.uint8)
        blocks[0, 0, 0:2] = np.array([1.0], dtype="<f2").view(np.uint8)
        blocks[0, 0, 2:4] = np.array([0.5], dtype="<f2").view(np.uint8)
        blocks[0, 0, 4:8] = [1, 2, 3, 4]  # scales of sub-blocks 0..3
        blocks[0, 0, 8:12] = [5, 6, 7, 8]  # mins of sub-blocks 0..3
        out = tyle.pack_q4_K_kleidiai(blocks, 1, 256, 128)[0]
        for sub in range(4):
            meta = subblock_bytes(out, 16, sub)[16 * 16 :]
            offsets = np.frombuffer(meta[:32].tobytes(), dtype="<f2")
            scales = np.frombuffer(meta[32:].tobytes(), dtype="<f2")
            self.assertTrue((scales == np.float16(sub + 1)).all(), sub)
            self.assertTrue((offsets == np.float16(-0.5 * (sub + 5))).all(), sub)

    def test_metadata_for_the_last_four_sub_blocks_uses_the_high_bits(self):
        blocks = np.zeros((1, 1, BLOCK_BYTES), dtype=np.uint8)
        blocks[0, 0, 0:2] = np.array([1.0], dtype="<f2").view(np.uint8)
        blocks[0, 0, 2:4] = np.array([1.0], dtype="<f2").view(np.uint8)
        blocks[0, 0, 4] = 0x41  # sub-block 0 scale 1, high bits 01 -> sub-block 4 scale gets 0x10
        blocks[0, 0, 8] = 0x80  # sub-block 0 min 0, high bits 10 -> sub-block 4 min gets 0x20
        blocks[0, 0, 12] = 0x53  # sub-block 4: scale low nibble 3, min low nibble 5
        out = tyle.pack_q4_K_kleidiai(blocks, 1, 256, 128)[0]
        meta = subblock_bytes(out, 16, 4)[16 * 16 :]
        self.assertEqual(float(np.frombuffer(meta[32:34].tobytes(), dtype="<f2")[0]), 3 + 16)
        self.assertEqual(float(np.frombuffer(meta[:2].tobytes(), dtype="<f2")[0]), -(5 + 32))

    def test_metadata_rows_are_permuted_first_half_to_even_slots(self):
        blocks = np.zeros((2, 1, BLOCK_BYTES), dtype=np.uint8)
        for row, d in enumerate((1.0, 2.0)):
            blocks[row, 0, 0:2] = np.array([d], dtype="<f2").view(np.uint8)
            blocks[row, 0, 4] = 1  # sub-block 0 scale 1
        out = tyle.pack_q4_K_kleidiai(blocks, 2, 256, 128)[0]  # nr = 16: rows 2.. repeat row 1
        scales = np.frombuffer(subblock_bytes(out, 16, 0)[16 * 16 + 32 :].tobytes(), dtype="<f2")
        self.assertEqual(float(scales[0]), 1.0)  # row 0 goes to slot 0
        self.assertEqual(float(scales[2]), 2.0)  # row 1 goes to slot 2
        self.assertEqual(float(scales[1]), 2.0)  # row 8 (a copy of row 1) goes to slot 1
        self.assertEqual(int((scales == np.float16(1.0)).sum()), 1)

    def test_scales_are_rounded_to_fp16_from_float32_products(self):
        blocks = np.zeros((1, 1, BLOCK_BYTES), dtype=np.uint8)
        d = np.float16(1.0009765625)  # 1 + 2**-10
        blocks[0, 0, 0:2] = np.array([d], dtype="<f2").view(np.uint8)
        blocks[0, 0, 4] = 3
        out = tyle.pack_q4_K_kleidiai(blocks, 1, 256, 128)[0]
        scales = np.frombuffer(subblock_bytes(out, 16, 0)[16 * 16 + 32 :].tobytes(), dtype="<f2")
        self.assertEqual(float(scales[0]), float(np.float16(np.float32(d) * np.float32(3))))
        self.assertNotEqual(float(scales[0]), float(np.float32(d) * np.float32(3)))  # the fp16 rounding is visible

    def test_missing_rows_repeat_the_last_row(self):
        blocks = random_blocks(5, 1, seed=3)
        padded = np.concatenate([blocks, np.repeat(blocks[-1:], 11, axis=0)])
        np.testing.assert_array_equal(
            tyle.pack_q4_K_kleidiai(blocks, 5, 256, 128), tyle.pack_q4_K_kleidiai(padded, 16, 256, 128)
        )

    def test_accepts_bytes(self):
        blocks = random_blocks(3, 1, seed=4)
        np.testing.assert_array_equal(
            tyle.pack_q4_K_kleidiai(blocks.tobytes(), 3, 256, 128), tyle.pack_q4_K_kleidiai(blocks, 3, 256, 128)
        )

    def test_rejects_bad_inputs(self):
        with self.assertRaisesRegex(ValueError, "multiple"):
            tyle.pack_q4_K_kleidiai(b"\0" * 144, 1, 128, 128)
        with self.assertRaisesRegex(ValueError, "need"):
            tyle.pack_q4_K_kleidiai(b"\0" * 143, 1, 256, 128)
        with self.assertRaises(ValueError):
            tyle.pack_q4_K_kleidiai(b"", 0, 256, 128)
        with self.assertRaisesRegex(ValueError, "svl_bits"):
            tyle.pack_q4_K_kleidiai(random_blocks(1, 1), 1, 256, 100)


class TensorTests(TmpDirTestCase):
    def test_roundtrip(self):
        blocks = random_blocks(40, 2, seed=5)
        tensor = tyle.make_q4_K_kleidiai_tensor("w", blocks, 40, 512, 256)
        t = self.write_and_load([tensor]).tensor("w")
        self.assertEqual((t.encoding, t.tile_layout, t.quant_bits, t.dims), (C.ENC_GROUPWISE, C.LAYOUT_SIMD_BLOCKED, 4, (40, 512)))
        self.assertEqual(t.extras["kleidiai.source_quant"], "q4_K")
        self.assertEqual(
            t.extras["kleidiai.pack_function"],
            "kai_matmul_pack_rhs_nxk_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme",
        )
        self.assertEqual(
            (t.extras["kleidiai.recipe"], t.extras["kleidiai.svl_bits"], t.extras["kleidiai.nr"], t.extras["kleidiai.kr"],
             t.extras["kleidiai.sr"], t.extras["kleidiai.bl"]),
            ("sme2", 256, 32, 4, 2, 32),
        )
        self.assertEqual(t.extras["kleidiai.scale_precision"], "fp16")
        view = tyle.q4_K_kleidiai_view(t, expected_svl_bits=256)
        self.assertEqual(view.shape, (2, 16 * 32 * 20))
        np.testing.assert_array_equal(view, tyle.pack_q4_K_kleidiai(blocks, 40, 512, 256))

    def test_view_rejects_other_svl(self):
        tensor = tyle.make_q4_K_kleidiai_tensor("w", random_blocks(4, 1), 4, 256, 256)
        with self.assertRaisesRegex(ValueError, "SVL 256 bits, this CPU has 512"):
            tyle.q4_K_kleidiai_view(tensor, expected_svl_bits=512)

    def test_view_rejects_other_kleidiai_version(self):
        tensor = tyle.make_q4_K_kleidiai_tensor("w", random_blocks(4, 1), 4, 256, 128)
        tensor.extras["kleidiai.version"] = "v1.0.0"
        with self.assertRaisesRegex(ValueError, "v1.0.0"):
            tyle.q4_K_kleidiai_view(tensor, expected_svl_bits=128)

    def test_view_rejects_inconsistent_metadata(self):
        tensor = tyle.make_q4_K_kleidiai_tensor("w", random_blocks(4, 1), 4, 256, 128)
        tensor.extras["kleidiai.nr"] = 64
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            tyle.q4_K_kleidiai_view(tensor, expected_svl_bits=128)

    def test_view_rejects_wrong_pack_function(self):
        tensor = tyle.make_q4_K_kleidiai_tensor("w", random_blocks(4, 1), 4, 256, 128)
        tensor.extras["kleidiai.pack_function"] = "other"
        with self.assertRaisesRegex(ValueError, "packed with other"):
            tyle.q4_K_kleidiai_view(tensor, expected_svl_bits=128)

    def test_views_reject_each_others_tensors(self):
        q4k = tyle.make_q4_K_kleidiai_tensor("w", random_blocks(4, 1), 4, 256, 128)
        with self.assertRaisesRegex(ValueError, "not a KleidiAI Q4_K"):
            tyle.q4_K_kleidiai_view(tyle.Tensor("w", (4,), np.zeros(4, dtype=np.uint8)), expected_svl_bits=128)
        q8 = tyle.make_q8_0_kleidiai_tensor("w", np.zeros((4, 1, 34), dtype=np.uint8), 4, 32, "dotprod")
        with self.assertRaisesRegex(ValueError, "not a KleidiAI Q4_K"):
            tyle.q4_K_kleidiai_view(q8, expected_svl_bits=128)
        with self.assertRaisesRegex(ValueError, "not a KleidiAI Q4_0"):
            tyle.q4_0_kleidiai_sme2_view(q4k, expected_svl_bits=128)
        with self.assertRaisesRegex(ValueError, "not a KleidiAI Q8_0"):
            tyle.q8_0_kleidiai_view(q4k)
        with self.assertRaisesRegex(ValueError, "not a KleidiAI Q6_K"):
            tyle.q6_K_kleidiai_view(q4k)
