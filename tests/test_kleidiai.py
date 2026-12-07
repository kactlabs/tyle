"""KleidiAI Q4_0 packer tests."""

import unittest

import numpy as np

import tyle
from tyle import constants as C
from tyle.arm import BLOCK_BYTES, QK4_0
from tyle.kleidiai import RECIPES

from .common import TmpDirTestCase


def random_blocks(n, kb, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(n, kb, BLOCK_BYTES), dtype=np.uint8)


def reference_pack(blocks, nr, kr):
    """Direct port of kai_run_rhs_pack_nxk_qsi4c32pscalef16_qsu4c32s16s0 (bl=32, sr=2) with explicit loops."""
    n, kb, _ = blocks.shape
    segment = kr // 2
    out = bytearray()
    for y in range(0, n, nr):
        for x in range(kb):
            for i in range(nr):
                out += bytes(blocks[min(y + i, n - 1), x, :2])
            for s in range(QK4_0 // kr):
                for i in range(nr):
                    chunk = blocks[min(y + i, n - 1), x, 2 + s * segment : 2 + (s + 1) * segment]
                    out += bytes(b ^ 0x88 for b in chunk)
    return bytes(out)


class RecipeTests(unittest.TestCase):
    def test_recipes_match_the_llama_cpp_kernels(self):
        got = {name: (r.nr, r.kr, r.sr, r.bl) for name, r in RECIPES.items()}
        self.assertEqual(got, {"4x4": (4, 8, 2, 32), "4x8": (4, 16, 2, 32), "8x8": (8, 16, 2, 32)})

    def test_version_is_the_one_llama_cpp_pins(self):
        self.assertEqual(tyle.KLEIDIAI_VERSION, "v1.32.0")

    def test_unknown_recipe(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            tyle.kleidiai_recipe("16x1")

    def test_packed_size_rounds_rows_up(self):
        self.assertEqual(tyle.kleidiai_packed_size(5, 64, "4x4"), 2 * 2 * 72)
        self.assertEqual(tyle.kleidiai_packed_size(8, 32, "8x8"), 144)
        self.assertEqual(tyle.kleidiai_packed_size(9, 32, "8x8"), 288)


class PackTests(unittest.TestCase):
    def test_matches_explicit_loop_reference(self):
        for name, r in RECIPES.items():
            for n in (1, r.nr - 1, r.nr, r.nr + 1, r.nr * 3, r.nr * 2 + 3):
                for kb in (1, 3):
                    blocks = random_blocks(n, kb, seed=n * 10 + kb)
                    got = tyle.pack_q4_0_kleidiai(blocks, n, kb * QK4_0, name)
                    self.assertEqual(got.tobytes(), reference_pack(blocks, r.nr, r.kr), f"{name} N={n} KB={kb}")

    def test_output_shape_and_size(self):
        for name, r in RECIPES.items():
            out = tyle.pack_q4_0_kleidiai(random_blocks(10, 2), 10, 64, name)
            self.assertEqual(out.shape, (-(-10 // r.nr), 2, tyle.q4_0_tile_bytes(name)))
            self.assertEqual(out.nbytes, tyle.kleidiai_packed_size(10, 64, name))

    def test_missing_rows_repeat_the_last_row(self):
        blocks = random_blocks(5, 1, seed=1)
        padded = np.concatenate([blocks, np.repeat(blocks[-1:], 3, axis=0)])
        got = tyle.pack_q4_0_kleidiai(blocks, 5, 32, "4x4")
        want = tyle.pack_q4_0_interleaved(padded, 8, 32, "4x4")
        np.testing.assert_array_equal(got, want)

    def test_equals_llama_cpp_interleave_when_rows_fit(self):
        for name, r in RECIPES.items():
            blocks = random_blocks(r.nr * 2, 3, seed=5)
            np.testing.assert_array_equal(
                tyle.pack_q4_0_kleidiai(blocks, r.nr * 2, 96, name),
                tyle.pack_q4_0_interleaved(blocks, r.nr * 2, 96, name),
            )

    def test_accepts_bytes(self):
        blocks = random_blocks(6, 2, seed=2)
        np.testing.assert_array_equal(
            tyle.pack_q4_0_kleidiai(blocks.tobytes(), 6, 64, "4x8"), tyle.pack_q4_0_kleidiai(blocks, 6, 64, "4x8")
        )

    def test_rejects_k_not_multiple_of_32(self):
        with self.assertRaisesRegex(ValueError, "multiple"):
            tyle.pack_q4_0_kleidiai(b"\0" * 100, 4, 40, "4x4")

    def test_rejects_wrong_byte_count(self):
        with self.assertRaisesRegex(ValueError, "need"):
            tyle.pack_q4_0_kleidiai(b"\0" * 71, 4, 32, "4x4")

    def test_rejects_nonpositive_sizes(self):
        with self.assertRaises(ValueError):
            tyle.pack_q4_0_kleidiai(b"", 0, 32, "4x4")

    def test_rejects_unknown_recipe(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            tyle.pack_q4_0_kleidiai(random_blocks(4, 1), 4, 32, "2x2")


def reference_sme2(blocks, nr):
    """Port of kai_run_rhs_pack_nxk_qsi4c32ps1s0scalef16_qsu4c32s16s0_neon (kr=4, sr=2, bl=32), scalar path.

    Rows past N are left zero, as in a zero-filled KleidiAI buffer.
    """
    n, kb, _ = blocks.shape
    groups = -(-n // nr)
    stride = nr * kb * BLOCK_BYTES
    quant_bytes = kb * 8 * nr * 2
    out = bytearray(groups * stride)
    for row in range(n):
        base = (row // nr) * stride
        col = row % nr
        for b in range(kb):
            src = blocks[row, b, 2:]  # 16 bytes
            for i in range(8):  # convert_s1s0_s16s0_scalar
                words = []
                for byte_idx in (2 * i, 2 * i + 1):
                    if byte_idx < 8:
                        k0 = byte_idx * 2
                        words.append((int(src[k0]) & 0xF) | ((int(src[k0 + 1]) << 4) & 0xFF))
                    else:
                        k0 = byte_idx * 2 - 16
                        words.append((int(src[k0]) >> 4) | (int(src[k0 + 1]) & 0xF0))
                pos = base + ((b * 8 + i) * nr + col) * 2
                out[pos] = words[0]
                out[pos + 1] = words[1]
            scale_pos = base + quant_bytes + (b * nr + col) * 2
            out[scale_pos : scale_pos + 2] = bytes(blocks[row, b, :2])
    return bytes(out)


class Sme2Tests(unittest.TestCase):
    def test_nr_is_four_times_the_vector_length_in_words(self):
        self.assertEqual([tyle.sme2_nr(s) for s in (128, 256, 512, 1024, 2048)], [16, 32, 64, 128, 256])

    def test_rejects_invalid_svl(self):
        for bad in (0, 64, 192, 4096):
            with self.assertRaisesRegex(ValueError, "svl_bits"):
                tyle.sme2_nr(bad)

    def test_packed_size_rounds_rows_up_to_a_group(self):
        self.assertEqual(tyle.kleidiai_sme2_packed_size(16, 32, 128), 16 * 18)
        self.assertEqual(tyle.kleidiai_sme2_packed_size(17, 64, 128), 2 * 16 * 2 * 18)
        self.assertEqual(tyle.kleidiai_sme2_packed_size(1, 32, 512), 64 * 18)

    def test_matches_scalar_reference(self):
        for svl in (128, 256, 512):
            nr = tyle.sme2_nr(svl)
            for n in (1, 3, nr - 1, nr, nr + 1, nr * 2 + 5):
                for kb in (1, 3):
                    blocks = random_blocks(n, kb, seed=svl + n + kb)
                    got = tyle.pack_q4_0_kleidiai_sme2(blocks, n, kb * QK4_0, svl)
                    self.assertEqual(got.tobytes(), reference_sme2(blocks, nr), f"SVL={svl} N={n} KB={kb}")

    def test_output_shape(self):
        out = tyle.pack_q4_0_kleidiai_sme2(random_blocks(40, 2), 40, 64, 256)
        self.assertEqual(out.shape, (2, 32 * 2 * 18))
        self.assertEqual(out.nbytes, tyle.kleidiai_sme2_packed_size(40, 64, 256))

    def test_weights_are_stored_in_natural_order_without_xor(self):
        n, svl = 20, 128  # nr = 16, so rows 16..19 land in a second group
        nr = tyle.sme2_nr(svl)
        blocks = np.zeros((n, 1, BLOCK_BYTES), dtype=np.uint8)
        nibble = lambda row, w: (3 * row + w) % 16  # distinct per (row, weight)
        for row in range(n):
            for w in range(32):
                blocks[row, 0, 2 + w % 16] |= nibble(row, w) << (4 * (w // 16))  # ggml: weight w+16 in the high nibble
        out = tyle.pack_q4_0_kleidiai_sme2(blocks, n, 32, svl)
        for row in range(n):
            group, col = divmod(row, nr)
            for w in range(32):
                word = (w // 4)
                pos = ((0 * 8 + word) * nr + col) * 2
                value = int.from_bytes(out[group, pos : pos + 2].tobytes(), "little")
                self.assertEqual((value >> (4 * (w % 4))) & 0xF, nibble(row, w), f"row {row} weight {w}")

    def test_zero_weights_stay_zero(self):
        blocks = np.zeros((16, 1, BLOCK_BYTES), dtype=np.uint8)
        self.assertFalse(tyle.pack_q4_0_kleidiai_sme2(blocks, 16, 32, 128).any())

    def test_scales_follow_the_quants_in_block_major_order(self):
        blocks = random_blocks(16, 2, seed=8)
        out = tyle.pack_q4_0_kleidiai_sme2(blocks, 16, 64, 128)[0]
        scales = out[16 * 2 * 8 * 2 :].reshape(2, 16, 2)  # (KB, nr, fp16 bytes)
        np.testing.assert_array_equal(scales, blocks[:, :, :2].transpose(1, 0, 2))

    def test_rows_past_n_are_zero(self):
        blocks = np.full((3, 1, BLOCK_BYTES), 0xFF, dtype=np.uint8)
        out = tyle.pack_q4_0_kleidiai_sme2(blocks, 3, 32, 128)[0]
        quant_words = out[: 8 * 16 * 2].reshape(8, 16, 2)
        self.assertTrue((quant_words[:, :3] == 0xFF).all())
        self.assertFalse(quant_words[:, 3:].any())
        scales = out[8 * 16 * 2 :].reshape(16, 2)
        self.assertFalse(scales[3:].any())

    def test_accepts_bytes(self):
        blocks = random_blocks(5, 2, seed=9)
        np.testing.assert_array_equal(
            tyle.pack_q4_0_kleidiai_sme2(blocks.tobytes(), 5, 64, 128), tyle.pack_q4_0_kleidiai_sme2(blocks, 5, 64, 128)
        )

    def test_rejects_bad_inputs(self):
        with self.assertRaisesRegex(ValueError, "multiple"):
            tyle.pack_q4_0_kleidiai_sme2(b"\0" * 100, 4, 40, 128)
        with self.assertRaisesRegex(ValueError, "need"):
            tyle.pack_q4_0_kleidiai_sme2(b"\0" * 71, 4, 32, 128)
        with self.assertRaises(ValueError):
            tyle.pack_q4_0_kleidiai_sme2(b"", 0, 32, 128)
        with self.assertRaisesRegex(ValueError, "svl_bits"):
            tyle.pack_q4_0_kleidiai_sme2(random_blocks(4, 1), 4, 32, 100)


class Sme2TensorTests(TmpDirTestCase):
    def make(self, n=40, kb=2, svl=256, seed=4):
        blocks = random_blocks(n, kb, seed=seed)
        return blocks, tyle.make_q4_0_kleidiai_sme2_tensor("w", blocks, n, kb * QK4_0, svl)

    def test_roundtrip(self):
        blocks, tensor = self.make()
        t = self.write_and_load([tensor]).tensor("w")
        self.assertEqual((t.encoding, t.tile_layout, t.quant_bits), (C.ENC_GROUPWISE, C.LAYOUT_SIMD_BLOCKED, 4))
        self.assertEqual(t.dims, (40, 64))
        self.assertEqual(t.extras["kleidiai.pack_function"], "kai_run_rhs_pack_nxk_qsi4c32ps1s0scalef16_qsu4c32s16s0_neon")
        self.assertEqual(
            (t.extras["kleidiai.recipe"], t.extras["kleidiai.svl_bits"], t.extras["kleidiai.nr"],
             t.extras["kleidiai.kr"], t.extras["kleidiai.sr"], t.extras["kleidiai.bl"]),
            ("sme2", 256, 32, 4, 2, 32),
        )
        self.assertEqual(t.extras["kleidiai.padding_rows"], "zero")
        view = tyle.q4_0_kleidiai_sme2_view(t, expected_svl_bits=256)
        self.assertEqual(view.shape, (2, 32 * 2 * 18))
        np.testing.assert_array_equal(view, tyle.pack_q4_0_kleidiai_sme2(blocks, 40, 64, 256))

    def test_view_rejects_other_svl(self):
        _, tensor = self.make()
        with self.assertRaisesRegex(ValueError, "SVL 256 bits, this CPU has 512"):
            tyle.q4_0_kleidiai_sme2_view(tensor, expected_svl_bits=512)

    def test_view_rejects_other_kleidiai_version(self):
        _, tensor = self.make()
        tensor.extras["kleidiai.version"] = "v1.0.0"
        with self.assertRaisesRegex(ValueError, "v1.0.0"):
            tyle.q4_0_kleidiai_sme2_view(tensor, expected_svl_bits=256)

    def test_view_rejects_inconsistent_metadata(self):
        _, tensor = self.make()
        tensor.extras["kleidiai.nr"] = 64
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            tyle.q4_0_kleidiai_sme2_view(tensor, expected_svl_bits=256)

    def test_sme2_view_rejects_neon_tensor(self):
        neon = tyle.make_q4_0_kleidiai_tensor("w", random_blocks(4, 1), 4, 32, "4x4")
        with self.assertRaisesRegex(ValueError, "packed with"):
            tyle.q4_0_kleidiai_sme2_view(neon, expected_svl_bits=256)

    def test_neon_view_rejects_sme2_tensor(self):
        _, tensor = self.make()
        with self.assertRaisesRegex(ValueError, "packed with"):
            tyle.q4_0_kleidiai_view(tensor)

    def test_view_rejects_other_tensor_kinds(self):
        with self.assertRaisesRegex(ValueError, "not a KleidiAI"):
            tyle.q4_0_kleidiai_sme2_view(tyle.Tensor("w", (4,), np.zeros(4, dtype=np.uint8)), expected_svl_bits=256)


class TensorTests(TmpDirTestCase):
    def test_roundtrip_with_rows_not_a_multiple_of_nr(self):
        blocks = random_blocks(6, 3, seed=3)
        tensor = tyle.make_q4_0_kleidiai_tensor("w", blocks, 6, 96, "4x4")
        t = self.write_and_load([tensor]).tensor("w")
        self.assertEqual((t.encoding, t.tile_layout, t.quant_bits), (C.ENC_GROUPWISE, C.LAYOUT_SIMD_BLOCKED, 4))
        self.assertEqual(t.dims, (6, 96))
        self.assertEqual(t.extras["kleidiai.version"], "v1.32.0")
        self.assertEqual(t.extras["kleidiai.pack_function"], "kai_run_rhs_pack_nxk_qsi4c32pscalef16_qsu4c32s16s0")
        self.assertEqual(
            (t.extras["kleidiai.nr"], t.extras["kleidiai.kr"], t.extras["kleidiai.sr"], t.extras["kleidiai.bl"]),
            (4, 8, 2, 32),
        )
        self.assertEqual((t.extras["kleidiai.lhs_zero_point"], t.extras["kleidiai.rhs_zero_point"]), (1, 8))
        view = tyle.q4_0_kleidiai_view(t)
        self.assertEqual(view.shape, (2, 3, 72))
        np.testing.assert_array_equal(view, tyle.pack_q4_0_kleidiai(blocks, 6, 96, "4x4"))

    def test_view_rejects_other_kleidiai_version(self):
        tensor = tyle.make_q4_0_kleidiai_tensor("w", random_blocks(4, 1), 4, 32, "4x4")
        tensor.extras["kleidiai.version"] = "v1.0.0"
        with self.assertRaisesRegex(ValueError, "v1.0.0"):
            tyle.q4_0_kleidiai_view(tensor)

    def test_view_accepts_an_explicitly_expected_version(self):
        tensor = tyle.make_q4_0_kleidiai_tensor("w", random_blocks(4, 1), 4, 32, "4x4")
        tensor.extras["kleidiai.version"] = "v1.0.0"
        self.assertEqual(tyle.q4_0_kleidiai_view(tensor, expected_version="v1.0.0").shape, (1, 1, 72))

    def test_view_rejects_inconsistent_recipe_metadata(self):
        tensor = tyle.make_q4_0_kleidiai_tensor("w", random_blocks(4, 1), 4, 32, "4x4")
        tensor.extras["kleidiai.kr"] = 16
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            tyle.q4_0_kleidiai_view(tensor)

    def test_view_rejects_unknown_recipe_in_file(self):
        tensor = tyle.make_q4_0_kleidiai_tensor("w", random_blocks(4, 1), 4, 32, "4x4")
        tensor.extras["kleidiai.recipe"] = "2x2"
        with self.assertRaisesRegex(ValueError, "unknown"):
            tyle.q4_0_kleidiai_view(tensor)

    def test_view_rejects_other_tensor_kinds(self):
        with self.assertRaisesRegex(ValueError, "not a KleidiAI"):
            tyle.q4_0_kleidiai_view(tyle.Tensor("w", (4,), np.zeros(4, dtype=np.uint8)))
        arm = tyle.make_q4_0_interleaved_tensor("w", random_blocks(4, 1), 4, 32, "4x4")
        with self.assertRaisesRegex(ValueError, "not a KleidiAI"):
            tyle.q4_0_kleidiai_view(arm)

    def test_interleave_view_rejects_kleidiai_tensor(self):
        tensor = tyle.make_q4_0_kleidiai_tensor("w", random_blocks(4, 1), 4, 32, "4x4")
        with self.assertRaises(ValueError):
            tyle.q4_0_interleaved_view(tensor)
