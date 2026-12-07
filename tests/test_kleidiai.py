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
