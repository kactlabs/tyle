"""KleidiAI Q8_0 packer tests: requantization, packing, tensors."""

import math
import unittest

import numpy as np

import tyle
from tyle import constants as C
from tyle.kleidiai_q8 import BLOCK_BYTES, QK8_0, Q8Recipe

from .common import TmpDirTestCase


def make_blocks(d_values, qs_rows):
    """ggml block_q8_0 bytes. d_values: (n, kb) floats; qs_rows: (n, kb, 32) ints."""
    d = np.asarray(d_values, dtype="<f2")
    qs = np.asarray(qs_rows, dtype=np.int8)
    n, kb = d.shape
    raw = np.empty((n, kb, BLOCK_BYTES), dtype=np.uint8)
    raw[..., :2] = d.view(np.uint8).reshape(n, kb, 2)
    raw[..., 2:] = qs.view(np.uint8)
    return raw


def random_blocks(n, kb, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.uniform(0.01, 2.0, size=(n, kb)) * rng.choice([-1.0, 1.0], size=(n, kb))
    return make_blocks(d, rng.integers(-128, 128, size=(n, kb, QK8_0)))


def lround(x):
    """C lround: half away from zero."""
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def reference_requantize(blocks):
    """Scalar port of the Q8_0 loop in llama.cpp's KleidiAI repack, with float32 arithmetic."""
    n, kb, _ = blocks.shape
    qdata = np.zeros((n, kb * QK8_0), dtype=np.int8)
    scales = np.zeros(n, dtype=np.float32)
    f32 = np.float32
    for row in range(n):
        values = []
        for b in range(kb):
            d = f32(blocks[row, b, :2].copy().view("<f2")[0])
            for q in blocks[row, b, 2:].view(np.int8):
                values.append(d * f32(q))
        max_abs = f32(0)
        for v in values:
            max_abs = max(max_abs, abs(v))
        scale = max_abs / f32(127) if max_abs > 0 else f32(0)
        scales[row] = scale
        inv = f32(1) / scale if scale > 0 else f32(0)
        for i, v in enumerate(values):
            q = lround(float(v * inv)) if scale > 0 else 0
            qdata[row, i] = max(-127, min(127, q))
    return qdata, scales


def reference_pack(qdata, scales, nr, kr):
    """Direct port of kai_run_rhs_pack_nxk_qsi8cxp_qsi8cx_neon (sr=1, lhs_zero_point=1, no bias)."""
    n, k = qdata.shape
    k_internal = -(-k // 32) * 32
    out = bytearray()
    for group in range(-(-n // nr)):
        quants = bytearray()
        sums = [0] * nr
        for sb in range(k_internal // kr):
            for nr_idx in range(nr):
                row = min(group * nr + nr_idx, n - 1)
                for i in range(kr):
                    kk = sb * kr + i
                    v = int(qdata[row, kk]) if kk < k else 0
                    quants.append(v & 0xFF)
                    sums[nr_idx] += v
        out += quants
        for s in sums:
            out += int(s).to_bytes(4, "little", signed=True)
        for i in range(nr):
            out += np.float32(scales[min(group * nr + i, n - 1)]).tobytes()
        out += bytes(4 * nr)  # bias
    return bytes(out)


class RecipeTests(unittest.TestCase):
    def test_fixed_recipes_match_the_llama_cpp_kernels(self):
        got = {n: (tyle.q8_recipe(n).nr, tyle.q8_recipe(n).kr, tyle.q8_recipe(n).sr) for n in ("dotprod", "i8mm", "sve")}
        self.assertEqual(got, {"dotprod": (4, 4, 1), "i8mm": (4, 8, 1), "sve": (8, 8, 1)})

    def test_sme_recipe_follows_the_vector_length(self):
        for svl, nr in ((128, 16), (512, 64), (2048, 256)):
            r = tyle.q8_recipe("sme", svl)
            self.assertEqual((r.nr, r.kr, r.sr, r.svl_bits), (nr, 4, 1, svl))

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "unknown"):
            tyle.q8_recipe("avx2")
        with self.assertRaisesRegex(ValueError, "needs svl_bits"):
            tyle.q8_recipe("sme")
        with self.assertRaisesRegex(ValueError, "only applies"):
            tyle.q8_recipe("i8mm", 256)
        with self.assertRaisesRegex(ValueError, "svl_bits"):
            tyle.q8_recipe("sme", 100)


class RequantizeTests(unittest.TestCase):
    def test_matches_scalar_reference(self):
        for n, kb in ((1, 1), (4, 2), (7, 3)):
            blocks = random_blocks(n, kb, seed=n * 10 + kb)
            q, s = tyle.requantize_q8_0_per_channel(blocks, n, kb * QK8_0)
            want_q, want_s = reference_requantize(blocks)
            np.testing.assert_array_equal(q, want_q)
            np.testing.assert_array_equal(s.view(np.uint32), want_s.view(np.uint32))

    def test_output_dtypes_and_shapes(self):
        q, s = tyle.requantize_q8_0_per_channel(random_blocks(3, 2), 3, 64)
        self.assertEqual((q.dtype, q.shape), (np.int8, (3, 64)))
        self.assertEqual((s.dtype, s.shape), (np.float32, (3,)))

    def test_single_scale_row_is_reproduced(self):
        qs = np.zeros((1, 1, 32), dtype=np.int8)
        qs[0, 0, :3] = [127, -64, 3]
        q, s = tyle.requantize_q8_0_per_channel(make_blocks([[1.0]], qs), 1, 32)
        self.assertEqual(float(s[0]), 1.0)
        self.assertEqual(q[0, :3].tolist(), [127, -64, 3])

    def test_is_lossy_when_block_scales_differ(self):
        # block 0 holds magnitudes up to 127, block 1 tiny values: one row scale rounds block 1 away
        qs = np.zeros((1, 2, 32), dtype=np.int8)
        qs[0, 0, :] = 127
        qs[0, 1, :] = 1
        blocks = make_blocks([[1.0, 0.01]], qs)
        q, s = tyle.requantize_q8_0_per_channel(blocks, 1, 64)
        self.assertEqual(float(s[0]), 1.0)
        self.assertTrue((q[0, :32] == 127).all())
        self.assertFalse(q[0, 32:].any())  # source value 0.01 became 0

    def test_never_produces_minus_128(self):
        qs = np.zeros((1, 1, 32), dtype=np.int8)
        qs[0, 0, 0] = -128
        q, _ = tyle.requantize_q8_0_per_channel(make_blocks([[1.0]], qs), 1, 32)
        self.assertEqual(int(q[0, 0]), -127)

    def test_zero_row_has_zero_scale_and_quants(self):
        blocks = random_blocks(2, 1)
        blocks[1, :, :2] = 0  # fp16 zero scale
        q, s = tyle.requantize_q8_0_per_channel(blocks, 2, 32)
        self.assertEqual(float(s[1]), 0.0)
        self.assertFalse(q[1].any())
        self.assertGreater(float(s[0]), 0.0)

    def test_rounds_half_away_from_zero(self):
        # block 0: d=2, q=127 gives the row maximum 254, so scale = 2 and the inverse 0.5 are exact.
        # block 1: d=1 values 1, -1, 3, -3 land on 0.5, -0.5, 1.5, -1.5 after scaling.
        qs = np.zeros((1, 2, 32), dtype=np.int8)
        qs[0, 0, 0] = 127
        qs[0, 1, :4] = [1, -1, 3, -3]
        q, s = tyle.requantize_q8_0_per_channel(make_blocks([[2.0, 1.0]], qs), 1, 64)
        self.assertEqual(float(s[0]), 2.0)
        self.assertEqual(q[0, 32:36].tolist(), [1, -1, 2, -2])  # round-half-to-even would give 0, 0, 2, -2

    def test_rejects_bad_inputs(self):
        with self.assertRaisesRegex(ValueError, "multiple"):
            tyle.requantize_q8_0_per_channel(b"\0" * 100, 1, 40)
        with self.assertRaisesRegex(ValueError, "need"):
            tyle.requantize_q8_0_per_channel(b"\0" * 33, 1, 32)
        with self.assertRaises(ValueError):
            tyle.requantize_q8_0_per_channel(b"", 0, 32)


class PackTests(unittest.TestCase):
    def test_matches_explicit_loop_reference_for_every_fixed_recipe(self):
        for name in ("dotprod", "i8mm", "sve"):
            r = tyle.q8_recipe(name)
            for n in (1, r.nr - 1, r.nr, r.nr + 1, r.nr * 2 + 3):
                for k in (32, 96):
                    blocks = random_blocks(n, k // 32, seed=n + k)
                    qdata, scales = tyle.requantize_q8_0_per_channel(blocks, n, k)
                    got = tyle.pack_qsi8cx(qdata, scales, r)
                    self.assertEqual(got.tobytes(), reference_pack(qdata, scales, r.nr, r.kr), f"{name} N={n} K={k}")

    def test_matches_explicit_loop_reference_for_sme(self):
        for svl in (128, 256):
            r = tyle.q8_recipe("sme", svl)
            for n in (1, r.nr, r.nr + 1):
                blocks = random_blocks(n, 2, seed=svl + n)
                qdata, scales = tyle.requantize_q8_0_per_channel(blocks, n, 64)
                got = tyle.pack_qsi8cx(qdata, scales, r)
                self.assertEqual(got.tobytes(), reference_pack(qdata, scales, r.nr, r.kr), f"SVL={svl} N={n}")

    def test_k_is_zero_padded_to_a_multiple_of_32(self):
        rng = np.random.default_rng(3)
        qdata = rng.integers(-127, 128, size=(4, 40), dtype=np.int8)
        scales = rng.uniform(0.1, 1.0, size=4).astype(np.float32)
        r = tyle.q8_recipe("i8mm")
        got = tyle.pack_qsi8cx(qdata, scales, r)
        self.assertEqual(got.shape, (1, 4 * (64 + 12)))
        self.assertEqual(got.tobytes(), reference_pack(qdata, scales, r.nr, r.kr))

    def test_missing_rows_repeat_the_last_row(self):
        rng = np.random.default_rng(4)
        qdata = rng.integers(-127, 128, size=(5, 32), dtype=np.int8)
        scales = rng.uniform(0.1, 1.0, size=5).astype(np.float32)
        r = tyle.q8_recipe("dotprod")
        padded_q = np.concatenate([qdata, np.repeat(qdata[-1:], 3, axis=0)])
        padded_s = np.concatenate([scales, np.repeat(scales[-1:], 3)])
        np.testing.assert_array_equal(tyle.pack_qsi8cx(qdata, scales, r), tyle.pack_qsi8cx(padded_q, padded_s, r))

    def test_sums_include_the_lhs_zero_point_of_one(self):
        qdata = np.full((4, 32), 3, dtype=np.int8)
        out = tyle.pack_qsi8cx(qdata, np.ones(4, dtype=np.float32), tyle.q8_recipe("dotprod"))[0]
        sums = np.frombuffer(out[4 * 32 : 4 * 32 + 16].tobytes(), dtype="<i4")
        self.assertEqual(sums.tolist(), [96] * 4)

    def test_scales_follow_the_sums_and_bias_is_zero(self):
        qdata = np.zeros((4, 32), dtype=np.int8)
        scales = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32)
        out = tyle.pack_qsi8cx(qdata, scales, tyle.q8_recipe("dotprod"))[0]
        self.assertEqual(np.frombuffer(out[128 + 16 : 128 + 32].tobytes(), dtype="<f4").tolist(), scales.tolist())
        self.assertFalse(out[128 + 32 :].any())

    def test_packed_size(self):
        r = tyle.q8_recipe("dotprod")
        self.assertEqual(tyle.q8_packed_size(4, 32, r), 4 * (32 + 12))
        self.assertEqual(tyle.q8_packed_size(5, 32, r), 8 * (32 + 12))
        self.assertEqual(tyle.q8_packed_size(4, 40, r), 4 * (64 + 12))

    def test_pack_q8_0_equals_requantize_then_pack(self):
        blocks = random_blocks(6, 2, seed=5)
        r = tyle.q8_recipe("i8mm")
        qdata, scales = tyle.requantize_q8_0_per_channel(blocks, 6, 64)
        np.testing.assert_array_equal(tyle.pack_q8_0_kleidiai(blocks, 6, 64, "i8mm"), tyle.pack_qsi8cx(qdata, scales, r))

    def test_rejects_bad_inputs(self):
        r = tyle.q8_recipe("dotprod")
        with self.assertRaisesRegex(ValueError, "int8"):
            tyle.pack_qsi8cx(np.zeros((4, 32), dtype=np.int16), np.zeros(4, dtype=np.float32), r)
        with self.assertRaisesRegex(ValueError, "float32"):
            tyle.pack_qsi8cx(np.zeros((4, 32), dtype=np.int8), np.zeros(4, dtype=np.float64), r)
        with self.assertRaisesRegex(ValueError, "float32"):
            tyle.pack_qsi8cx(np.zeros((4, 32), dtype=np.int8), np.zeros(3, dtype=np.float32), r)
        with self.assertRaisesRegex(ValueError, "empty"):
            tyle.pack_qsi8cx(np.zeros((0, 32), dtype=np.int8), np.zeros(0, dtype=np.float32), r)
        with self.assertRaisesRegex(ValueError, "kr"):
            tyle.pack_qsi8cx(np.zeros((4, 32), dtype=np.int8), np.zeros(4, dtype=np.float32), Q8Recipe("bad", nr=4, kr=5))


class TensorTests(TmpDirTestCase):
    def test_roundtrip_for_every_recipe(self):
        cases = [("dotprod", None), ("i8mm", None), ("sve", None), ("sme", 256)]
        for recipe, svl in cases:
            r = tyle.q8_recipe(recipe, svl)
            n, k = r.nr + 3, 96
            blocks = random_blocks(n, 3, seed=11)
            tensor = tyle.make_q8_0_kleidiai_tensor("w", blocks, n, k, recipe, svl)
            t = self.write_and_load([tensor], path=self.path(f"{recipe}.tyle")).tensor("w")
            self.assertEqual((t.encoding, t.tile_layout, t.quant_bits), (C.ENC_GROUPWISE, C.LAYOUT_SIMD_BLOCKED, 8))
            self.assertEqual(t.dims, (n, k))
            self.assertEqual(t.extras["kleidiai.source_quant"], "q8_0")
            self.assertEqual(t.extras["kleidiai.pack_function"], "kai_run_rhs_pack_nxk_qsi8cxp_qsi8cx_neon")
            self.assertEqual(t.extras["kleidiai.version"], "v1.32.0")
            self.assertEqual((t.extras["kleidiai.nr"], t.extras["kleidiai.kr"], t.extras["kleidiai.sr"]), (r.nr, r.kr, 1))
            self.assertEqual(t.extras["kleidiai.requantization"], "per_channel_max_abs_127")
            self.assertEqual(t.extras["kleidiai.padding_rows"], "repeat_last")
            view = tyle.q8_0_kleidiai_view(t, expected_svl_bits=svl)
            self.assertEqual(view.shape, (2, r.nr * (k + 12)))
            np.testing.assert_array_equal(view, tyle.pack_q8_0_kleidiai(blocks, n, k, recipe, svl))

    def test_only_sme_tensors_store_the_svl(self):
        self.assertNotIn("kleidiai.svl_bits", tyle.make_q8_0_kleidiai_tensor("w", random_blocks(4, 1), 4, 32, "dotprod").extras)
        sme = tyle.make_q8_0_kleidiai_tensor("w", random_blocks(4, 1), 4, 32, "sme", 128)
        self.assertEqual(sme.extras["kleidiai.svl_bits"], 128)

    def test_sme_view_rejects_other_svl(self):
        tensor = tyle.make_q8_0_kleidiai_tensor("w", random_blocks(4, 1), 4, 32, "sme", 256)
        with self.assertRaisesRegex(ValueError, "SVL 256 bits, this CPU has 512"):
            tyle.q8_0_kleidiai_view(tensor, expected_svl_bits=512)
        with self.assertRaisesRegex(ValueError, "SVL 256 bits, this CPU has None"):
            tyle.q8_0_kleidiai_view(tensor)

    def test_view_rejects_other_kleidiai_version(self):
        tensor = tyle.make_q8_0_kleidiai_tensor("w", random_blocks(4, 1), 4, 32, "dotprod")
        tensor.extras["kleidiai.version"] = "v1.0.0"
        with self.assertRaisesRegex(ValueError, "v1.0.0"):
            tyle.q8_0_kleidiai_view(tensor)
        self.assertEqual(tyle.q8_0_kleidiai_view(tensor, expected_version="v1.0.0").shape, (1, 4 * 44))

    def test_view_rejects_inconsistent_metadata(self):
        tensor = tyle.make_q8_0_kleidiai_tensor("w", random_blocks(4, 1), 4, 32, "i8mm")
        tensor.extras["kleidiai.kr"] = 4
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            tyle.q8_0_kleidiai_view(tensor)

    def test_view_rejects_other_tensor_kinds(self):
        with self.assertRaisesRegex(ValueError, "not a KleidiAI Q8_0"):
            tyle.q8_0_kleidiai_view(tyle.Tensor("w", (4,), np.zeros(4, dtype=np.uint8)))
        q4 = tyle.make_q4_0_kleidiai_tensor("w", np.zeros((4, 1, 18), dtype=np.uint8), 4, 32, "4x4")
        with self.assertRaisesRegex(ValueError, "not a KleidiAI Q8_0"):
            tyle.q8_0_kleidiai_view(q4)

    def test_q4_views_reject_a_q8_tensor(self):
        q8 = tyle.make_q8_0_kleidiai_tensor("w", random_blocks(4, 1), 4, 32, "dotprod")
        with self.assertRaisesRegex(ValueError, "not a KleidiAI Q4_0"):
            tyle.q4_0_kleidiai_view(q8)
        with self.assertRaisesRegex(ValueError, "not a KleidiAI Q4_0"):
            tyle.q4_0_kleidiai_sme2_view(q8, expected_svl_bits=256)

    def test_view_rejects_wrong_pack_function(self):
        tensor = tyle.make_q8_0_kleidiai_tensor("w", random_blocks(4, 1), 4, 32, "dotprod")
        tensor.extras["kleidiai.pack_function"] = "other"
        with self.assertRaisesRegex(ValueError, "packed with other"):
            tyle.q8_0_kleidiai_view(tensor)
