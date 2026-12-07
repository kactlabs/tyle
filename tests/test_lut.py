"""LUT (T-MAC) packing tests."""

import unittest

import numpy as np

import tyle
from tyle import constants as C
from tyle.lut import LutParams

from .common import TmpDirTestCase

# smallest shape the default tuning accepts for 2-bit weights: M*bits % bm == 0, (K/g) % kfactor == 0
PARAMS = LutParams(bits=2)
M, K, GROUP = 256, 64, 32


def make_inputs(seed=0):
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 1 << PARAMS.bits, size=(M, K), dtype=np.uint8)
    scales = rng.uniform(0.1, 1.0, size=(M, K // GROUP)).astype(np.float32)
    zeros = rng.uniform(-1.0, 1.0, size=(M, K // GROUP)).astype(np.float32)
    return w, scales, zeros


def bit_count(a):
    return int(np.unpackbits(np.ascontiguousarray(a).view(np.uint8)).sum())


class ParamsTests(unittest.TestCase):
    def test_packed_shape(self):
        self.assertEqual(PARAMS.packed_shape(M, K), (1, 16, 256))

    def test_valid_shape_passes(self):
        PARAMS.validate(M, K)

    def test_rejects_bad_bits(self):
        with self.assertRaisesRegex(ValueError, "bits"):
            LutParams(bits=5).validate(M, K)

    def test_rejects_bad_g(self):
        with self.assertRaisesRegex(ValueError, "g must"):
            LutParams(bits=2, g=3).validate(M, K)

    def test_rejects_k_not_multiple_of_g(self):
        with self.assertRaisesRegex(ValueError, "K="):
            PARAMS.validate(M, 62)

    def test_rejects_k_over_g_not_multiple_of_kfactor(self):
        with self.assertRaisesRegex(ValueError, "kfactor"):
            PARAMS.validate(M, 68)

    def test_rejects_m_times_bits_not_multiple_of_bm(self):
        with self.assertRaisesRegex(ValueError, "bm"):
            PARAMS.validate(128, K)


class PackTests(unittest.TestCase):
    def test_output_shapes(self):
        w, scales, zeros = make_inputs()
        packed, packed_scales = tyle.pack_lut_weights(w, scales, zeros, PARAMS)
        self.assertEqual(packed.shape, PARAMS.packed_shape(M, K))
        self.assertEqual(packed.dtype, np.uint8)
        self.assertEqual(packed_scales.shape[0], M * PARAMS.bits // PARAMS.bm)

    def test_packing_is_a_bit_permutation(self):
        w, scales, _ = make_inputs(1)
        packed, _ = tyle.pack_lut_weights(w, scales, None, PARAMS)
        self.assertEqual(packed.size, M * K * PARAMS.bits // 8)
        self.assertEqual(bit_count(packed), bit_count(w))

    def test_is_deterministic(self):
        w, scales, zeros = make_inputs(2)
        a = tyle.pack_lut_weights(w, scales, zeros, PARAMS)
        b = tyle.pack_lut_weights(w, scales, zeros, PARAMS)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])

    def test_all_zero_weights_pack_to_zero(self):
        _, scales, _ = make_inputs()
        packed, _ = tyle.pack_lut_weights(np.zeros((M, K), dtype=np.uint8), scales, None, PARAMS)
        self.assertFalse(packed.any())

    def test_one_changed_weight_changes_exactly_that_many_bits(self):
        w, scales, _ = make_inputs(3)
        w[10, 5] = 0
        base, _ = tyle.pack_lut_weights(w, scales, None, PARAMS)
        w[10, 5] = 3
        changed, _ = tyle.pack_lut_weights(w, scales, None, PARAMS)
        self.assertEqual(bit_count(base ^ changed), 2)

    def test_zeros_are_stacked_with_scales(self):
        w, scales, zeros = make_inputs(4)
        _, without = tyle.pack_lut_weights(w, scales, None, PARAMS)
        _, with_zeros = tyle.pack_lut_weights(w, scales, zeros, PARAMS)
        self.assertEqual(with_zeros.size, 2 * without.size)

    def test_rejects_values_without_bias_applied(self):
        w, scales, _ = make_inputs()
        w[0, 0] = 1 << PARAMS.bits
        with self.assertRaisesRegex(ValueError, "bias"):
            tyle.pack_lut_weights(w, scales, None, PARAMS)

    def test_rejects_wrong_dtype_and_rank(self):
        _, scales, _ = make_inputs()
        with self.assertRaises(ValueError):
            tyle.pack_lut_weights(np.zeros((M, K), dtype=np.int8), scales, None, PARAMS)
        with self.assertRaises(ValueError):
            tyle.pack_lut_weights(np.zeros(K, dtype=np.uint8), scales, None, PARAMS)

    def test_rejects_zeros_with_other_shape(self):
        w, scales, zeros = make_inputs()
        with self.assertRaisesRegex(ValueError, "zeros"):
            tyle.pack_lut_weights(w, scales, zeros[:, :1], PARAMS)


class TensorTests(TmpDirTestCase):
    def test_roundtrip_and_view(self):
        w, scales, zeros = make_inputs(5)
        tensors = tyle.make_lut_tensors("blk.0.attn_q", w, scales, zeros, PARAMS)
        self.assertEqual([t.name for t in tensors], ["blk.0.attn_q", "blk.0.attn_q.scales"])
        loaded = self.write_and_load(tensors)
        self.assertTrue(loaded.flags & C.FLAG_HAS_LUT)

        t = loaded.tensor("blk.0.attn_q")
        self.assertEqual((t.encoding, t.tile_layout, t.quant_bits), (C.ENC_LUT, C.LAYOUT_LUT_INDEXED, PARAMS.bits))
        self.assertEqual(t.extras["lut.scales_tensor"], "blk.0.attn_q.scales")
        self.assertIs(t.extras["lut.has_zeros"], True)
        self.assertEqual(t.extras["lut.group_size"], GROUP)

        packed, packed_scales = tyle.pack_lut_weights(w, scales, zeros, PARAMS)
        np.testing.assert_array_equal(tyle.lut_view(t, expected=PARAMS), packed)
        scale_tensor = loaded.tensor("blk.0.attn_q.scales")
        self.assertEqual(scale_tensor.dims, packed_scales.shape)
        np.testing.assert_array_equal(scale_tensor.data, packed_scales)

    def test_stored_params_roundtrip(self):
        w, scales, _ = make_inputs()
        loaded = self.write_and_load(tyle.make_lut_tensors("w", w, scales, None, PARAMS))
        self.assertEqual(tyle.lut_params(loaded.tensor("w")), PARAMS)

    def test_view_rejects_tuning_mismatch(self):
        w, scales, _ = make_inputs()
        loaded = self.write_and_load(tyle.make_lut_tensors("w", w, scales, None, PARAMS))
        other = LutParams(bits=2, kfactor=8)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            tyle.lut_view(loaded.tensor("w"), expected=other)

    def test_view_rejects_non_lut_tensor(self):
        raw = tyle.Tensor("w", (4,), np.zeros(4, dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "not LUT"):
            tyle.lut_view(raw)

    def test_view_rejects_missing_parameter(self):
        w, scales, _ = make_inputs()
        tensor = tyle.make_lut_tensors("w", w, scales, None, PARAMS)[0]
        del tensor.extras["lut.bm"]
        with self.assertRaisesRegex(ValueError, "missing"):
            tyle.lut_view(tensor)
