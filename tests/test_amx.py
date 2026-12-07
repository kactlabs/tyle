"""AMX packing tests: q8_0 quantizer, numpy tile packer, native packer, tensor round trip."""

import unittest

import numpy as np

import tyle
from tyle import constants as C
from tyle.amx import QK8_0, TILE_BYTES, TILE_K, TILE_N

from .common import TmpDirTestCase

try:
    from tyle import _amxpack
except ImportError:  # extension not built
    _amxpack = None


def random_q8_0(n, k, seed=0):
    rng = np.random.default_rng(seed)
    qs = rng.integers(-128, 128, size=(n, k), dtype=np.int8)
    d = rng.uniform(0.001, 2.0, size=(n, k // QK8_0)).astype(np.float16)
    return qs, d


def reference_tile(qs_block, d_block):
    """One 608-byte tile built with explicit loops from the layout in the amx.py docstring.

    qs_block: int8 (16, 32); d_block: float16 (16,).
    """
    quants = np.zeros((TILE_K // 4, TILE_N, 4), dtype=np.int8)
    for n in range(TILE_N):
        for kg in range(TILE_K // 4):
            for i in range(4):
                quants[kg, n, i] = qs_block[n, kg * 4 + i]
    comp = np.array([128 * int(qs_block[n].astype(np.int32).sum()) for n in range(TILE_N)], dtype="<i4")
    return quants.view(np.uint8).tobytes() + d_block.astype("<f2").tobytes() + comp.tobytes()


def raw_q8_0_blocks(qs, d):
    """ggml block_q8_0 bytes (fp16 d, then 32 int8) for N rows."""
    n, k = qs.shape
    kb = k // QK8_0
    raw = np.empty((n, kb, 2 + QK8_0), dtype=np.uint8)
    raw[..., :2] = d.astype("<f2").view(np.uint8).reshape(n, kb, 2)
    raw[..., 2:] = qs.reshape(n, kb, QK8_0).view(np.uint8)
    return raw


class QuantizeQ80Tests(unittest.TestCase):
    def test_integer_row_with_max_127_is_exact(self):
        x = np.zeros((1, 32), dtype=np.float32)
        x[0, 0], x[0, 1], x[0, 2] = 127.0, -64.0, 3.0
        qs, d = tyle.quantize_q8_0(x)
        self.assertEqual(float(d[0, 0]), 1.0)
        self.assertEqual(qs[0, :3].tolist(), [127, -64, 3])

    def test_zero_block_has_zero_scale_and_quants(self):
        qs, d = tyle.quantize_q8_0(np.zeros((2, 64), dtype=np.float32))
        self.assertFalse(qs.any())
        self.assertFalse(d.any())

    def test_rounds_half_away_from_zero(self):
        x = np.zeros((1, 32), dtype=np.float32)
        x[0, 0] = 127.0
        x[0, 1], x[0, 2] = 0.5, -0.5
        qs, _ = tyle.quantize_q8_0(x)
        self.assertEqual(qs[0, 1:3].tolist(), [1, -1])

    def test_output_dtypes_and_shapes(self):
        qs, d = tyle.quantize_q8_0(np.random.default_rng(0).normal(size=(3, 96)).astype(np.float32))
        self.assertEqual((qs.dtype, qs.shape), (np.int8, (3, 96)))
        self.assertEqual((d.dtype, d.shape), (np.float16, (3, 3)))

    def test_max_magnitude_maps_to_127(self):
        x = np.random.default_rng(1).normal(size=(4, 64)).astype(np.float32)
        qs, _ = tyle.quantize_q8_0(x)
        self.assertTrue((np.abs(qs.reshape(4, 2, 32)).max(axis=-1) == 127).all())

    def test_rejects_bad_shape(self):
        with self.assertRaises(ValueError):
            tyle.quantize_q8_0(np.zeros((2, 33), dtype=np.float32))
        with self.assertRaises(ValueError):
            tyle.quantize_q8_0(np.zeros(32, dtype=np.float32))


class PackAmxQ80Tests(unittest.TestCase):
    def test_shape_and_dtype(self):
        qs, d = random_q8_0(32, 96)
        out = tyle.pack_amx_q8_0(qs, d)
        self.assertEqual(out.shape, (2, 3, TILE_BYTES))
        self.assertEqual(out.dtype, np.uint8)

    def test_every_tile_matches_explicit_loop_reference(self):
        qs, d = random_q8_0(32, 96, seed=3)
        out = tyle.pack_amx_q8_0(qs, d)
        for nb in range(2):
            for kb in range(3):
                want = reference_tile(
                    qs[nb * 16 : (nb + 1) * 16, kb * 32 : (kb + 1) * 32],
                    d[nb * 16 : (nb + 1) * 16, kb],
                )
                self.assertEqual(out[nb, kb].tobytes(), want, f"tile ({nb}, {kb})")

    def test_compensation_uses_extreme_values_without_overflow(self):
        qs = np.full((16, 32), 127, dtype=np.int8)
        out = tyle.pack_amx_q8_0(qs, np.ones((16, 1), dtype=np.float16))
        comp = np.frombuffer(out[0, 0, TILE_N * TILE_K + TILE_N * 2 :].tobytes(), dtype="<i4")
        self.assertTrue((comp == 128 * 127 * 32).all())

    def test_packing_is_a_permutation_of_the_quants(self):
        qs, d = random_q8_0(16, 64, seed=5)
        out = tyle.pack_amx_q8_0(qs, d)
        packed_quants = out[:, :, : TILE_N * TILE_K].reshape(-1)
        self.assertEqual(sorted(packed_quants.tolist()), sorted(qs.view(np.uint8).reshape(-1).tolist()))

    def test_rejects_wrong_inputs(self):
        qs, d = random_q8_0(16, 32)
        with self.assertRaisesRegex(ValueError, "int8"):
            tyle.pack_amx_q8_0(qs.astype(np.int16), d)
        with self.assertRaises(ValueError):
            tyle.pack_amx_q8_0(qs, d.astype(np.float32))
        with self.assertRaises(ValueError):
            tyle.pack_amx_q8_0(qs[:, :31], d)
        with self.assertRaises(ValueError):
            tyle.pack_amx_q8_0(random_q8_0(8, 32)[0], random_q8_0(8, 32)[1])  # N not a multiple of 16


@unittest.skipIf(_amxpack is None, "tyle._amxpack is not built (pip install -e .)")
class NativePackerTests(unittest.TestCase):
    def test_supported_quants(self):
        self.assertEqual(
            set(tyle.amx_quants()), {"q4_0", "q4_1", "q8_0", "q4_K", "q5_K", "q6_K", "iq4_xs"}
        )

    def test_tile_sizes_match_llama_cpp_get_tile_size(self):
        want = {"q4_0": 288, "q4_1": 320, "q8_0": 608, "q4_K": 2368, "q5_K": 2880, "q6_K": 3360, "iq4_xs": 2208}
        for quant, tile in want.items():
            self.assertEqual(_amxpack.info(quant)[2], tile, quant)

    def test_native_q8_0_equals_numpy_packer(self):
        qs, d = random_q8_0(32, 96, seed=9)
        native = tyle.pack_amx("q8_0", raw_q8_0_blocks(qs, d), 32, 96)
        np.testing.assert_array_equal(native, tyle.pack_amx_q8_0(qs, d))

    def test_output_shape_for_every_quant(self):
        rng = np.random.default_rng(0)
        for quant in tyle.amx_quants():
            block_k, block_bytes, tile_bytes = _amxpack.info(quant)
            blocks = rng.integers(0, 256, size=32 * 2 * block_bytes, dtype=np.uint8)
            out = tyle.pack_amx(quant, blocks, 32, block_k * 2)
            self.assertEqual(out.shape, (2, 2, tile_bytes), quant)

    def test_is_deterministic(self):
        rng = np.random.default_rng(2)
        block_k, block_bytes, _ = _amxpack.info("q4_K")
        blocks = rng.integers(0, 256, size=16 * block_bytes, dtype=np.uint8)
        a = tyle.pack_amx("q4_K", blocks, 16, block_k)
        b = tyle.pack_amx("q4_K", blocks, 16, block_k)
        np.testing.assert_array_equal(a, b)

    def test_unknown_quant(self):
        with self.assertRaises(ValueError):
            tyle.pack_amx("q9_9", b"", 16, 32)

    def test_wrong_byte_count(self):
        with self.assertRaisesRegex(ValueError, "need"):
            tyle.pack_amx("q4_0", b"\0" * 10, 16, 32)

    def test_shape_not_multiple_of_tile(self):
        with self.assertRaises(ValueError):
            tyle.pack_amx("q4_0", b"\0" * (8 * 18), 8, 32)


class AmxTensorTests(TmpDirTestCase):
    def test_q8_0_tensor_roundtrip(self):
        qs, d = random_q8_0(32, 64, seed=4)
        loaded = self.write_and_load([tyle.make_amx_q8_0_tensor("w", qs, d)])
        self.assertTrue(loaded.flags & C.FLAG_HAS_AMX_TILES)
        t = loaded.tensor("w")
        self.assertEqual((t.encoding, t.tile_layout, t.quant_bits), (C.ENC_AMX_INT8, C.LAYOUT_AMX_TILE, 8))
        self.assertEqual(t.dims, (32, 64))
        np.testing.assert_array_equal(tyle.amx_q8_0_view(t), tyle.pack_amx_q8_0(qs, d))

    def test_view_rejects_non_amx_tensor(self):
        raw = tyle.Tensor("w", (4,), np.zeros(4, dtype=np.uint8))
        with self.assertRaises(ValueError):
            tyle.amx_q8_0_view(raw)

    def test_view_rejects_other_source_quant(self):
        qs, d = random_q8_0(16, 32)
        t = tyle.make_amx_q8_0_tensor("w", qs, d)
        t.extras["amx.source_quant"] = "q4_0"
        with self.assertRaises(ValueError):
            tyle.amx_q8_0_view(t)

    def test_view_rejects_different_tile_geometry(self):
        qs, d = random_q8_0(16, 32)
        t = tyle.make_amx_q8_0_tensor("w", qs, d)
        t.extras["amx.tile_n"] = 8
        with self.assertRaisesRegex(ValueError, "tile geometry"):
            tyle.amx_q8_0_view(t)

    @unittest.skipIf(_amxpack is None, "tyle._amxpack is not built (pip install -e .)")
    def test_generic_tensor_roundtrip(self):
        block_k, block_bytes, tile_bytes = _amxpack.info("q4_0")
        blocks = np.random.default_rng(6).integers(0, 256, size=32 * 2 * block_bytes, dtype=np.uint8)
        tensor = tyle.make_amx_tensor("w", "q4_0", blocks, 32, block_k * 2)
        t = self.write_and_load([tensor]).tensor("w")
        self.assertEqual(t.extras["amx.source_quant"], "q4_0")
        view = tyle.amx_view(t)
        self.assertEqual(view.shape, (2, 2, tile_bytes))
        np.testing.assert_array_equal(view, tyle.pack_amx("q4_0", blocks, 32, block_k * 2))
