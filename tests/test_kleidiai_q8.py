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
    f32 = np.float32
    values = np.zeros((n, kb * QK8_0), dtype=np.float32)
    for row in range(n):
        for b in range(kb):
            d = f32(blocks[row, b, :2].copy().view("<f2")[0])
            for i, q in enumerate(blocks[row, b, 2:].view(np.int8)):
                values[row, b * QK8_0 + i] = d * f32(q)
    return reference_requantize_values(values)


def reference_dequantize_q6_K(blocks):
    """Scalar port of ggml dequantize_row_q6_K with float32 arithmetic. blocks: uint8 (n, kb, 210)."""
    n, kb, _ = blocks.shape
    f32 = np.float32
    y = np.zeros((n, kb * 256), dtype=np.float32)
    for row in range(n):
        for b in range(kb):
            blk = blocks[row, b]
            ql, qh = blk[:128], blk[128:192]
            sc = blk[192:208].view(np.int8)
            d = f32(blk[208:210].copy().view("<f2")[0])
            for half in range(2):
                for l in range(32):
                    is_ = l // 16
                    lo, hi, h = int(ql[64 * half + l]), int(ql[64 * half + l + 32]), int(qh[32 * half + l])
                    q1 = ((lo & 0xF) | (((h >> 0) & 3) << 4)) - 32
                    q2 = ((hi & 0xF) | (((h >> 2) & 3) << 4)) - 32
                    q3 = ((lo >> 4) | (((h >> 4) & 3) << 4)) - 32
                    q4 = ((hi >> 4) | (((h >> 6) & 3) << 4)) - 32
                    s = sc[8 * half :]
                    idx = b * 256 + half * 128 + l
                    y[row, idx + 0] = d * f32(s[is_ + 0]) * f32(q1)
                    y[row, idx + 32] = d * f32(s[is_ + 2]) * f32(q2)
                    y[row, idx + 64] = d * f32(s[is_ + 4]) * f32(q3)
                    y[row, idx + 96] = d * f32(s[is_ + 6]) * f32(q4)
    return y


def random_q6_K_blocks(n, kb, seed=0):
    rng = np.random.default_rng(seed)
    raw = np.empty((n, kb, 210), dtype=np.uint8)
    raw[..., :192] = rng.integers(0, 256, size=(n, kb, 192), dtype=np.uint8)
    raw[..., 192:208] = rng.integers(-128, 128, size=(n, kb, 16), dtype=np.int8).view(np.uint8)
    d = (rng.uniform(0.0005, 0.5, size=(n, kb)) * rng.choice([-1.0, 1.0], size=(n, kb))).astype("<f2")
    raw[..., 208:210] = d.view(np.uint8).reshape(n, kb, 2)
    return raw


def reference_requantize_values(values):
    """The per-row int8 step of llama.cpp's KleidiAI repack on float32 values (n, k), scalar."""
    n, k = values.shape
    f32 = np.float32
    qdata = np.zeros((n, k), dtype=np.int8)
    scales = np.zeros(n, dtype=np.float32)
    for row in range(n):
        max_abs = f32(0)
        for v in values[row]:
            max_abs = max(max_abs, abs(v))
        scale = max_abs / f32(127) if max_abs > 0 else f32(0)
        scales[row] = scale
        inv = f32(1) / scale if scale > 0 else f32(0)
        for i, v in enumerate(values[row]):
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


class Q6KTests(unittest.TestCase):
    def test_dequantize_matches_scalar_reference(self):
        for n, kb in ((1, 1), (3, 2), (5, 3)):
            blocks = random_q6_K_blocks(n, kb, seed=n * 7 + kb)
            got = tyle.dequantize_q6_K(blocks, n, kb * 256)
            want = reference_dequantize_q6_K(blocks)
            np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))

    def test_dequantize_hand_computed_weights(self):
        blk = np.zeros((1, 1, 210), dtype=np.uint8)
        blk[0, 0, 208:210] = np.array([2.0], dtype="<f2").view(np.uint8)  # d = 2
        blk[0, 0, 192:208] = np.arange(1, 17, dtype=np.int8).view(np.uint8)  # scales 1..16
        blk[0, 0, 0] = 0x05  # weight 0: low nibble 5
        blk[0, 0, 128] = 0b00000010  # qh[0] bits 0-1 = 2 -> q1 = (5 | 2 << 4) - 32 = 5
        blk[0, 0, 32] = 0xA0  # weight 32 low nibble 0, weight 96 high nibble 0xA
        blk[0, 0, 128] |= 0b11000000  # qh[0] bits 6-7 = 3 -> weight 96 = (0xA | 3 << 4) - 32 = 26
        y = tyle.dequantize_q6_K(blk, 1, 256)[0]
        self.assertEqual(float(y[0]), 2.0 * 1 * 5)  # d * scale[0] * q1
        self.assertEqual(float(y[96]), 2.0 * 7 * 26)  # d * scale[6] * q4, is = 0 so scale index 6
        self.assertEqual(float(y[1]), 2.0 * 1 * -32)  # untouched weight: q = 0 - 32

    def test_dequantize_scale_index_changes_every_16_weights(self):
        blk = np.zeros((1, 1, 210), dtype=np.uint8)
        blk[0, 0, 208:210] = np.array([1.0], dtype="<f2").view(np.uint8)
        blk[0, 0, 192:208] = np.arange(1, 17, dtype=np.int8).view(np.uint8)
        y = tyle.dequantize_q6_K(blk, 1, 256)[0]  # every q is -32, so y = scale * -32
        self.assertEqual(float(y[0]), -32.0 * 1)  # l = 0..15 use scale 0
        self.assertEqual(float(y[16]), -32.0 * 2)  # l = 16..31 use scale 1
        self.assertEqual(float(y[128]), -32.0 * 9)  # second half starts at scale 8

    def test_requantize_matches_scalar_reference(self):
        blocks = random_q6_K_blocks(4, 2, seed=3)
        q, s = tyle.requantize_q6_K_per_channel(blocks, 4, 512)
        want_q, want_s = reference_requantize_values(reference_dequantize_q6_K(blocks))
        np.testing.assert_array_equal(q, want_q)
        np.testing.assert_array_equal(s.view(np.uint32), want_s.view(np.uint32))

    def test_pack_equals_requantize_then_pack(self):
        blocks = random_q6_K_blocks(6, 1, seed=4)
        q, s = tyle.requantize_q6_K_per_channel(blocks, 6, 256)
        np.testing.assert_array_equal(
            tyle.pack_q6_K_kleidiai(blocks, 6, 256, "dotprod"), tyle.pack_qsi8cx(q, s, tyle.q8_recipe("dotprod"))
        )

    def test_accepts_bytes(self):
        blocks = random_q6_K_blocks(3, 1, seed=5)
        np.testing.assert_array_equal(
            tyle.pack_q6_K_kleidiai(blocks.tobytes(), 3, 256, "i8mm"), tyle.pack_q6_K_kleidiai(blocks, 3, 256, "i8mm")
        )

    def test_rejects_bad_inputs(self):
        with self.assertRaisesRegex(ValueError, "multiple"):
            tyle.dequantize_q6_K(b"\0" * 210, 1, 128)
        with self.assertRaisesRegex(ValueError, "need"):
            tyle.dequantize_q6_K(b"\0" * 209, 1, 256)
        with self.assertRaises(ValueError):
            tyle.dequantize_q6_K(b"", 0, 256)

    def test_sme_view_checks_the_svl(self):
        tensor = tyle.make_q6_K_kleidiai_tensor("w", random_q6_K_blocks(4, 1), 4, 256, "sme", 256)
        self.assertEqual(tensor.extras["kleidiai.svl_bits"], 256)
        with self.assertRaisesRegex(ValueError, "SVL 256 bits, this CPU has 512"):
            tyle.q6_K_kleidiai_view(tensor, expected_svl_bits=512)
        self.assertEqual(tyle.q6_K_kleidiai_view(tensor, expected_svl_bits=256).shape, (1, 32 * (256 + 12)))


class Q6KTensorTests(TmpDirTestCase):
    def test_roundtrip(self):
        blocks = random_q6_K_blocks(6, 1, seed=6)
        tensor = tyle.make_q6_K_kleidiai_tensor("w", blocks, 6, 256, "i8mm")
        t = self.write_and_load([tensor]).tensor("w")
        self.assertEqual((t.encoding, t.quant_bits, t.dims), (C.ENC_GROUPWISE, 8, (6, 256)))
        self.assertEqual(t.extras["kleidiai.source_quant"], "q6_K")
        self.assertEqual(t.extras["kleidiai.requantization"], "per_channel_max_abs_127")
        view = tyle.q6_K_kleidiai_view(t)
        self.assertEqual(view.shape, (2, 4 * (256 + 12)))
        np.testing.assert_array_equal(view, tyle.pack_q6_K_kleidiai(blocks, 6, 256, "i8mm"))

    def test_q8_0_and_q6_K_views_reject_each_other(self):
        q6 = tyle.make_q6_K_kleidiai_tensor("w", random_q6_K_blocks(4, 1), 4, 256, "dotprod")
        q8 = tyle.make_q8_0_kleidiai_tensor("w", random_blocks(4, 1), 4, 32, "dotprod")
        with self.assertRaisesRegex(ValueError, "not a KleidiAI Q8_0"):
            tyle.q8_0_kleidiai_view(q6)
        with self.assertRaisesRegex(ValueError, "not a KleidiAI Q6_K"):
            tyle.q6_K_kleidiai_view(q8)
