"""Layout descriptor tests (requirements A2): every field of a packed unit is recorded and tiles it exactly."""

import mmap
import unittest

import numpy as np

import tyle
from tyle.layout import layout_extras

from .common import TmpDirTestCase

try:
    from tyle import _amxpack
except ImportError:  # extension not built
    _amxpack = None


def raw(n, kb, block_bytes, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(n, kb, block_bytes), dtype=np.uint8)


def q8_0_blocks(n, kb, seed=0):
    rng = np.random.default_rng(seed)
    b = np.empty((n, kb, 34), dtype=np.uint8)
    b[..., :2] = rng.uniform(0.01, 0.1, size=(n, kb)).astype("<f2").view(np.uint8).reshape(n, kb, 2)
    b[..., 2:] = rng.integers(-127, 128, size=(n, kb, 32), dtype=np.int8).view(np.uint8)
    return b


def q4_K_blocks(n, kb, seed=0):
    rng = np.random.default_rng(seed)
    b = raw(n, kb, 144, seed)
    b[..., 0:4] = rng.uniform(0.001, 0.01, size=(n, kb, 2)).astype("<f2").view(np.uint8).reshape(n, kb, 4)
    return b


def q6_K_blocks(n, kb, seed=0):
    rng = np.random.default_rng(seed)
    b = raw(n, kb, 210, seed)
    b[..., 208:210] = rng.uniform(0.001, 0.01, size=(n, kb)).astype("<f2").view(np.uint8).reshape(n, kb, 2)
    return b


def every_packed_tensor():
    """(label, tensor) for every packer that writes a layout descriptor."""
    yield "interleave 4x4", tyle.make_q4_0_interleaved_tensor("w", raw(8, 2, 18), 8, 64, "4x4")
    yield "interleave 8x8", tyle.make_q4_0_interleaved_tensor("w", raw(8, 2, 18), 8, 64, "8x8")
    for recipe in ("4x4", "4x8", "8x8"):
        yield f"kleidiai q4_0 {recipe}", tyle.make_q4_0_kleidiai_tensor("w", raw(9, 2, 18), 9, 64, recipe)
    yield "kleidiai q4_0 sme2", tyle.make_q4_0_kleidiai_sme2_tensor("w", raw(70, 3, 18), 70, 96, 512)
    for recipe, svl in (("dotprod", None), ("i8mm", None), ("sve", None), ("sme", 512)):
        yield f"kleidiai q8_0 {recipe}", tyle.make_q8_0_kleidiai_tensor("w", q8_0_blocks(9, 2), 9, 64, recipe, svl)
        yield f"kleidiai q6_K {recipe}", tyle.make_q6_K_kleidiai_tensor("w", q6_K_blocks(9, 1), 9, 256, recipe, svl)
    yield "kleidiai q4_K sme2", tyle.make_q4_K_kleidiai_tensor("w", q4_K_blocks(70, 2), 70, 512, 512)
    qs, d = tyle.quantize_q8_0(np.random.default_rng(1).standard_normal((16, 64)).astype(np.float32))
    yield "amx q8_0", tyle.make_amx_q8_0_tensor("w", qs, d)
    if _amxpack is not None:
        for quant in _amxpack.quants():
            block_k, block_bytes, _ = _amxpack.info(quant)
            yield f"amx {quant}", tyle.make_amx_tensor("w", quant, raw(32, 2, block_bytes), 32, block_k * 2)


class DescriptorTests(unittest.TestCase):
    def test_every_packer_records_a_complete_descriptor(self):
        for label, t in every_packed_tensor():
            with self.subTest(label):
                fields = tyle.check_layout(t)
                self.assertTrue(fields)
                self.assertEqual(fields[0][1], 0)
                self.assertEqual(sum(size for _, _, size in fields), t.extras["layout.unit_bytes"])

    def test_scale_fields_are_inside_the_unit(self):
        # A2: everything a kernel multiplies by lives in the tile, so there is nothing to fix up at load
        for label, t in every_packed_tensor():
            with self.subTest(label):
                names = {name for name, _, _ in tyle.layout_fields(t)}
                self.assertIn("weights", names)
                self.assertTrue(names & {"d", "scales"}, names)

    @unittest.skipIf(_amxpack is None, "tyle._amxpack is not built")
    def test_amx_tiles_match_llama_cpp_tile_sizes(self):
        want = {"q4_0": 288, "q4_1": 320, "q8_0": 608, "q4_K": 2368, "q5_K": 2880, "q6_K": 3360, "iq4_xs": 2208}
        for quant, tile in want.items():
            block_k, block_bytes, _ = _amxpack.info(quant)
            t = tyle.make_amx_tensor("w", quant, raw(16, 1, block_bytes), 16, block_k)
            self.assertEqual(t.extras["layout.unit_bytes"], tile, quant)
            self.assertEqual(t.extras["layout.unit"], "tile")

    def test_known_field_offsets(self):
        t = tyle.make_q4_K_kleidiai_tensor("w", q4_K_blocks(16, 1), 16, 256, 128)  # nr = 16
        self.assertEqual(tyle.layout_fields(t), [("weights", 0, 256), ("offsets", 256, 32), ("scales", 288, 32)])
        t = tyle.make_q8_0_kleidiai_tensor("w", q8_0_blocks(4, 1), 4, 32, "dotprod")  # nr = 4, K = 32
        self.assertEqual(
            tyle.layout_fields(t), [("weights", 0, 128), ("sums", 128, 16), ("scales", 144, 16), ("bias", 160, 16)]
        )
        t = tyle.make_q4_0_kleidiai_sme2_tensor("w", raw(16, 2, 18), 16, 64, 128)  # nr = 16, KB = 2
        self.assertEqual(tyle.layout_fields(t), [("weights", 0, 512), ("d", 512, 64)])

    def test_q8_panel_holds_nr_rows_of_k_weights_plus_three_per_row_values(self):
        t = tyle.make_q8_0_kleidiai_tensor("w", q8_0_blocks(4, 3), 4, 96, "i8mm")
        self.assertEqual(t.extras["layout.unit_bytes"], 4 * (96 + 12))  # int8 weights + int32 sum, f32 scale, f32 bias

    def test_descriptor_survives_a_file_roundtrip(self):
        with TmpDirFixture() as tmp:
            for label, t in every_packed_tensor():
                with self.subTest(label):
                    loaded = tmp.write_and_load([t], path=tmp.path(label.replace(" ", "_") + ".tyle")).tensor("w")
                    self.assertEqual(tyle.layout_fields(loaded), tyle.layout_fields(t))
                    self.assertEqual(tyle.check_layout(loaded), tyle.check_layout(t))


class FieldViewTests(unittest.TestCase):
    def test_amx_q8_0_compensation_field(self):
        qs, d = tyle.quantize_q8_0(np.random.default_rng(3).standard_normal((16, 32)).astype(np.float32))
        t = tyle.make_amx_q8_0_tensor("w", qs, d)
        comp = tyle.field_view(t, "compensation")
        self.assertEqual(comp.shape, (1, 64))
        np.testing.assert_array_equal(comp[0].view("<i4"), 128 * qs.astype(np.int32).sum(axis=1))
        np.testing.assert_array_equal(tyle.field_view(t, "d")[0].view("<f2"), d[:, 0])

    @unittest.skipIf(_amxpack is None, "tyle._amxpack is not built")
    def test_amx_fields_hold_the_source_block_values(self):
        # (quant, field, byte offset of the per-row fp16 value inside a ggml block)
        per_row_halves = [
            ("q4_0", "d", 0), ("q4_1", "d", 0), ("q4_1", "m", 2), ("q8_0", "d", 0), ("q4_K", "d", 0),
            ("q4_K", "dmin", 2), ("q5_K", "d", 0), ("q5_K", "dmin", 2), ("q6_K", "d", 208), ("iq4_xs", "d", 0),
        ]
        for quant, field, offset in per_row_halves:
            with self.subTest(f"{quant} {field}"):
                block_k, block_bytes, _ = _amxpack.info(quant)
                blocks = raw(16, 1, block_bytes, seed=7)
                t = tyle.make_amx_tensor("w", quant, blocks, 16, block_k)
                np.testing.assert_array_equal(tyle.field_view(t, field)[0], blocks[:, 0, offset : offset + 2].reshape(-1))
        # q6_K: 16 int8 sub-block scales per row (block bytes 192..208), stored {16 sub-blocks, 16 rows}
        block_k, block_bytes, _ = _amxpack.info("q6_K")
        blocks = raw(16, 1, block_bytes, seed=8)
        t = tyle.make_amx_tensor("w", "q6_K", blocks, 16, block_k)
        np.testing.assert_array_equal(tyle.field_view(t, "scales")[0].reshape(16, 16), blocks[:, 0, 192:208].T)

    def test_kleidiai_q8_0_scales_field_holds_the_row_scales(self):
        blocks = q8_0_blocks(5, 2, seed=4)
        t = tyle.make_q8_0_kleidiai_tensor("w", blocks, 5, 64, "dotprod")
        _, scales = tyle.requantize_q8_0_per_channel(blocks, 5, 64)
        got = tyle.field_view(t, "scales").reshape(-1).view("<f4")  # 2 panels of 4 rows; row 5..7 repeat row 4
        np.testing.assert_array_equal(got[:5], scales)
        np.testing.assert_array_equal(got[5:], np.repeat(scales[-1:], 3))
        self.assertFalse(tyle.field_view(t, "bias").any())

    def test_interleave_d_field_holds_the_block_scales(self):
        blocks = raw(4, 3, 18, seed=5)
        t = tyle.make_q4_0_interleaved_tensor("w", blocks, 4, 96, "4x4")
        d = tyle.field_view(t, "d").reshape(3, 4, 2)  # (K blocks, rows, fp16 bytes)
        np.testing.assert_array_equal(d, blocks[:, :, :2].transpose(1, 0, 2))

    def test_field_view_is_zero_copy(self):
        t = tyle.make_q4_K_kleidiai_tensor("w", q4_K_blocks(16, 1), 16, 256, 128)
        self.assertTrue(np.shares_memory(tyle.field_view(t, "scales"), np.asarray(t.data)))

    def test_unknown_field(self):
        t = tyle.make_q4_0_interleaved_tensor("w", raw(4, 1, 18), 4, 32, "4x4")
        with self.assertRaisesRegex(ValueError, "no layout field 'mins'"):
            tyle.field_view(t, "mins")


def tensor_with(fields, unit_bytes=None, payload=64):
    extras = layout_extras("unit", fields)
    if unit_bytes is not None:
        extras["layout.unit_bytes"] = unit_bytes
    return tyle.Tensor("w", (payload,), np.zeros(payload, dtype=np.uint8), extras=extras)


class CheckLayoutTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(tyle.check_layout(tensor_with([("a", 16), ("b", 16)])), [("a", 0, 16), ("b", 16, 16)])

    def test_missing_descriptor(self):
        with self.assertRaisesRegex(ValueError, "no layout descriptor"):
            tyle.check_layout(tyle.Tensor("w", (4,), np.zeros(4, dtype=np.uint8)))

    def test_gap(self):
        t = tensor_with([("a", 16), ("b", 16)])
        t.extras["layout.fields"] = ["a:0:16", "b:20:12"]
        with self.assertRaisesRegex(ValueError, "gap before field 'b'"):
            tyle.check_layout(t)

    def test_overlap(self):
        t = tensor_with([("a", 16), ("b", 16)])
        t.extras["layout.fields"] = ["a:0:16", "b:8:24"]
        with self.assertRaisesRegex(ValueError, "overlap before field 'b'"):
            tyle.check_layout(t)

    def test_fields_must_cover_the_unit(self):
        with self.assertRaisesRegex(ValueError, "cover 32 bytes"):
            tyle.check_layout(tensor_with([("a", 16), ("b", 16)], unit_bytes=64))

    def test_payload_must_be_whole_units(self):
        with self.assertRaisesRegex(ValueError, "not a whole number"):
            tyle.check_layout(tensor_with([("a", 24)], payload=64))

    def test_malformed_entry(self):
        t = tensor_with([("a", 32)])
        t.extras["layout.fields"] = ["a:0"]
        with self.assertRaisesRegex(ValueError, "malformed"):
            tyle.check_layout(t)

    def test_invalid_unit_bytes(self):
        with self.assertRaisesRegex(ValueError, "invalid layout.unit_bytes"):
            tyle.check_layout(tensor_with([("a", 32)], unit_bytes=0))

    def test_builder_rejects_bad_fields(self):
        with self.assertRaisesRegex(ValueError, "size 0"):
            layout_extras("unit", [("a", 0)])
        with self.assertRaisesRegex(ValueError, "must not contain"):
            layout_extras("unit", [("a:b", 4)])


class ReaderMappingTests(TmpDirTestCase):
    """The loader never copies or writes tensor memory: payloads are read-only views of the file mapping."""

    def test_payloads_are_read_only_views_of_the_mmap(self):
        t = tyle.make_q4_K_kleidiai_tensor("w", q4_K_blocks(16, 1), 16, 256, 128)
        loaded = self.write_and_load([t]).tensor("w")
        data = loaded.data
        self.assertFalse(data.flags.writeable)
        self.assertFalse(data.flags.owndata)
        self.assertIsInstance(data.base, memoryview)
        self.assertIsInstance(data.base.obj, mmap.mmap)
        with self.assertRaises(ValueError):
            data[0] = 1

    def test_field_view_of_a_loaded_tensor_is_also_read_only(self):
        t = tyle.make_q4_0_kleidiai_sme2_tensor("w", raw(16, 2, 18), 16, 64, 128)
        loaded = self.write_and_load([t]).tensor("w")
        self.assertFalse(tyle.field_view(loaded, "d").flags.writeable)


class TmpDirFixture:
    """TmpDirTestCase's helpers as a context manager, for use inside a non-file test class."""

    def __enter__(self):
        self.case = TmpDirTestCase()
        self.case.setUp()
        return self.case

    def __exit__(self, *exc):
        self.case.doCleanups()
        return False
