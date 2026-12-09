"""Container tests: header, metadata, tensor directory, alignment, schedule and NUMA blocks."""

import struct

import numpy as np

import tyle
from tyle import constants as C

from .common import TmpDirTestCase, base_metadata

HEADER = "<4sHHQQQQQIIQ"


def raw_tensor(name, shape=(4, 4), dtype=np.float32, **kwargs):
    data = np.arange(int(np.prod(shape)), dtype=dtype).reshape(shape)
    return tyle.Tensor(name, shape, data, **kwargs)


class RoundTripTests(TmpDirTestCase):
    def test_raw_tensor_values_shape_and_dtype(self):
        loaded = self.write_and_load([raw_tensor("w", (3, 5), np.float32)])
        t = loaded.tensor("w")
        self.assertEqual(t.dims, (3, 5))
        self.assertEqual(t.data.dtype, np.float32)
        np.testing.assert_array_equal(t.data, np.arange(15, dtype=np.float32).reshape(3, 5))

    def test_tensor_payload_is_read_only_view(self):
        t = self.write_and_load([raw_tensor("w")]).tensor("w")
        self.assertFalse(t.data.flags.writeable)

    def test_tensor_lookup_of_missing_name_is_none(self):
        self.assertIsNone(self.write_and_load([raw_tensor("w")]).tensor("nope"))

    def test_tensor_fields_survive(self):
        t = raw_tensor("w", exec_order_index=7, gpu_offload_score=3, quant_bits=8)
        got = self.write_and_load([t]).tensor("w")
        self.assertEqual((got.exec_order_index, got.gpu_offload_score, got.quant_bits), (7, 3, 8))

    def test_metadata_types(self):
        md = base_metadata(**{
            "x.string": "héllo",
            "x.float": 1.5,
            "x.true": True,
            "x.false": False,
            "x.neg": -7,
            "x.big": tyle.Typed(C.VT_U64, 2**40),
            "x.i8": tyle.Typed(C.VT_I8, -5),
            "x.f32": tyle.Typed(C.VT_F32, 0.5),
            "x.ints": [1, 2, 3],
            "x.strs": ["a", "bc"],
        })
        got = self.write_and_load([raw_tensor("w")], metadata=md).metadata
        self.assertEqual(got["x.string"], "héllo")
        self.assertEqual(got["x.float"], 1.5)
        self.assertIs(got["x.true"], True)
        self.assertIs(got["x.false"], False)
        self.assertEqual(got["x.neg"], -7)
        self.assertEqual(got["x.big"], 2**40)
        self.assertEqual(got["x.i8"], -5)
        self.assertEqual(got["x.f32"], 0.5)
        self.assertEqual(got["x.ints"], [1, 2, 3])
        self.assertEqual(got["x.strs"], ["a", "bc"])
        self.assertEqual(got["tyle.context_length"], 128)

    def test_tensor_extras_roundtrip_and_stay_out_of_model_metadata(self):
        t = raw_tensor("w", extras={"custom.value": 42})
        loaded = self.write_and_load([t])
        self.assertEqual(loaded.tensor("w").extras["custom.value"], 42)
        self.assertFalse([k for k in loaded.metadata if k.startswith("tensor.")])

    def test_extras_do_not_leak_between_tensors_that_share_a_name_prefix(self):
        # LUT tensors come as "<name>" and "<name>.scales"; the stored keys "tensor.w.k" and "tensor.w.scales.k"
        # must be attributed to the tensor with the longest matching name
        a = raw_tensor("w", extras={"k": 1})
        b = raw_tensor("w.scales", extras={"k": 2})
        loaded = self.write_and_load([a, b])
        self.assertEqual(loaded.tensor("w").extras, {"dtype": "<f4", "k": 1})
        self.assertEqual(loaded.tensor("w.scales").extras, {"dtype": "<f4", "k": 2})

    def test_empty_tensor_list(self):
        self.assertEqual(self.write_and_load([]).tensors, [])

    def test_version_is_written(self):
        loaded = self.write_and_load([raw_tensor("w")])
        self.assertEqual(loaded.version, (C.VERSION_MAJOR, C.VERSION_MINOR))


class StreamingWriterTests(TmpDirTestCase):
    """The writer streams payloads, so one shared array, bytes and non-contiguous arrays all work (A6)."""

    def test_tensors_sharing_one_array_are_written_in_full(self):
        layer = np.arange(1 << 16, dtype=np.uint8)
        tensors = [tyle.Tensor(f"l{i}", layer.shape, layer, exec_order_index=i) for i in range(8)]
        loaded = self.write_and_load(tensors, flags=C.FLAG_EXEC_ORDER)
        for i in range(8):
            np.testing.assert_array_equal(loaded.tensor(f"l{i}").data, layer)

    def test_bytes_and_memoryview_payloads(self):
        a = tyle.Tensor("a", (5,), b"hello", encoding=C.ENC_LUT)
        b = tyle.Tensor("b", (3,), memoryview(b"xyz"), encoding=C.ENC_LUT)
        loaded = self.write_and_load([a, b])
        self.assertEqual(loaded.tensor("a").data.tobytes(), b"hello")
        self.assertEqual(loaded.tensor("b").data.tobytes(), b"xyz")

    def test_non_contiguous_array_is_written_in_c_order(self):
        base = np.arange(24, dtype=np.int32).reshape(4, 6)
        view = base[:, ::2]  # not contiguous
        t = tyle.Tensor("w", view.shape, view)
        np.testing.assert_array_equal(self.write_and_load([t]).tensor("w").data, view)

    def test_multibyte_array_is_written_as_its_bytes(self):
        data = np.linspace(-1, 1, 10, dtype=np.float32)
        t = tyle.Tensor("w", data.shape, data)
        np.testing.assert_array_equal(self.write_and_load([t]).tensor("w").data, data)


class WriterValidationTests(TmpDirTestCase):
    def test_missing_required_key_is_named(self):
        md = base_metadata()
        del md["tyle.tokenizer.model"]
        with self.assertRaisesRegex(ValueError, "tyle.tokenizer.model"):
            tyle.write(tyle.TyleFile(metadata=md, tensors=[]), self.path())

    def test_duplicate_tensor_names(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            tyle.write(tyle.TyleFile(metadata=base_metadata(), tensors=[raw_tensor("w"), raw_tensor("w")]), self.path())

    def test_empty_array_is_rejected(self):
        md = base_metadata(**{"x.empty": []})
        with self.assertRaisesRegex(ValueError, "empty array"):
            tyle.write(tyle.TyleFile(metadata=md, tensors=[]), self.path())

    def test_uninferable_metadata_type_is_rejected(self):
        md = base_metadata(**{"x.obj": object()})
        with self.assertRaises(TypeError):
            tyle.write(tyle.TyleFile(metadata=md, tensors=[]), self.path())

    def test_numa_shard_entry_count_must_match_socket_count(self):
        shard = tyle.NumaShard(0, 0, [(0, 16)])
        tf = tyle.TyleFile(metadata=base_metadata(), tensors=[raw_tensor("w")], numa_socket_count=2, numa_shards=[shard])
        with self.assertRaisesRegex(ValueError, "2 entries"):
            tyle.write(tf, self.path())


class ReaderValidationTests(TmpDirTestCase):
    def write_valid(self):
        path = self.path()
        tyle.write(tyle.TyleFile(metadata=base_metadata(), tensors=[raw_tensor("w")]), path)
        return path

    def patch(self, path, offset, fmt, *values):
        with open(path, "r+b") as f:
            f.seek(offset)
            f.write(struct.pack(fmt, *values))

    def test_bad_magic(self):
        path = self.path()
        with open(path, "wb") as f:
            f.write(b"GGUF" + b"\0" * 100)
        with self.assertRaisesRegex(tyle.TyleFormatError, "magic"):
            tyle.load(path)

    def test_file_shorter_than_header(self):
        path = self.path()
        with open(path, "wb") as f:
            f.write(C.MAGIC)
        with self.assertRaises(tyle.TyleFormatError):
            tyle.load(path)

    def test_other_major_version_is_rejected(self):
        path = self.write_valid()
        self.patch(path, 4, "<H", C.VERSION_MAJOR + 1)
        with self.assertRaisesRegex(tyle.TyleFormatError, "major version"):
            tyle.load(path)

    def test_other_minor_version_is_accepted(self):
        path = self.write_valid()
        self.patch(path, 6, "<H", C.VERSION_MINOR + 5)
        self.assertEqual(tyle.load(path).version, (C.VERSION_MAJOR, C.VERSION_MINOR + 5))

    def test_reserved_flag_bits_are_rejected(self):
        path = self.write_valid()
        self.patch(path, 52, "<I", 1 << 6)
        with self.assertRaisesRegex(tyle.TyleFormatError, "reserved"):
            tyle.load(path)

    def test_nonzero_reserved_field_is_rejected(self):
        path = self.write_valid()
        self.patch(path, 56, "<Q", 1)
        with self.assertRaisesRegex(tyle.TyleFormatError, "reserved"):
            tyle.load(path)

    def test_truncated_tensor_data(self):
        path = self.write_valid()
        with open(path, "r+b") as f:
            f.truncate(f.seek(0, 2) - 8)
        with self.assertRaisesRegex(tyle.TyleFormatError, "past end"):
            tyle.load(path)


class LayoutTests(TmpDirTestCase):
    @staticmethod
    def address(tensor):
        return tensor.data.__array_interface__["data"][0]

    def test_data_section_is_page_aligned(self):
        path = self.path()
        tyle.write(tyle.TyleFile(metadata=base_metadata(), tensors=[raw_tensor("w")]), path)
        with open(path, "rb") as f:
            header = struct.unpack(HEADER, f.read(C.HEADER_SIZE))
        data_off = header[7]
        self.assertEqual(data_off % C.PAGE_SIZE, 0)

    def test_tensors_start_on_64_byte_boundaries(self):
        a = tyle.Tensor("a", (5,), np.arange(5, dtype=np.uint8))
        b = tyle.Tensor("b", (3,), np.arange(3, dtype=np.uint8))
        loaded = self.write_and_load([a, b])
        gap = self.address(loaded.tensor("b")) - self.address(loaded.tensor("a"))
        self.assertEqual(gap, 64)

    def test_exec_order_flag_orders_payloads(self):
        tensors = [raw_tensor(f"t{i}", (4,), np.uint8, exec_order_index=idx) for i, idx in enumerate([2, 0, 1])]
        loaded = self.write_and_load(tensors, flags=C.FLAG_EXEC_ORDER)
        by_order = sorted(loaded.tensors, key=lambda t: t.exec_order_index)
        addresses = [self.address(t) for t in by_order]
        self.assertEqual(addresses, sorted(addresses))
        self.assertEqual([t.name for t in loaded.tensors], ["t0", "t1", "t2"])  # directory keeps write order

    def test_without_exec_order_flag_payloads_keep_write_order(self):
        tensors = [raw_tensor(f"t{i}", (4,), np.uint8, exec_order_index=idx) for i, idx in enumerate([2, 0, 1])]
        loaded = self.write_and_load(tensors)
        addresses = [self.address(t) for t in loaded.tensors]
        self.assertEqual(addresses, sorted(addresses))


class ScheduleAndNumaTests(TmpDirTestCase):
    def test_schedule_roundtrip(self):
        sched = [tyle.ScheduleEntry("avx512_vnni", 16, 16, 16, 32, 1), tyle.ScheduleEntry("neon", 8, 4, 4, 8)]
        loaded = self.write_and_load([raw_tensor("w")], schedule=sched)
        self.assertEqual(loaded.schedule, sched)

    def test_no_schedule_reads_back_empty(self):
        self.assertEqual(self.write_and_load([raw_tensor("w")]).schedule, [])

    def test_numa_roundtrip_sets_flag(self):
        shards = [tyle.NumaShard(0, 0, [(0, 32), (32, 32)])]
        loaded = self.write_and_load([raw_tensor("w", (4, 4))], numa_socket_count=2, numa_shards=shards)
        self.assertTrue(loaded.flags & C.FLAG_NUMA_SHARDED)
        self.assertEqual(loaded.numa_socket_count, 2)
        self.assertEqual(loaded.numa_shards, shards)

    def test_no_numa_block_reads_back_empty(self):
        loaded = self.write_and_load([raw_tensor("w")])
        self.assertEqual((loaded.numa_socket_count, loaded.numa_shards), (0, []))
        self.assertFalse(loaded.flags & C.FLAG_NUMA_SHARDED)
