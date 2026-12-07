"""exec_order prefetch tests (requirements A3)."""

import os
import subprocess
import sys
import threading
import time
import unittest

import numpy as np

import tyle
from tyle import constants as C
from tyle.prefetch import PAGE_SIZE

from .common import ROOT, TmpDirTestCase, base_metadata

MACOS = sys.platform == "darwin"


def write_model(case, sizes, exec_order, path=None, flags=C.FLAG_EXEC_ORDER):
    """Write tensors of the given byte sizes and exec_order_index values; return the loaded file."""
    tensors = [
        tyle.Tensor(f"t{i}", (size,), np.full(size, i % 251, dtype=np.uint8), exec_order_index=order)
        for i, (size, order) in enumerate(zip(sizes, exec_order))
    ]
    path = path or case.path()
    tyle.write(tyle.TyleFile(metadata=base_metadata(), tensors=tensors, flags=flags), path)
    return tyle.load(path)


class Recorder:
    def __init__(self):
        self.calls = []
        self.lock = threading.Lock()

    def __call__(self, start, length):
        with self.lock:
            self.calls.append((start, length))


class StepTests(TmpDirTestCase):
    def test_steps_follow_exec_order_and_group_equal_indices(self):
        tf = write_model(self, [5000, 7000, 3000, 9000], [2, 0, 1, 1])
        steps = tyle.exec_order_steps(tf)
        self.assertEqual([s.index for s in steps], [0, 1, 2])
        self.assertEqual([s.tensors for s in steps], [("t1",), ("t2", "t3"), ("t0",)])

    def test_ranges_are_page_aligned_and_cover_their_tensors(self):
        tf = write_model(self, [40000, 70000, 30000], [0, 1, 2])
        base = np.frombuffer(tf.mapping, np.uint8, count=1).ctypes.data  # mapping offset 0 is the file start
        for step in tyle.exec_order_steps(tf):
            self.assertEqual(step.start % PAGE_SIZE, 0)
            self.assertTrue(step.end % PAGE_SIZE == 0 or step.end == len(tf.mapping))
            for name in step.tensors:
                t = tf.tensor(name)
                offset = t.data.ctypes.data - base
                self.assertLessEqual(step.start, offset)
                self.assertLessEqual(offset + t.data.nbytes, step.end)

    def test_exec_order_file_keeps_consecutive_steps_contiguous(self):
        tf = write_model(self, [50000] * 4, [3, 1, 0, 2])
        steps = tyle.exec_order_steps(tf)
        for a, b in zip(steps, steps[1:]):
            self.assertLessEqual(a.start, b.start)  # stored in execution order, so ranges only move forward

    def test_needs_a_loaded_file(self):
        tf = tyle.TyleFile(metadata=base_metadata(), tensors=[])
        with self.assertRaisesRegex(ValueError, "no mapping"):
            tyle.exec_order_steps(tf)

    def test_load_records_mapping_and_path(self):
        path = self.path("m.tyle")
        tf = write_model(self, [100], [0], path=path)
        self.assertEqual(tf.path, path)
        self.assertEqual(len(tf.mapping), os.path.getsize(path))


class PrefetcherTests(TmpDirTestCase):
    def setUp(self):
        super().setUp()
        self.tf = write_model(self, [50000] * 6, list(range(6)))
        self.steps = tyle.exec_order_steps(self.tf)

    def expected(self, positions):
        return [(self.steps[i].start, self.steps[i].end - self.steps[i].start) for i in positions]

    def test_window_runs_ahead_in_order(self):
        rec = Recorder()
        with tyle.Prefetcher(self.tf, window=2, advise=rec) as pf:
            pf.begin(0)
            self.assertTrue(pf.wait_advised(2))
            time.sleep(0.05)
            self.assertEqual(rec.calls, self.expected([0, 1, 2]))  # nothing beyond step 0 + 2
            pf.begin(1)
            self.assertTrue(pf.wait_advised(3))
        self.assertEqual(rec.calls, self.expected([0, 1, 2, 3]))

    def test_window_is_clipped_at_the_last_step(self):
        rec = Recorder()
        with tyle.Prefetcher(self.tf, window=10, advise=rec) as pf:
            pf.begin(4)
            self.assertTrue(pf.wait_advised(5))
        self.assertEqual(rec.calls, self.expected(range(6)))

    def test_window_zero_advises_only_the_current_step(self):
        rec = Recorder()
        with tyle.Prefetcher(self.tf, window=0, advise=rec) as pf:
            pf.begin(0)
            self.assertTrue(pf.wait_advised(0))
            time.sleep(0.05)
            self.assertEqual(pf.advised_through, 0)

    def test_each_step_is_advised_once_even_when_begin_goes_backwards(self):
        rec = Recorder()
        with tyle.Prefetcher(self.tf, window=1, advise=rec) as pf:
            pf.begin(3)
            pf.begin(0)  # before the thread catches up: the target must not move back
            self.assertTrue(pf.wait_advised(4, timeout=1.0))
            time.sleep(0.05)
        self.assertEqual(rec.calls, self.expected(range(5)))

    def test_nothing_is_advised_before_begin(self):
        rec = Recorder()
        with tyle.Prefetcher(self.tf, window=3, advise=rec):
            time.sleep(0.05)
        self.assertEqual(rec.calls, [])

    def test_errors_in_the_thread_surface_on_close(self):
        def failing(start, length):
            raise OSError("disk gone")

        pf = tyle.Prefetcher(self.tf, window=1, advise=failing).__enter__()
        pf.begin(0)
        pf.wait_advised(0, timeout=1.0)
        with self.assertRaisesRegex(RuntimeError, "prefetch thread failed"):
            pf.close()

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "window"):
            tyle.Prefetcher(self.tf, window=-1, advise=Recorder())
        with self.assertRaisesRegex(ValueError, "method"):
            tyle.Prefetcher(self.tf, window=1, method="fadvise")
        with tyle.Prefetcher(self.tf, window=1, advise=Recorder()) as pf:
            with self.assertRaises(IndexError):
                pf.begin(6)

    def test_willneed_method_runs(self):
        with tyle.Prefetcher(self.tf, window=2, method="willneed") as pf:
            pf.begin(0)
            self.assertTrue(pf.wait_advised(2))


@unittest.skipUnless(MACOS, "page-cache helpers and F_RDADVISE are macOS only")
class PageCacheTests(TmpDirTestCase):
    def big_file(self, mib=32):
        path = self.path("big.bin")
        with open(path, "wb") as f:
            f.write(os.urandom(mib << 20))
        return path

    def test_evict_and_resident_fraction(self):
        path = self.big_file()
        with open(path, "rb") as f:
            while f.read(8 << 20):
                pass
        self.assertGreater(tyle.resident_fraction(path), 0.99)
        tyle.evict_page_cache(path)
        self.assertLess(tyle.resident_fraction(path), 0.01)

    def test_rdadvise_prefetcher_makes_a_cold_file_resident(self):
        path = self.path("m.tyle")
        tf = write_model(self, [4 << 20] * 8, list(range(8)), path=path)
        del tf
        tyle.evict_page_cache(path)
        self.assertLess(tyle.resident_fraction(path), 0.01)
        tf = tyle.load(path)
        with tyle.Prefetcher(tf, window=8) as pf:  # default method: F_RDADVISE
            pf.begin(0)
            self.assertTrue(pf.wait_advised(7))
        deadline = time.time() + 5
        while tyle.resident_fraction(path) < 0.95 and time.time() < deadline:
            time.sleep(0.01)
        self.assertGreater(tyle.resident_fraction(path), 0.95)  # read by the kernel, without touching a page

    def test_rdadvise_rejects_a_closed_descriptor(self):
        path = self.big_file(1)
        fd = os.open(path, os.O_RDONLY)
        os.close(fd)
        with self.assertRaises(OSError):
            tyle.prefetch.rdadvise(fd, 0, 1 << 20)


sys.path.insert(0, str(ROOT / "tools"))
import run_kleidiai_kernels as kernel_tool  # noqa: E402

SOURCE_AVAILABLE = bool(os.environ.get("KLEIDIAI_SRC")) or (ROOT / "build" / f"kleidiai-{kernel_tool.KLEIDIAI_VERSION}").exists()


@unittest.skipUnless(kernel_tool.has_sme2(), "needs a CPU with SME2")
@unittest.skipUnless(SOURCE_AVAILABLE, "needs the KleidiAI source: set KLEIDIAI_SRC or run tools/run_kleidiai_kernels.py once")
class BenchPrefetchTests(unittest.TestCase):
    def test_quick_benchmark_runs_cold_and_prefetch_wins(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "bench_prefetch.py"), "--quick"],
            cwd=ROOT, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ALL PASS", result.stdout)
        self.assertIn("ok   best window rd W=", result.stdout)
        self.assertNotIn("FAIL", result.stdout)


if __name__ == "__main__":
    unittest.main()
