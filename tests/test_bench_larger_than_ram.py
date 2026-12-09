"""Runs tools/bench_larger_than_ram.py --quick (2 GiB, 1 token): the mechanics of requirements A6 on Apple M4.

The full benchmark needs a model of at least 1.5x RAM and is run by hand. Skipped unless the CPU has SME2 and the
KleidiAI source is available locally, as for the kernel test.
"""

import re
import subprocess
import sys
import unittest

from .common import ROOT
from .test_kleidiai_kernels import SOURCE_AVAILABLE, tool


@unittest.skipUnless(tool.has_sme2(), "needs a CPU with SME2")
@unittest.skipUnless(SOURCE_AVAILABLE, "needs the KleidiAI source: set KLEIDIAI_SRC or run tools/run_kleidiai_kernels.py once")
class LargerThanRamQuickTests(unittest.TestCase):
    def test_release_mode_streams_with_a_small_resident_set(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "bench_larger_than_ram.py"), "--quick"],
            cwd=ROOT, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ALL PASS", result.stdout)
        rows = {m: re.search(rf"^{m}\s+(\S+)\s+(\d+)%.*?(\S+)x\s+\d+\s+(\S+)%", result.stdout, re.M)
                for m in ("mmap", "prefetch", "release")}
        for mode, row in rows.items():
            self.assertIsNotNone(row, f"no result row for {mode}")
            self.assertAlmostEqual(float(row[3]), 1.0, delta=0.05, msg=f"{mode} read each weight about once")
        self.assertLess(float(rows["release"][4]), 10.0)  # finished layers were dropped from memory
        self.assertGreater(float(rows["release"][1]), float(rows["mmap"][1]))


if __name__ == "__main__":
    unittest.main()
