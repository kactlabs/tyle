"""Runs the zero-repack load check (tools/check_zero_repack.py) on an SME2 CPU such as Apple M4.

Skipped unless the CPU has SME2 and the KleidiAI source is available locally, as for the kernel test.
"""

import subprocess
import sys
import unittest

from .common import ROOT
from .test_kleidiai_kernels import SOURCE_AVAILABLE, tool


@unittest.skipUnless(tool.has_sme2(), "needs a CPU with SME2")
@unittest.skipUnless(SOURCE_AVAILABLE, "needs the KleidiAI source: set KLEIDIAI_SRC or run tools/run_kleidiai_kernels.py once")
class ZeroRepackTests(unittest.TestCase):
    def test_weights_are_used_from_a_clean_read_only_mapping(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "check_zero_repack.py")],
            cwd=ROOT, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ALL PASS", result.stdout)
        for check in ("model.tyle mapped read-only", "0 dirty bytes", "kernels read weights from the mapping",
                      "footprint grew", "control: a copy-on-write fix-up is detected"):
            self.assertIn(f"ok   {check}", result.stdout)
        self.assertNotIn("FAIL", result.stdout)


if __name__ == "__main__":
    unittest.main()
