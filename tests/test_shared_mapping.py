"""Runs the cross-process sharing check (tools/check_shared_mapping.py) on an SME2 CPU such as Apple M4.

Skipped unless the CPU has SME2 and the KleidiAI source is available locally, as for the kernel test.
"""

import subprocess
import sys
import unittest

from .common import ROOT
from .test_kleidiai_kernels import SOURCE_AVAILABLE, tool


@unittest.skipUnless(tool.has_sme2(), "needs a CPU with SME2")
@unittest.skipUnless(SOURCE_AVAILABLE, "needs the KleidiAI source: set KLEIDIAI_SRC or run tools/run_kleidiai_kernels.py once")
class SharedMappingTests(unittest.TestCase):
    def test_processes_share_one_copy_of_the_weights(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "check_shared_mapping.py")],
            cwd=ROOT, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ALL PASS", result.stdout)
        for count in (1, 2, 4):
            self.assertRegex(result.stdout, rf"ok   tyle\s+{count}\s")
        self.assertIn("ok   control: 2 processes patching tensors", result.stdout)
        self.assertNotIn("FAIL", result.stdout)


if __name__ == "__main__":
    unittest.main()
