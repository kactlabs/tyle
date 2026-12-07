"""Runs real KleidiAI SME2 micro-kernels on tyle-packed weights (tools/run_kleidiai_kernels.py).

Skipped unless the CPU has SME2 and the KleidiAI source is available locally (KLEIDIAI_SRC, or build/ after
running the tool once), so the suite never downloads anything.
"""

import os
import subprocess
import sys
import unittest

from .common import ROOT

sys.path.insert(0, str(ROOT / "tools"))
import run_kleidiai_kernels as tool  # noqa: E402

SOURCE_AVAILABLE = bool(os.environ.get("KLEIDIAI_SRC")) or (ROOT / "build" / f"kleidiai-{tool.KLEIDIAI_VERSION}").exists()


@unittest.skipUnless(tool.has_sme2(), "needs a CPU with SME2")
@unittest.skipUnless(SOURCE_AVAILABLE, "needs the KleidiAI source: set KLEIDIAI_SRC or run tools/run_kleidiai_kernels.py once")
class KleidiaiKernelTests(unittest.TestCase):
    def test_sme2_kernels_compute_the_right_product_on_tyle_packed_weights(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "run_kleidiai_kernels.py")],
            cwd=ROOT, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ALL PASS", result.stdout)
        for kernel in ("q4_0 sme2", "q8_0 sme ", "q6_K sme ", "q4_K sme2"):
            self.assertIn(f"ok   {kernel}", result.stdout)
        self.assertNotIn("FAIL", result.stdout)


if __name__ == "__main__":
    unittest.main()
