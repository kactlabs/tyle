"""Runs the byte-exact verification harnesses against llama.cpp's own packing code.

Skipped when the tools they need are missing: a C++ compiler, and for the AMX check a SIMDe checkout.
"""

import os
import platform
import shutil
import subprocess
import sys
import unittest

from .common import ROOT

CXX = os.environ.get("CXX", "clang++")


def run_harness(script):
    return subprocess.run(
        [sys.executable, str(ROOT / "tools" / script)],
        cwd=ROOT, capture_output=True, text=True, timeout=900,
    )


@unittest.skipIf(shutil.which(CXX) is None, f"{CXX} not found")
class ByteExactTests(unittest.TestCase):
    def test_q4_0_repack_matches_llama_cpp(self):
        result = run_harness("verify_llamacpp_repack.py")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ALL MATCH", result.stdout)
        for variant in ("4x4", "4x8", "8x8"):
            self.assertIn(f"ok   {variant}", result.stdout)

    @unittest.skipIf(shutil.which(os.environ.get("CC", "clang")) is None, "C compiler not found")
    def test_kleidiai_q4_0_packing_matches_kleidiai(self):
        result = run_harness("verify_kleidiai.py")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ALL MATCH", result.stdout)
        for recipe in ("4x4", "4x8", "8x8"):
            self.assertIn(f"ok   {recipe}", result.stdout)
        if platform.machine().lower() in ("arm64", "aarch64"):  # the SME2 pack routine only builds on AArch64
            for svl in (128, 256, 512, 1024, 2048):
                self.assertIn(f"ok   sme2 SVL={svl:4d}", result.stdout)
        else:
            self.assertIn("skip sme2", result.stdout)

    @unittest.skipIf(shutil.which(os.environ.get("CC", "clang")) is None, "C compiler not found")
    def test_kleidiai_q8_0_requantization_and_packing_match(self):
        result = run_harness("verify_kleidiai_q8.py")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ALL MATCH", result.stdout)
        self.assertIn("ok   dequantize q6_K", result.stdout)
        for source in ("q8_0", "q6_K"):
            self.assertIn(f"ok   requantize {source}", result.stdout)
            for recipe in ("dotprod", "i8mm", "sve"):
                self.assertIn(f"ok   pack {source} {recipe}", result.stdout)
            for svl in (128, 256, 512, 1024, 2048):
                self.assertIn(f"ok   pack {source} sme SVL={svl:4d}", result.stdout)

    @unittest.skipIf(shutil.which(os.environ.get("CC", "clang")) is None, "C compiler not found")
    def test_kleidiai_q4_k_packing_matches_llama_cpp_and_kleidiai(self):
        result = run_harness("verify_kleidiai_q4_k.py")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ALL MATCH", result.stdout)
        if platform.machine().lower() in ("arm64", "aarch64"):  # the pack routine only builds on AArch64
            for svl in (128, 256, 512, 1024, 2048):
                self.assertIn(f"ok   q4_k SVL={svl:4d}", result.stdout)
        else:
            self.assertIn("skip q4_k", result.stdout)

    @unittest.skipUnless(
        os.environ.get("SIMDE_DIR") or (ROOT / "build" / "simde").exists(),
        "needs a SIMDe checkout: set SIMDE_DIR or run tools/verify_llamacpp.py once to clone it",
    )
    def test_amx_packing_matches_llama_cpp(self):
        result = run_harness("verify_llamacpp.py")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ALL MATCH", result.stdout)
        for quant in ("q4_0", "q4_1", "q8_0", "q4_K", "q5_K", "q6_K", "iq4_xs"):
            self.assertIn(f"ok   {quant}", result.stdout)


if __name__ == "__main__":
    unittest.main()
