"""Mutation check: apply one small bug at a time to a scratch copy of the repo and run the tests.

Each mutation replaces one snippet in the Python sources. A mutation is "killed" when the test suite
fails on it and "survived" when the suite still passes, which means a missing or weak test.
The real repo is never modified. The C++ packer (tyle_pack.cpp) is not mutated.

Usage (from the repo root, after `pip install -e .`):
    python tools/mutation_check.py
Exit code is 1 if any mutation survived or could not be applied (its pattern no longer exists in the
source), so update the table below when you change the code it targets.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable

MUTATIONS = [
    # (id, file, old, new)
    ("arm xor mask", "tyle/arm.py", "XOR_MASK = 0x88", "XOR_MASK = 0x80"),
    ("arm no xor", "tyle/arm.py", " ^ np.uint8(XOR_MASK)", ""),
    ("arm wrong transpose", "tyle/arm.py", "qs.transpose(0, 2, 3, 1, 4)", "qs.transpose(0, 2, 1, 3, 4)"),
    ("arm 4x8 interleave", "tyle/arm.py", '"4x8": (4, 8)', '"4x8": (4, 4)'),
    ("arm 8x8 rows", "tyle/arm.py", '"8x8": (8, 8)', '"8x8": (4, 8)'),
    ("arm drop row check", "tyle/arm.py", "n <= 0 or k <= 0 or n % rows or k % QK4_0", "n <= 0 or k <= 0 or k % QK4_0"),
    ("arm size check loosened", "tyle/arm.py", "raw.size != n * kb * BLOCK_BYTES", "raw.size > n * kb * BLOCK_BYTES"),
    ("arm scale order", "tyle/arm.py", "blk[..., :2].transpose(0, 2, 1, 3)", "blk[..., :2].transpose(0, 2, 1, 3)[:, :, ::-1]"),
    ("arm view skips consistency", "tyle/arm.py", "(t.extras.get(\"q4_0i.rows\"), t.extras.get(\"q4_0i.interleave\")) != (rows, inter)", "False"),
    ("kai pad rows", "tyle/kleidiai.py", "np.repeat(rows[-1:], n_padded - n, axis=0)", "np.zeros((n_padded - n, rows.shape[1]), dtype=np.uint8)"),
    ("kai 4x8 kr", "tyle/kleidiai.py", 'KleidiaiRecipe("4x8", nr=4, kr=16)', 'KleidiaiRecipe("4x8", nr=4, kr=8)'),
    ("kai 8x8 nr", "tyle/kleidiai.py", 'KleidiaiRecipe("8x8", nr=8, kr=16)', 'KleidiaiRecipe("8x8", nr=4, kr=16)'),
    ("kai version check", "tyle/kleidiai.py", "if stored != expected_version:", "if False:"),
    ("kai packed size rounding", "tyle/kleidiai.py", "return -(-n // r.nr) * (k // QK4_0)", "return (n // r.nr) * (k // QK4_0)"),
    ("kai k check", "tyle/kleidiai.py", "k % QK4_0 or k % r.kr", "k % r.kr"),
    ("kai stored version", "tyle/kleidiai.py", '"kleidiai.version": KLEIDIAI_VERSION', '"kleidiai.version": "v0"'),
    ("kai zero point", "tyle/kleidiai.py", "RHS_ZERO_POINT = 8", "RHS_ZERO_POINT = 7"),
    ("kai consistency check", "tyle/kleidiai.py", "!= (r.nr, r.kr, r.sr, r.bl):", "!= (r.nr, r.kr, r.sr, r.bl) and False:"),
    ("amx comp factor", "tyle/amx.py", "comp = (128 * qs", "comp = (127 * qs"),
    ("amx round half", "tyle/amx.py", "np.abs(scaled) + 0.5", "np.abs(scaled) + 0.4"),
    ("amx scale divisor", "tyle/amx.py", "/ 127.0", "/ 128.0"),
    ("amx vnni transpose", "tyle/amx.py", "transpose(0, 2, 3, 1, 4)", "transpose(0, 2, 1, 3, 4)"),
    ("amx scales order", "tyle/amx.py", "d.reshape(nb, TILE_N, kb).transpose(0, 2, 1)", "d.reshape(nb, kb, TILE_N)"),
    ("amx geometry check", "tyle/amx.py", "raise ValueError(f\"tensor {t.name!r} was packed with a different tile geometry\")\n    n, k = t.dims\n    return np.asarray(t.data).reshape(n // TILE_N, k // TILE_K, TILE_BYTES)", "pass\n    n, k = t.dims\n    return np.asarray(t.data).reshape(n // TILE_N, k // TILE_K, TILE_BYTES)"),
    ("amx dtype check", "tyle/amx.py", "if qs.dtype != np.int8 or qs.ndim != 2:", "if qs.ndim != 2:"),
    ("lut bias check", "tyle/lut.py", "if int(w.max()) >= (1 << bits):", "if int(w.max()) > (1 << bits):"),
    ("lut bm check", "tyle/lut.py", "(m_total % self.bm == 0,", "(m_total % self.bm >= 0,"),
    ("lut mismatch check", "tyle/lut.py", "expected is not None and expected != stored", "expected is not None and expected == stored"),
    ("lut g shift", "tyle/lut.py", "(w[:, :, :, ig] << ig)", "(w[:, :, :, ig] << 0)"),
    ("lut zeros stack", "tyle/lut.py", "scales = np.stack([scales, zeros], axis=-2)", "scales = scales"),
    ("writer align", "tyle/writer.py", "TENSOR_ALIGN = 64", "TENSOR_ALIGN = 32"),
    ("writer page align", "tyle/writer.py", "_align(numa_off + len(numa_blob), C.PAGE_SIZE)", "_align(numa_off + len(numa_blob), 64)"),
    ("writer exec order", "tyle/writer.py", "order.sort(key=lambda i: tf.tensors[i].exec_order_index)", "order.sort(key=lambda i: -tf.tensors[i].exec_order_index)"),
    ("writer lut flag", "tyle/writer.py", "flags |= C.FLAG_HAS_LUT", "pass"),
    ("writer amx flag", "tyle/writer.py", "flags |= C.FLAG_HAS_AMX_TILES", "pass"),
    ("writer numa flag", "tyle/writer.py", "flags |= C.FLAG_NUMA_SHARDED", "pass"),
    ("writer numa count", "tyle/writer.py", "len(s.shards) != tf.numa_socket_count", "len(s.shards) > tf.numa_socket_count"),
    ("writer dup names", "tyle/writer.py", "if len(set(names)) != len(names):", "if False:"),
    ("reader major", "tyle/reader.py", "major != C.VERSION_MAJOR", "major < 0"),
    ("reader reserved flags", "tyle/reader.py", "flags >> 6", "flags >> 7"),
    ("reader reserved field", "tyle/reader.py", "reserved != 0 or", "False or"),
    ("reader bounds", "tyle/reader.py", "if end > len(buf):", "if end > len(buf) + 1000:"),
    ("reader magic", "tyle/reader.py", "bytes(buf[:4]) != C.MAGIC", "False"),
    ("reader extras longest owner", "tyle/reader.py", "owner = max(owners, key=len)", "owner = min(owners, key=len)"),
    ("reader model meta filter", "tyle/reader.py", "if not k.startswith(\"tensor.\")}", "}"),
    ("meta bool before int", "tyle/metadata.py", "if isinstance(value, bool):\n        return C.VT_BOOL", "if False:\n        return C.VT_BOOL"),
    ("meta string utf8", "tyle/metadata.py", "raw = value.encode(\"utf-8\")\n        return struct.pack(\"<I\", len(raw)) + raw", "raw = value.encode(\"latin-1\", \"replace\")\n        return struct.pack(\"<I\", len(raw)) + raw"),
    ("meta empty array", "tyle/metadata.py", "if not val:", "if False:"),
]

IGNORE = shutil.ignore_patterns("build", "dist", "dist_new", ".git", "__pycache__", "*.egg-info", ".kiro")


def main() -> int:
    survivors, errors = [], []
    for ident, rel, old, new in MUTATIONS:
        work = Path(tempfile.mkdtemp(prefix="tyle_mut_"))
        try:
            shutil.copytree(REPO, work / "r", ignore=IGNORE)
            target = work / "r" / rel
            text = target.read_text()
            if text.count(old) < 1:
                errors.append(ident)
                print(f"ERROR    {ident}: pattern not found in {rel}", flush=True)
                continue
            target.write_text(text.replace(old, new, 1))
            r = subprocess.run(
                [PY, "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-f"],
                cwd=work / "r", capture_output=True, text=True, timeout=600,
            )
            if r.returncode == 0:
                survivors.append(ident)
                print(f"SURVIVED {ident}", flush=True)
            else:
                first = next((l for l in r.stderr.splitlines() if l.startswith(("FAIL:", "ERROR:"))), "?")
                print(f"killed   {ident}  <- {first}", flush=True)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    print(f"\n{len(MUTATIONS)} mutations: {len(MUTATIONS) - len(survivors) - len(errors)} killed, "
          f"{len(survivors)} survived, {len(errors)} not applied")
    return 1 if survivors or errors else 0


if __name__ == "__main__":
    sys.exit(main())
