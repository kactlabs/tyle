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
LOG_DIR = REPO / "build" / "mutation_unclear"  # full output of runs that failed without a failing test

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
    ("kai neon pack-function check", "tyle/kleidiai.py", 'if t.extras.get("kleidiai.pack_function") != PACK_FUNCTION:', "if False:"),
    ("sme2 nr", "tyle/kleidiai.py", "return svl_bits // 8", "return svl_bits // 16"),
    ("sme2 weight order", "tyle/kleidiai.py", "np.concatenate([qs & 0x0F, qs >> 4], axis=-1)", "np.concatenate([qs >> 4, qs & 0x0F], axis=-1)"),
    ("sme2 nibble order", "tyle/kleidiai.py", "weights[..., 0::2] | (weights[..., 1::2] << 4)", "weights[..., 1::2] | (weights[..., 0::2] << 4)"),
    ("sme2 scales order", "tyle/kleidiai.py", "rows[..., :2].transpose(0, 2, 1, 3))", "rows[..., :2].transpose(0, 2, 1, 3)[:, :, ::-1])"),
    ("sme2 word transpose", "tyle/kleidiai.py", "words.transpose(0, 2, 3, 1, 4)", "words.transpose(0, 2, 1, 3, 4)"),
    ("sme2 padding", "tyle/kleidiai.py", "rows = np.zeros((groups * nr, kb, BLOCK_BYTES), dtype=np.uint8)", "rows = np.full((groups * nr, kb, BLOCK_BYTES), 255, dtype=np.uint8)"),
    ("sme2 packed size", "tyle/kleidiai.py", "return -(-n // nr) * nr * (k // QK4_0) * BLOCK_BYTES", "return n * (k // QK4_0) * BLOCK_BYTES"),
    ("sme2 svl check", "tyle/kleidiai.py", "if stored_svl != expected_svl_bits:", "if False:"),
    ("sme2 version check", "tyle/kleidiai.py", "if stored_version != expected_version:", "if False:"),
    ("sme2 pack-function check", "tyle/kleidiai.py", 'if t.extras.get("kleidiai.pack_function") != PACK_FUNCTION_SME2:', "if False:"),
    ("sme2 consistency check", "tyle/kleidiai.py", "!= (nr, SME2_KR, SME2_SR, QK4_0):", "!= (nr, SME2_KR, SME2_SR, QK4_0) and False:"),
    ("sme2 svl choices", "tyle/kleidiai.py", "tuple(128 * 2**i for i in range(5))", "tuple(128 * 2**i for i in range(6))"),
    ("q8 scale divisor", "tyle/kleidiai_q8.py", "max_abs / np.float32(127.0)", "max_abs / np.float32(128.0)"),
    ("q8 round half even", "tyle/kleidiai_q8.py", "np.sign(product) * np.floor(np.abs(product) + 0.5)", "np.rint(product)"),
    # a lower bound of -128 instead of -127 would be equivalent (scaled values never reach -127.5), so tighten instead
    ("q8 clip", "tyle/kleidiai_q8.py", "np.clip(rounded, -127, 127)", "np.clip(rounded, -127, 126)"),
    ("q8 size check loosened", "tyle/kleidiai_q8.py", "raw.size != n * kb * BLOCK_BYTES", "raw.size > n * kb * BLOCK_BYTES"),
    ("q8 pad rows", "tyle/kleidiai_q8.py", "rows[n:, :k] = qdata[-1]", "rows[n:, :k] = 0"),
    ("q8 pad scales", "tyle/kleidiai_q8.py", "row_scales[n:] = scales[-1]", "row_scales[n:] = 0"),
    ("q8 zero point", "tyle/kleidiai_q8.py", "sum(axis=1) * LHS_ZERO_POINT", "sum(axis=1) * 2"),
    ("q8 chunk order", "tyle/kleidiai_q8.py", ".transpose(0, 2, 1, 3)  # (G, K/kr, nr, kr)", ".transpose(0, 1, 2, 3)  # (G, K/kr, nr, kr)"),
    ("q8 sve nr", "tyle/kleidiai_q8.py", 'Q8Recipe("sve", nr=8, kr=8)', 'Q8Recipe("sve", nr=16, kr=8)'),
    ("q8 i8mm kr", "tyle/kleidiai_q8.py", 'Q8Recipe("i8mm", nr=4, kr=8)', 'Q8Recipe("i8mm", nr=4, kr=4)'),
    ("q8 sme kr", "tyle/kleidiai_q8.py", 'Q8Recipe("sme", nr=sme2_nr(svl_bits), kr=4, svl_bits=svl_bits)', 'Q8Recipe("sme", nr=sme2_nr(svl_bits), kr=8, svl_bits=svl_bits)'),
    ("q8 sme needs svl", "tyle/kleidiai_q8.py", "if svl_bits is None:\n            raise", "if False:\n            raise"),
    ("q8 svl only for sme", "tyle/kleidiai_q8.py", "    if svl_bits is not None:\n        raise", "    if False:\n        raise"),
    ("q8 packed size", "tyle/kleidiai_q8.py", "return -(-n // recipe.nr) * recipe.nr * (k_internal", "return n * (k_internal"),
    ("q8 svl check", "tyle/kleidiai_q8.py", 'if recipe_name == "sme" and stored_svl != expected_svl_bits:', "if False:"),
    ("q8 version check", "tyle/kleidiai_q8.py", "if stored_version != expected_version:", "if False:"),
    ("q8 pack-function check", "tyle/kleidiai_q8.py", 'if t.extras.get("kleidiai.pack_function") != PACK_FUNCTION:', "if False:"),
    ("q8 consistency check", "tyle/kleidiai_q8.py", "!= (r.nr, r.kr, r.sr):", "!= (r.nr, r.kr, r.sr) and False:"),
    ("q8 requantization tag", "tyle/kleidiai_q8.py", '"kleidiai.requantization": "per_channel_max_abs_127"', '"kleidiai.requantization": "none"'),
    ("q6 high bits shift", "tyle/kleidiai_q8.py", "(lo & 0xF) | (((qh >> 0) & 3) << 4)", "(lo & 0xF) | (((qh >> 0) & 3) << 3)"),
    ("q6 qh bit pair", "tyle/kleidiai_q8.py", "(hi & 0xF) | (((qh >> 2) & 3) << 4)", "(hi & 0xF) | (((qh >> 4) & 3) << 4)"),
    ("q6 ql source", "tyle/kleidiai_q8.py", "(lo >> 4) | (((qh >> 4) & 3) << 4)", "(hi >> 4) | (((qh >> 4) & 3) << 4)"),
    ("q6 bias", "tyle/kleidiai_q8.py", ".astype(np.int8) - np.int8(32)", ".astype(np.int8) - np.int8(31)"),
    ("q6 scale stride", "tyle/kleidiai_q8.py", "(np.arange(4) * 2)[:, None]", "(np.arange(4) * 1)[:, None]"),
    ("q6 scale step", "tyle/kleidiai_q8.py", "is_ = np.arange(32) // 16", "is_ = np.arange(32) // 8"),
    ("q6 size check", "tyle/kleidiai_q8.py", "raw.size != n * kb * Q6_K_BLOCK_BYTES", "raw.size > n * kb * Q6_K_BLOCK_BYTES"),
    ("q6 k check", "tyle/kleidiai_q8.py", "if n <= 0 or k <= 0 or k % QK_K:", "if n <= 0 or k <= 0:"),
    ("q6 tensor source", "tyle/kleidiai_q8.py", '_make_tensor(name, packed, n, k, r, recipe, "q6_K"', '_make_tensor(name, packed, n, k, r, recipe, "q8_0"'),
    ("q6 view source", "tyle/kleidiai_q8.py", 'return _view(t, "q6_K", "Q6_K"', 'return _view(t, "q8_0", "Q6_K"'),
    ("q4k scale mask", "tyle/kleidiai_q4k.py", "scale[..., sub] = scale_bits & 0x3F", "scale[..., sub] = scale_bits & 0x1F"),
    ("q4k scale high bits", "tyle/kleidiai_q4k.py", "(low & 0x0F) | ((scale_bits & 0xC0) >> 2)", "(low & 0x0F) | ((scale_bits & 0xC0) >> 3)"),
    ("q4k min high bits", "tyle/kleidiai_q4k.py", "((low >> 4) & 0x0F) | ((min_bits & 0xC0) >> 2)", "((low >> 4) & 0x0F)"),
    ("q4k sub-block nibbles", "tyle/kleidiai_q4k.py", "np.stack([qs & 0x0F, qs >> 4], axis=4)", "np.stack([qs >> 4, qs & 0x0F], axis=4)"),
    ("q4k nibble pairs", "tyle/kleidiai_q4k.py", "weights[..., 0::2] | (weights[..., 1::2] << 4)", "weights[..., 1::2] | (weights[..., 0::2] << 4)"),
    ("q4k word transpose", "tyle/kleidiai_q4k.py", "words.transpose(0, 2, 3, 4, 1, 5)", "words.transpose(0, 2, 3, 1, 4, 5)"),
    ("q4k offset sign", "tyle/kleidiai_q4k.py", 'offsets = (-(dmin[..., None] * min6.astype(np.float32))).astype("<f2")', 'offsets = (dmin[..., None] * min6.astype(np.float32)).astype("<f2")'),
    ("q4k row permutation", "tyle/kleidiai_q4k.py", "2 * (np.arange(nr) - half) + 1", "2 * (np.arange(nr) - half)"),
    ("q4k metadata order", "tyle/kleidiai_q4k.py", "enumerate((offsets, scales))", "enumerate((scales, offsets))"),
    ("q4k pad rows", "tyle/kleidiai_q4k.py", "np.repeat(rows[-1:], groups * nr - n, axis=0)", "np.zeros((groups * nr - n, kb, BLOCK_BYTES), dtype=np.uint8)"),
    ("q4k packed size", "tyle/kleidiai_q4k.py", "-(-n // nr) * (k // SUBBLOCK)", "(n // nr) * (k // SUBBLOCK)"),
    ("q4k k check", "tyle/kleidiai_q4k.py", "k % QK_K", "k % 128"),
    ("q4k size check", "tyle/kleidiai_q4k.py", "raw.size != n * kb * BLOCK_BYTES", "raw.size > n * kb * BLOCK_BYTES"),
    ("q4k svl check", "tyle/kleidiai_q4k.py", "if stored_svl != expected_svl_bits:", "if False:"),
    ("q4k version check", "tyle/kleidiai_q4k.py", "if stored_version != expected_version:", "if False:"),
    ("q4k pack-function check", "tyle/kleidiai_q4k.py", 'if t.extras.get("kleidiai.pack_function") != PACK_FUNCTION:', "if False:"),
    ("q4k consistency check", "tyle/kleidiai_q4k.py", "!= (nr, KR, SR, BL):", "!= (nr, KR, SR, BL) and False:"),
    ("q4k precision tag", "tyle/kleidiai_q4k.py", '"kleidiai.scale_precision": "fp16"', '"kleidiai.scale_precision": "fp32"'),
    ("layout overlap check", "tyle/layout.py", "if offset != cursor:", "if offset > cursor:"),
    ("layout cover check", "tyle/layout.py", "if cursor != unit_bytes:", "if cursor > unit_bytes:"),
    ("layout whole units", "tyle/layout.py", "if payload % unit_bytes:", "if False:"),
    ("layout offsets", "tyle/layout.py", "        offset += size", "        offset = size"),
    ("layout field view offset", "tyle/layout.py", "units[:, offset : offset + size]", "units[:, 0:size]"),
    ("layout unit bytes check", "tyle/layout.py", "if not isinstance(unit_bytes, int) or unit_bytes <= 0:", "if not isinstance(unit_bytes, int):"),
    ("reader read-only map", "tyle/reader.py", "access=mmap.ACCESS_READ", "access=mmap.ACCESS_COPY"),
    ("desc amx q8_0", "tyle/amx.py", '"q8_0": [("weights", 512), ("d", 32), ("compensation", 64)]', '"q8_0": [("weights", 512), ("compensation", 64), ("d", 32)]'),
    ("desc amx q6_K", "tyle/amx.py", '("weights_high", 1024), ("scales", 256)', '("weights_high", 768), ("scales", 512)'),
    ("desc block", "tyle/arm.py", '[("d", 2 * rows), ("weights", QS_BYTES * rows)]', '[("weights", QS_BYTES * rows), ("d", 2 * rows)]'),
    ("desc sme2 q4_0", "tyle/kleidiai.py", '[("weights", (k // QK4_0) * nr * 16), ("d", (k // QK4_0) * nr * 2)]', '[("d", (k // QK4_0) * nr * 2), ("weights", (k // QK4_0) * nr * 16)]'),
    ("desc q8 panel", "tyle/kleidiai_q8.py", '("sums", r.nr * SUM_BYTES),\n            ("scales", r.nr * SCALE_BYTES)', '("scales", r.nr * SCALE_BYTES),\n            ("sums", r.nr * SUM_BYTES)'),
    ("desc q4k subblock", "tyle/kleidiai_q4k.py", '("offsets", nr * 2), ("scales", nr * 2)', '("scales", nr * 2), ("offsets", nr * 2)'),
    ("prefetch window clamp", "tyle/prefetch.py", "min(step + self.window, len(self.steps) - 1)", "min(step + self.window + 1, len(self.steps) - 1)"),
    ("prefetch monotonic target", "tyle/prefetch.py", "self._target = max(self._target, min(", "self._target = (min("),
    ("prefetch align start", "tyle/prefetch.py", "aligned_lo = lo // PAGE_SIZE * PAGE_SIZE", "aligned_lo = lo"),
    ("prefetch align end", "tyle/prefetch.py", "aligned_hi = min(-(-hi // PAGE_SIZE) * PAGE_SIZE, size)", "aligned_hi = min(hi, size)"),
    ("prefetch step order", "tyle/prefetch.py", "for index in sorted(groups):", "for index in groups:"),
    ("prefetch skip advise", "tyle/prefetch.py", "if step.end > step.start:", "if False:"),
    ("prefetch error surfacing", "tyle/prefetch.py", "        if self._error is not None:\n            raise", "        if False:\n            raise"),
    ("prefetch default method", "tyle/prefetch.py", 'method: str = "rdadvise"', 'method: str = "willneed"'),
    ("prefetch window check", "tyle/prefetch.py", "if window < 0:", "if window < -1:"),
    ("evict flag", "tyle/prefetch.py", "MS_INVALIDATE = 0x2", "MS_INVALIDATE = 0x1"),
    ("resident bit", "tyle/prefetch.py", "sum(b & 1 for b in vec.raw)", "sum(b & 2 for b in vec.raw)"),
    ("reader path", "tyle/reader.py", "mapping=mm, path=path)", "mapping=mm, path=None)"),
    ("release flag ignored", "tyle/prefetch.py", "return self.release_behind and self._released < self._current", "return False"),
    ("release into current step", "tyle/prefetch.py", "end = self.steps[release_upto].start", "end = self.steps[release_upto].end"),
    ("release start", "tyle/prefetch.py", "start = self.steps[self._released].start", "start = self.steps[0].start"),
    ("release progress", "tyle/prefetch.py", "self._released = release_upto", "self._released = release_upto - 1"),
    ("release align check", "tyle/prefetch.py", "if start % PAGE_SIZE:", "if False:"),
    ("release accounting", "tyle/prefetch.py", "self.released_bytes += end - start", "self.released_bytes += 0"),
    ("writer payload order", "tyle/writer.py", "arr = np.ascontiguousarray(np.asarray(data))", "arr = np.asarray(data)"),
    ("writer payload length", "tyle/writer.py", "return int(np.asarray(data).nbytes)", "return int(np.asarray(data).size)"),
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
    survivors, errors, unclear = [], [], []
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
                stdin=subprocess.DEVNULL,  # an inherited stdin may be closed when this runs in the background
            )
            if r.returncode == 0:
                survivors.append(ident)
                print(f"SURVIVED {ident}", flush=True)
                continue
            first = next((l for l in r.stderr.splitlines() if l.startswith(("FAIL:", "ERROR:"))), None)
            if first is None:
                # a non-zero exit without a failing test is a crash or a broken run, not a caught mutation
                unclear.append(ident)
                LOG_DIR.mkdir(parents=True, exist_ok=True)
                log = LOG_DIR / (ident.replace(" ", "_") + ".log")
                log.write_text(f"exit {r.returncode}\n--- stdout ---\n{r.stdout}\n--- stderr ---\n{r.stderr}")
                print(f"UNCLEAR  {ident}: exit {r.returncode} with no failing test, output in {log}", flush=True)
            else:
                print(f"killed   {ident}  <- {first}", flush=True)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    killed = len(MUTATIONS) - len(survivors) - len(errors) - len(unclear)
    print(f"\n{len(MUTATIONS)} mutations: {killed} killed, {len(survivors)} survived, "
          f"{len(unclear)} unclear, {len(errors)} not applied")
    return 1 if survivors or errors or unclear else 0


if __name__ == "__main__":
    sys.exit(main())
