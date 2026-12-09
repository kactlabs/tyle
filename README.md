# tyle

TYLE (Tiled Inference Layout Encoding): a CPU-native, single-file model format for local LLM inference.
Spec: https://csp.gitbook.io/genai/foss/tyle

## Plan

Progress against the spec (v0.2 draft): https://csp.gitbook.io/genai/foss/tyle

### Done

1. **Container (§1-3, §5-7):** 64-byte header with flags and magic `TYLE`, GGUF-style KV metadata,
   tensor directory, optional schedule hints and NUMA shard map, page-aligned tensor data ordered by
   `exec_order_index` when `FLAG_EXEC_ORDER` is set. The reader returns zero-copy `numpy` views over an `mmap`.
2. **LUT packing (§4.3):** `tyle.pack_lut_weights` is a port of T-MAC `preprocess_weights`.
   `tyle.make_lut_tensors` builds the `<name>` (LUT indices) and `<name>.scales` tensors with the tuning
   stored as `lut.*`. `tyle.lut_view` reshapes a loaded tensor to the kernel layout and rejects a tuning
   mismatch.
3. **AMX q8_0 packing (§4.4):** `tyle.quantize_q8_0` (ggml reference quantizer) and `tyle.pack_amx_q8_0`
   port llama.cpp `pack_B<block_q8_0>`. `tyle.make_amx_q8_0_tensor` builds the tensor (`amx.*` stored),
   `tyle.amx_q8_0_view` returns the `(N/16, K/32, 608)` tile grid. Each 608-byte tile holds 512 B of
   VNNI-interleaved int8 quants, 16 fp16 scales and 16 int32 s8s8 compensation values.

4. **AMX packing for all source quants (§4.4):** `tyle/src/tyle_pack.cpp` is a portable scalar C++ port of
   llama.cpp `mmq.cpp` (`pack_qs`, `pack_B`, `s8s8_compensation`, `convert_B_packed_format`) for `q4_0`,
   `q4_1`, `q8_0`, `q4_K`, `q5_K`, `q6_K` and `iq4_xs`. It is built as the extension `tyle._amxpack` and
   works on any CPU. `tyle.pack_amx(quant, blocks, n, k)` takes raw ggml blocks (as in a GGUF tensor) and
   returns the `(N/16, K/block_k, tile_bytes)` grid; `tyle.make_amx_tensor` and `tyle.amx_view` wrap it.
   The reference files `mmq_ref.cpp` and `ggml_common_ref.h` from llama.cpp are kept in `tyle/src/`.
   Verified byte for byte against llama.cpp's own `pack_B` code for all seven quants (see item 5).
5. **Byte-exact check against llama.cpp (§4.4):** `tools/verify_llamacpp.py` cuts the packing code out of
   `tyle/src/mmq_ref.cpp` verbatim, compiles it with `tyle/src/verify_llamacpp.cpp` against
   [SIMDe](https://github.com/simd-everywhere/simde) (which provides the AVX2/AVX-512 intrinsics on any CPU,
   so it runs on arm64), packs random ggml blocks with both implementations and compares the bytes.
   Result: all seven quants match at three sizes each, and the tile sizes equal llama.cpp's `get_tile_size`.
   Run it with `python tools/verify_llamacpp.py` after `pip install -e .`. It needs `clang++` and `git`
   (it clones SIMDe into `build/simde`, or set `SIMDE_DIR`). The harness is not part of the wheel build.
   `mmq_ref.cpp` and `ggml_common_ref.h` are byte-identical to llama.cpp commit
   `56354d960f6da37d0de1d52f3cc5254b24298423` (`ggml/src/ggml-cpu/amx/mmq.cpp`, last changed in `37a77fb`,
   and `ggml/src/ggml-common.h`, last changed in `85c5522`). The harness checks their git blob hashes first
   and stops if either file differs.
   It checks the packing code under SIMDe's emulation, not on real AVX-512 or AMX hardware.

6. **Interleaved Q4_0 for aarch64 and AVX2 (§4.2):** `tyle.pack_q4_0_interleaved(blocks, n, k, variant)` is a
   numpy port of llama.cpp `repack.cpp` (`make_block_q4_0x4`, `make_block_q4_0x8`, `repack_q4_0_to_q4_0_4_bl`,
   `repack_q4_0_to_q4_0_8_bl`) for the `4x4` (NEON dotprod), `4x8` (NEON i8mm) and `8x8` (AVX2, SVE 256-bit)
   variants. `tyle.make_q4_0_interleaved_tensor` stores it as `GROUPWISE` encoding with `SIMD_BLOCKED` layout and
   `q4_0i.*` extras. `tyle.q4_0_interleaved_view` returns the `(N/R, K/32, tile_bytes)` grid.
7. **Byte-exact check of the Q4_0 repack (§4.2):** `tools/verify_llamacpp_repack.py` cuts the repack code out of
   `tyle/src/repack_ref.cpp` verbatim, compiles it with `tyle/src/verify_repack.cpp`, and compares bytes for all
   three variants at three sizes each. Result: all match. The code is scalar C++, so the check runs natively
   on arm64 and x86 with no SIMDe. `repack_ref.cpp` and `repack_ref.h` come from llama.cpp commit
   `56354d960f6da37d0de1d52f3cc5254b24298423`. Only the packing is checked: no NEON, i8mm or AVX2 kernel
   has consumed TYLE's output.

8. **KleidiAI Q4_0 (§4.2):** `tyle.pack_q4_0_kleidiai(blocks, n, k, recipe)` reproduces the RHS packing llama.cpp
   runs for Q4_0 before calling KleidiAI kernels (`kai_run_rhs_pack_nxk_qsi4c32pscalef16_qsu4c32s16s0`, KleidiAI
   v1.32.0, with `bl=32`, `sr=2`, zero points 1 and 8). Recipes are `4x4` (nr 4, kr 8, NEON dotprod), `4x8`
   (nr 4, kr 16, NEON i8mm) and `8x8` (nr 8, kr 16, SVE i8mm). When N is not a multiple of `nr`, the missing
   rows repeat the last row, as KleidiAI does. For N that is a multiple of `nr`, the bytes equal the item 6
   interleave of the same name. `tyle.make_q4_0_kleidiai_tensor` stores `kleidiai.*` extras including the
   KleidiAI version, and `tyle.q4_0_kleidiai_view` rejects a tensor packed for another version.
9. **Byte-exact check against KleidiAI (§4.2):** `tools/verify_kleidiai.py` compiles KleidiAI's own pack routine
   (`tyle/src/kleidiai_ref/`, copied unchanged from the v1.32.0 source archive, whose MD5 matches the one
   llama.cpp pins; Apache-2.0, see the SPDX headers) and compares bytes and packed size for all three recipes,
   including N not a multiple of `nr`. Result: all match. It is plain C and runs natively. Only the packing is
   checked: no KleidiAI micro-kernel has consumed TYLE's output.
10. **KleidiAI SME2 Q4_0 (§4.2):** `tyle.pack_q4_0_kleidiai_sme2(blocks, n, k, svl_bits)` reproduces
    `kai_run_rhs_pack_nxk_qsi4c32ps1s0scalef16_qsu4c32s16s0_neon`, which llama.cpp uses for both SME2 Q4_0
    kernels (`nr = 4 * SVL/32`, `kr=4`, `sr=2`). The layout differs from item 8: per group of `nr` rows,
    all 32-column blocks' weights come first (8 words of 4 weights per block, natural order, no XOR, one word
    per row), then the fp16 scales. The bytes depend on the CPU's streaming vector length, so
    `tyle.q4_0_kleidiai_sme2_view(t, expected_svl_bits)` rejects a tensor packed for another SVL or KleidiAI
    version. KleidiAI leaves the rows of a final partial group unwritten; TYLE zero-fills them.
    `tyle.make_q4_0_kleidiai_sme2_tensor` builds the tensor.
11. **Byte-exact check of SME2 packing (§4.2):** `tools/verify_kleidiai.py` also compiles KleidiAI's SME2 pack
    routine and compares bytes and size for SVL 128 to 2048 bits, including partial final groups. Result: all
    match. The routine uses NEON intrinsics, so this part runs only on AArch64 and is skipped elsewhere. The
    SME2 kernel itself is run on these bytes in item 17.
12. **KleidiAI Q8_0 (§4.2):** `tyle.pack_q8_0_kleidiai(blocks, n, k, recipe, svl_bits=None)` does what llama.cpp
    does for Q8_0 weights, in two steps. First `tyle.requantize_q8_0_per_channel`: KleidiAI's Q8 kernels take
    one scale per row, so llama.cpp replaces the per-32 block scales with `max|value| / 127` over the row and
    re-rounds every value to int8 in [-127, 127]. **This is lossy**: a row whose blocks have different scales
    loses the small blocks' precision, and a block far below the row maximum can round to zero. Then
    `tyle.pack_qsi8cx` runs `kai_run_rhs_pack_nxk_qsi8cxp_qsi8cx_neon` (KleidiAI v1.32.0, `sr=1`,
    `lhs_zero_point=1`). Per group of `nr` rows it stores the int8 weights in chunks of `kr` with rows
    interleaved, then per-row int32 sums, float32 scales and a zero bias block; missing rows repeat the last
    row. Recipes: `dotprod` (nr 4, kr 4), `i8mm` (nr 4, kr 8), `sve` (nr 8, kr 8, 256-bit SVE) and `sme`
    (nr = 4 * SVL/32, kr 4, SME and SME2 give the same bytes). `tyle.make_q8_0_kleidiai_tensor` stores
    `kleidiai.*` extras including `requantization`, and `tyle.q8_0_kleidiai_view` rejects another KleidiAI
    version or, for `sme`, another SVL. The `sve` parameters come from llama.cpp's adapter table and its
    `nr == gemv.nr` assertion and were not run on SVE hardware.
13. **Byte-exact check of Q8_0 (§4.2):** `tools/verify_kleidiai_q8.py` checks both steps against the originals.
    The requantization loop is cut verbatim out of `tyle/src/kleidiai_llamacpp_ref.cpp` (llama.cpp
    `ggml-cpu/kleidiai/kleidiai.cpp`, commit `56354d960f6da37d0de1d52f3cc5254b24298423`) and compared on int8
    values and the float scale bits. The packing is compared with KleidiAI's own routine for every recipe and
    SVL 128 to 2048, including N not a multiple of `nr`. Result: all match.
14. **KleidiAI Q6_K (§4.2):** llama.cpp sends Q6_K through the same int8 path as Q8_0. `tyle.dequantize_q6_K`
    ports ggml `dequantize_row_q6_K`; `tyle.requantize_q6_K_per_channel` then applies the item 12 per-row step to
    the dequantized floats, and `tyle.pack_q6_K_kleidiai` / `tyle.make_q6_K_kleidiai_tensor` /
    `tyle.q6_K_kleidiai_view` mirror the Q8_0 functions with the same recipes and checks. **The tensor is not
    lossless and is larger than the source:** 6-bit weights with 16 sub-block scales per 256 become 8-bit
    weights with one scale per row. `tools/verify_kleidiai_q8.py` also checks it: the dequantizer against
    `dequantize_row_q6_K` cut verbatim from `tyle/src/ggml_quants_ref.c` (llama.cpp `ggml-quants.c`, same
    commit) on float32 bits, the requantization against llama.cpp's loop, and the packing against KleidiAI.
    Result: all match.
15. **KleidiAI Q4_K (§4.2):** `tyle.pack_q4_K_kleidiai(blocks, n, k, svl_bits)` reproduces llama.cpp's
    `q4_k_rhs_pack`, which calls KleidiAI v1.32.0 `kai_matmul_pack_rhs_nxk_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme`
    (`bl=32`). Only SME2 kernels exist for Q4_K, so the layout depends on the streaming vector length
    (`nr = SVL/8` rows per panel). For each panel and each 32-weight sub-block it stores the 4-bit weights as
    nibble pairs interleaved across rows, then `nr` fp16 offsets (`-dmin * min6`) and `nr` fp16 scales
    (`d * scale6`), both with the first half of the rows in even slots and the second half in odd slots. The
    weights are unchanged, but the scales and offsets are products rounded to fp16, so the result is **not
    bit-exact to the Q4_K source**. Missing rows repeat the last row.
    `tyle.make_q4_K_kleidiai_tensor` and `tyle.q4_K_kleidiai_view(t, expected_svl_bits)` follow the SME2 Q4_0
    pattern: the SVL and the KleidiAI version are stored and checked.
16. **Byte-exact check of Q4_K (§4.2):** `tools/verify_kleidiai_q4_k.py` cuts llama.cpp's
    `q4_k_rhs_get_packed_size` and `q4_k_rhs_pack` verbatim out of `tyle/src/kleidiai_kernels_llamacpp_ref.cpp`
    (llama.cpp `ggml-cpu/kleidiai/kernels.cpp`, commit `56354d960f6da37d0de1d52f3cc5254b24298423`) and runs
    them on top of KleidiAI's unchanged pack routine. That routine is plain C with NEON intrinsics; it reads
    the vector length through a function KleidiAI writes in assembly, so the harness supplies its own, and any
    AArch64 machine can check SVL 128 to 2048 bits without SME hardware. Bytes, packed size and `nr` match for
    every case, including N that is not a multiple of `nr`. It builds only on AArch64 and is skipped
    elsewhere. The SME2 kernel itself is run on these bytes in item 17.
17. **Real SME2 kernels on TYLE-packed weights:** `tools/run_kleidiai_kernels.py` executes KleidiAI v1.32.0's own
    SME2 GEMV micro-kernels (compiled unchanged from the source archive, which it downloads into `build/` and
    checks against the MD5 llama.cpp pins, or takes from `KLEIDIAI_SRC`) on weights packed by TYLE, with the
    activation packers llama.cpp pairs with them: Q4_0 (`qsi8d32p1x4_qsi4c32p4vlx4_1x4vl_sme2_sdot`), Q8_0 and
    Q6_K (`qai8dxp1x4_qsi8cxp4vlx4_1x4vl_sme2_dot`) and Q4_K (`qsi8d32p1x4_qai4c32p16vsx4s1s0sf16_1x16vs_sme2_dot`).
    Each output `y = W x` is compared with a numpy model of the kernel's arithmetic (same activation
    quantization, exact integer dot products); the relative error must stay below 1e-5. On an Apple M4 Max
    (SVL 512 bits) it is 3e-8 to 5e-7 for every kernel and shape, including N not a multiple of `nr`. Against
    the plain float product of the dequantized weights it is 3e-3 to 1.3e-2, the cost of 8-bit activations
    and, for Q8_0/Q6_K, the per-row requantization. A control that packs the weights with two rows swapped
    gives 8e-2 or more, so the check sees a wrong layout. Kernel and pack files are built with SVE2/SME2 but
    no auto-vectorization, and everything else with NEON only, because the M4 runs SVE instructions only in
    streaming mode. Needs an SME2 CPU; otherwise it prints a skip line. Not covered: the SME2 GEMM (m > 1)
    kernels, and the NEON/SVE KleidiAI kernels.
18. **Layout descriptors, no fix-up at load (requirements A2):** every packer records where each field sits
    inside one packed unit, in `layout.unit` (block, tile, panel or subblock_panel), `layout.unit_bytes` and
    `layout.fields` (`"name:offset:size"` strings). The scales, mins, offsets, row sums and AMX q8_0
    compensation all live inside the unit, so a loader never writes to tensor memory. `tyle.check_layout(t)`
    proves the fields cover each unit exactly and the payload is a whole number of units, `tyle.layout_fields`
    returns them, and `tyle.field_view(t, name)` gives a zero-copy view of one field across all units. Covered:
    every AMX tile type (sizes equal llama.cpp's `get_tile_size`), the Q4_0 interleave and every KleidiAI
    layout. LUT tensors keep their scales in a separate tensor and have no descriptor.
19. **Zero-repack check on Apple M4 (requirements A2):** `tools/check_zero_repack.py` writes a 35 MiB model with
    SME2 Q4_0, Q8_0, Q6_K and Q4_K tensors (K = 4096) and, in a fresh process, runs the SME2 kernels on the
    tensors' own mmap addresses. vmmap shows the `model.tyle` mapping as `r--` with 0 dirty bytes (all 35 MiB
    resident), every kernel pointer lies inside it, and the process footprint grows by about 0.1 MiB. A control
    that maps the file copy-on-write and writes one byte per tensor shows up as 64 KiB dirty (four 16 KiB
    pages), which shows the check can see a fix-up pass. For comparison, loading the same weights as raw ggml
    blocks and repacking them into private buffers, as llama.cpp's CPU_REPACK buffer does, adds a 35 MiB copy
    (61 MiB footprint with numpy's temporaries) and about 0.3 s of numpy repack time, against about 10 ms for
    TYLE. Both paths give bit-identical outputs that match the exact kernel model.
20. **exec_order prefetch (requirements A3):** `tyle.Prefetcher(tf, window=W)` runs a background thread that keeps
    read-ahead W steps ahead of the consumer, in `exec_order_index` order (`tyle.exec_order_steps` groups the
    tensors by step and gives each step's page-aligned byte range; with `FLAG_EXEC_ORDER` consecutive steps
    are contiguous). The consumer calls `begin(step)` and never blocks. The default method is `F_RDADVISE`,
    macOS's asynchronous read-ahead; `method="willneed"` uses `madvise(MADV_WILLNEED)`, which has no
    measurable effect for file mappings on macOS. `tyle.load` now records the mapping and path on the
    `TyleFile`. `tyle.evict_page_cache` (msync `MS_INVALIDATE`, no root needed) and `tyle.resident_fraction`
    (mincore) make and verify a cold start; both are macOS only.
21. **Cold first-token benchmark on Apple M4 (requirements A3):** `tools/bench_prefetch.py` times `tyle.load` plus
    one SME2 GEMV per layer over 96 Q4_0 layers (864 MiB), each run in a fresh process on an evicted file
    (mincore shows 0.0% resident before every run), 5 runs per mode, round-robin. On the internal SSD (APPLE
    SSD AP1024Z, 6.5 GB/s cold sequential read), median times: plain mmap 1512 ms; `F_RDADVISE` with W = 1,
    4 and 16: 153, 152 and 148 ms (10.2x for W = 16, about 95% of the disk's sequential speed); `MADV_WILLNEED`
    with W = 4: 1455 ms (1.04x); `F_RDADVISE` on the whole file at load: 202 ms; warm (compute only): 71 ms.
    The window size matters little on this disk; W = 16 is best. `--quick` runs a 12-layer version for the
    test suite. Only the internal SSD was measured: there is no external or network disk on this machine.
22. **Cross-process sharing on Apple M4 (requirements A5):** `tools/check_shared_mapping.py` runs 1, 2 and 4
    processes at the same time on the 35 MiB SME2 model from item 19. Each loads the weights, runs one SME2 GEMV
    per tensor, and measures itself while all are alive. macOS has no PSS, so each process reads its mapping with
    `proc_pidinfo(PROC_PIDREGIONINFO)`. With TYLE, every process maps the same VM object, with no shadow
    (copy-on-write) object and no dirtied pages; the PSS equivalent (private + shared/N resident pages, summed)
    is 35.1 MiB, one copy, for N = 1, 2 and 4, and the summed footprint grows by 0.2 MiB at most. Loading the
    same weights the llama.cpp way (repack into private buffers) costs 35 MiB of weight copies per process: 70
    MiB for N = 2 and 140 MiB for N = 4 (120 and 247 MiB footprint with numpy's temporaries). A control in
    which 2 processes patch tensors through copy-on-write mappings is flagged (shadow depth 4, 8 dirtied pages,
    share mode `COW`). macOS reports a mapping held by a single process as `PRIVATE` with its resident pages
    counted as private even though they are clean file pages, so private page counts are not used as the copy
    test. The TYLE package needed no change for A5: `tyle.load` already maps files read-only and shared (A2).
23. **Models larger than RAM (requirements A6):** `tyle.write` now streams payloads one tensor at a time from
    zero-copy byte views, so writing a model needs no more memory than its largest non-contiguous tensor (it
    used to build every payload as bytes first). `tyle.Prefetcher(..., release_behind=True)` drops each finished
    step from memory once the consumer has moved past it, with `msync(MS_INVALIDATE)` on whole pages before the
    current step (`tyle.prefetch.release_range`). On macOS that is the only call that does this: on a cached
    256 MiB mapping it drops exactly the given half, while `madvise(MADV_DONTNEED)` and `MADV_FREE` leave the
    pages resident and `MADV_PAGEOUT` is not supported. One Prefetcher covers one pass; use a new one per token.
    `tools/bench_larger_than_ram.py` builds an SME2 Q4_0 model (16384 x 4096 layers, 36 MiB each) of at least
    1.5x RAM by default and runs tokens in three modes (plain mmap, prefetch, prefetch + release), reporting
    tok/s against the disk bound, disk bytes read per token (read amplification: 1.00x means each weight read
    once), resident fraction and swap growth. macOS counts a fault on a file page as `ru_majflt` and `ri_pageins`
    even when the page is cached, so the tool measures disk reads with `ri_diskio_bytesread` instead. The
    `--quick` run (2 GiB, 1 token, not larger than RAM) gives: plain mmap 0.26 tok/s (9% of the disk bound),
    prefetch 3.08 tok/s (102%), prefetch + release 2.56 tok/s (85%) with 1.8% of the file resident afterwards;
    all modes read 1.00x the model per token. The full-size run (at least 54 GiB on this 36 GiB M4) has not
    been run yet.

Per-tensor parameters (e.g. `lut.bits`, `amx.source_quant`) go in `Tensor.extras` and are stored in the
metadata block as `tensor.<name>.<key>`.

### Repack path order (phase 1, A1)

Order in which TYLE pre-bakes llama.cpp repack paths:

1. **AMX:** done (item 4 and 5 above), with the reference files pinned to llama.cpp `56354d96`. Still to do:
   run the byte check and an AMX kernel on real AMX hardware.
2. **aarch64 Q4_0:** done (items 6 and 7 above). The byte check runs natively. Still to do: run it on real
   NEON i8mm / dotprod and AVX2 hardware with a kernel consuming the output.
3. **KleidiAI:** done for Q4_0 on NEON dotprod, NEON i8mm, SVE i8mm and SME2 (items 8 to 11 above) and for Q8_0
   on NEON dotprod, NEON i8mm, SVE and SME/SME2 (items 12 and 13), Q6_K through the same int8 path (item 14),
   and Q4_K on SME2 (items 15 and 16); the KleidiAI version is stored with each tensor, and SME tensors also
   store the SVL. The SME2 GEMV kernels run correctly on TYLE's bytes (item 17). Still to do: the non-SME2
   SME kernels for Q4_0 if llama.cpp adds them, and running the GEMM and NEON/SVE kernels.
4. **RISC-V:** last, until there is hardware and demand.

### Not Yet

1. **Encodings and layouts without a packer (§4.1, §4.2):** `CODEBOOK` exists only as an enum value.
   `GROUPWISE` with `SIMD_BLOCKED` is used by the Q4_0 interleave and the KleidiAI packers (items 6 to 16).
2. **Activation-sparsity block (open item 6):** `HAS_SPARSITY` is reserved in the spec but not specified.
   The reader accepts the flag and ignores any block.
3. **GPU repack (§8, open item 5):** `gpu_offload_score` is stored, but the writer never sets
   `GPU_REPACK_HINT`. The single-layout vs dual-layout decision is open.
4. **Alignment policy (open item 7):** tensor data starts on a 4096-byte page and tensors inside it are
   64-byte aligned. Apple silicon uses 16 KiB pages, so on the M4 a tensor can share its first and last page
   with a neighbour. There is no 16 KiB, 2 MB huge-page or straddle-avoidance logic.
5. **Versioning rules (open item 8):** the reader rejects a different major version only. Unknown
   `encoding` or `tile_layout` values are not handled.
6. **Kernels (outside the format):** only the KleidiAI SME2 GEMV kernels have run on TYLE-packed weights
   (item 17). Nothing runs LUT, AMX, NEON or SVE matmuls, so no full model output has been checked. The AMX
   packing was never run on AMX hardware.
7. **Converter (outside the format):** nothing turns a HF or GGUF model into `.tyle` yet.
8. **Spec sync:** the LUT scales go in a separate `<name>.scales` tensor, and `lut.biased_uint` and
   `lut.scales_tensor` are extra keys. They need to be added to spec §4.3 or removed.

Not in the spec:

- The LUT scales go in a separate `<name>.scales` tensor, and `lut.biased_uint` / `lut.scales_tensor` are
  extra keys. They need to be added to spec §4.3 or removed.

## Usage

```python
import numpy as np
import tyle
from tyle import constants as C

tf = tyle.TyleFile(
    metadata={
        "tyle.arch": "llama",
        "tyle.name": "demo",
        "tyle.context_length": tyle.Typed(C.VT_U32, 2048),
        "tyle.embedding_length": tyle.Typed(C.VT_U32, 64),
        "tyle.block_count": tyle.Typed(C.VT_U32, 2),
        "tyle.head_count": tyle.Typed(C.VT_U32, 4),
        "tyle.head_count_kv": tyle.Typed(C.VT_U32, 4),
        "tyle.target_isa": ["avx512_vnni"],
        "tyle.tokenizer.model": "bpe",
        "tyle.tokenizer.tokens": ["a", "b"],
    },
    tensors=[tyle.Tensor("w", (4, 4), np.zeros((4, 4), np.float32))],
)
tyle.write(tf, "demo.tyle")
print(tyle.load("demo.tyle").tensor("w").data.shape)
```

### LUT tensors

```python
# w: uint8 (M, K), values already biased by 2**(bits-1); scales/zeros: (M, K // group_size)
params = tyle.LutParams(bits=2)  # g=4, bm=512, kfactor=16, simd_n_in=16, simd_n_out=8
tensors = tyle.make_lut_tensors("blk.0.attn_q", w, scales, zeros, params)
# ... tyle.write(tyle.TyleFile(metadata, tensors), "model.tyle")
packed = tyle.lut_view(tyle.load("model.tyle").tensor("blk.0.attn_q"), expected=params)
```

Shapes must satisfy: `K % g == 0`, `(K//g) % kfactor == 0`, `(M*bits) % bm == 0`.
The packed layout is only valid for the tuning it was built with.

### AMX q8_0 tensors

```python
qs, d = tyle.quantize_q8_0(weights)          # weights: float (N, K), N % 16 == 0, K % 32 == 0
tensor = tyle.make_amx_q8_0_tensor("blk.0.ffn_up", qs, d)
tiles = tyle.amx_q8_0_view(tyle.load("model.tyle").tensor("blk.0.ffn_up"))
```

### AMX tensors for any source quant

```python
# blocks: raw ggml blocks, N rows of K/block_k blocks (e.g. the bytes of a GGUF q4_K tensor)
tensor = tyle.make_amx_tensor("blk.0.ffn_up", "q4_K", blocks, n=N, k=K)
tiles = tyle.amx_view(tyle.load("model.tyle").tensor("blk.0.ffn_up"))
```

## Tests

```
/opt/miniconda3/envs/test12/bin/python -m unittest discover -s tests -t .
```

The tests use only the standard library `unittest`. They cover the container (header, metadata, alignment,
schedule, NUMA), the LUT, AMX, interleaved Q4_0 and KleidiAI packers, and the five byte-exact harnesses
(llama.cpp AMX, llama.cpp Q4_0 repack, KleidiAI Q4_0, KleidiAI Q8_0 and Q6_K, KleidiAI Q4_K). `tests/test_kleidiai_kernels.py` runs item 17's real SME2 kernels; it skips without an SME2 CPU or without
the KleidiAI source locally (set `KLEIDIAI_SRC`, or run `tools/run_kleidiai_kernels.py` once), so the suite
never downloads anything. The harness tests skip when `clang++` (or `clang` for the
KleidiAI one) is missing, and the AMX one also skips without a SIMDe checkout
(set `SIMDE_DIR`, or run `tools/verify_llamacpp.py` once to clone it). The native packer tests skip when
`tyle._amxpack` is not built.

`python tools/mutation_check.py` checks the tests themselves. It applies 141 small bugs one at a time to a
scratch copy of the Python sources and reports any the suite fails to catch. A mutation only counts as killed
when a named test fails; a run that exits non-zero without one (a crash) is reported as unclear, with its full
output in `build/mutation_unclear/`. It exits 1 if a mutation survives, is unclear, or no longer applies. It does not mutate the C++ packer.

## Install

The AMX packer is C++ (`tyle/src/tyle_pack.cpp`), so installing from source needs a C++ compiler.

```
/opt/miniconda3/envs/test12/bin/pip install -r requirements.txt
/opt/miniconda3/envs/test12/bin/pip install -e .
```
