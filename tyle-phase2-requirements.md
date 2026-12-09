# TYLE Phase 2 Requirements: Filling llama.cpp's CPU Gaps

Method: 1FS32 (1 → 4 → 16 → 32)
Scope: CPU only, no GPU
Repo: [kactlabs/tyle](https://deepwiki.com/kactlabs/tyle)

---

## Where llama.cpp falls short on CPU

| Gap | What happens in llama.cpp | TYLE angle |
|---|---|---|
| Repacking at load time | Pre-packed tensor types were removed from the file format, so repacking happens only at runtime. Repacked weights go into a separate CPU_REPACK buffer outside the file mapping, which loses lazy paging and page sharing between processes. | Pre-packed tiles, mmap'd directly |
| NUMA support | Uses standard malloc with no NUMA policy; dual-socket systems reportedly lose 40–60%. Arm's NUMA-aware patch was reviewed but not merged because interest in server/cloud use is low. NUMA mirror modes exist only in forks. | NUMA shard maps |
| Build-time AMX gating | AMX use depends on building with `-march=native` / `GGML_NATIVE` on an AMX machine. Windows users report only AMX_INT8 can be enabled. | Runtime layout dispatch |
| Generic AMD kernels | EPYC has historically run generic kernels. AMD's fix is a separate ZenDNN backend that packs constant weights once and reuses the packed layout. | Zen-tuned layout in the same file |
| Long-context prefill | CPU prefill on large contexts is still slow, even according to CPU-focused forks. | Tiled KV cache, AMX prefill |

> llama.cpp changes quickly: verify each gap against current master before building on it.

---

## 1: The task

**How should TYLE fill the CPU gaps that llama.cpp leaves open, while staying loadable by llama.cpp users?**

---

## 4: Primary questions

- **A. Zero-repack loading:** How does TYLE replace llama.cpp's runtime repacking with pre-packed weights that stay mmap'd?
- **B. NUMA-native layout:** How does TYLE make multi-socket servers scale where llama.cpp's malloc-and-hope approach doesn't?
- **C. Portable hardware dispatch:** How does one `.tyle` file run at full speed on Intel, AMD, ARM and Windows without a native rebuild?
- **D. CPU-first runtime features:** Which other CPU features (long-context prefill, KV cache, MoE placement) can TYLE own, and how does it plug back into llama.cpp?

---

## 16: Requirements (phase 1)

### A. Zero-repack loading
1. Which llama.cpp repack paths should TYLE pre-bake first: AMX, aarch64 Q4_0, KleidiAI or RISC-V?
2. Can every packed tensor be mmap'd directly, so the CPU_REPACK buffer disappears completely?
3. What load-time and RSS reduction would show the advantage over GGUF plus runtime repack?
4. How does TYLE record the exact packing recipe so the verification harness can prove it matches the kernel?

### B. NUMA-native layout
5. Should NUMA shard maps support three modes: split per socket, mirror on every socket, and pin hot layers?
6. How should a matmul be split across sockets so each thread reads only local weights?
7. Should the file carry a default thread-to-node placement plan?
8. How does TYLE cut cross-socket barrier and sync overhead during decode?

### C. Portable hardware dispatch
9. Should one file hold multiple layout sections (AMX, AVX-512 VNNI, NEON/SVE, AVX2) and pick one at runtime with CPUID?
10. How do Windows users get AMX tile paths without building from source?
11. Should TYLE include a Zen-tuned AVX-512 layout so AMD users don't need a separate ZenDNN build?
12. What is the guaranteed slow-but-correct fallback layout?

### D. CPU-first runtime features
13. Should TYLE define a tile-aligned, quantized KV-cache layout for long-context CPU prefill?
14. For MoE models, should expert placement (which experts go to which NUMA node) be stored in the file?
15. Is integration a llama.cpp backend plugin, a GGUF ↔ TYLE converter, or both?
16. How do benchmarks compare TYLE with mainline llama.cpp, ik_llama.cpp and ZenDNN on the same machine?

---

## 32: Technique requirements (phase 2)

Each item states the requirement, the technique to meet it, and an acceptance test. Numbers marked *(proposed)* are starting thresholds to tune, not measured results. Items marked *(verify)* rest on OS or llama.cpp behavior that must be checked against current sources before building on it.

Conventions for all items:
- A failed check (hash mismatch, unsupported layout, missing NUMA support) stops with an explicit error or a logged warning that names the cause. No silent fallback to a different layout or mode.
- Every layout and recipe is identified by an ID that the harness can look up.

### A. Zero-repack loading

**A1. Byte-identical AMX packing.** *Status: done and verified under SIMDe emulation; reference files pinned to llama.cpp `56354d96`.*
- Requirement: `_amxpack` output equals llama.cpp's `pack_B` output byte for byte, so `mmq_ref.cpp` kernels read it unchanged.
- Technique: `tools/verify_llamacpp.py` extracts the packing code verbatim from `mmq_ref.cpp`, compiles it, and compares bytes for q4_0, q4_1, q8_0, q4_K, q5_K, q6_K and iq4_xs. Tile sizes are 288, 320, 608, 2368, 2880, 3360 and 2208 bytes.
- Acceptance: the harness prints `ALL MATCH`, after checking that `mmq_ref.cpp` and `ggml_common_ref.h` have the git blob hashes of llama.cpp `56354d96`. Open: run it natively on an AMX machine.

**A2. No fix-up pass at load.** *Status: done on Apple M4 (README items 18 and 19).*
- Requirement: the loader performs zero writes to tensor memory. Scales, mins and s8s8 compensation values live inside each tile.
- Technique: pack-time only. q8_0 tiles already hold 512 B of quants, 32 B of fp16 scales and 64 B of int32 compensation. Extend the same rule to the K-quant tiles (sub-block scales and mins) and record the intra-tile offsets of each field in the layout descriptor.
- Acceptance: map the file `PROT_READ`, run a forward pass, and confirm `Private_Dirty` is 0 for the tensor region in `/proc/<pid>/smaps`. Any copy-on-write page fails the test. On macOS (Apple M4), `vmmap` replaces `smaps`: the file's mappings must be `r--` with 0 dirty bytes, every kernel weight pointer must lie inside them, and `phys_footprint` must not grow by more than 2% of the weights; a copy-on-write control must show as dirty (`tools/check_zero_repack.py`).

**A3. `exec_order_index` drives prefetch.** *Status: done on Apple M4 for the internal SSD (README items 20 and 21).*
- Requirement: first-token latency on a cold page cache beats an unadvised mmap.
- Technique: a prefetch thread walks tensors in `exec_order_index` order and calls `madvise(MADV_WILLNEED)` on a sliding window of the next W layers (W configurable). Because the file stores tensors in that order, each window is one contiguous range.
- Acceptance: drop the page cache, then measure time to first token with the prefetch on and off, for 3 window sizes. Report the best W per disk type (NVMe, SATA SSD, network disk). On macOS (Apple M4), `MADV_WILLNEED` has no measurable effect for file mappings, so the prefetcher uses `fcntl(F_RDADVISE)`; the page cache is dropped per file with msync `MS_INVALIDATE` and checked with mincore (`tools/bench_prefetch.py`). Measured on the internal SSD: best W = 16, 148 ms against 1512 ms without prefetch for 864 MiB.

**A4. Huge pages.**
- Requirement: the file can be aligned for 2 MiB pages, and the loader reports whether huge pages were actually used. *(verify)*
- Technique: a header flag selects 2 MiB alignment for the data start and for each tensor; the writer reports the padding cost. At load, call `madvise(MADV_HUGEPAGE)` on the mapping. File-backed THP depends on kernel config and filesystem, and `MAP_HUGETLB` does not work on ordinary files. 1 GiB pages need hugetlbfs and are an optional mode, not the default.
- Acceptance: padding is under 1% of file size *(proposed)* for a 7B model; `FilePmdMapped` or `AnonHugePages` in `smaps` shows the actual outcome; decode tok/s is compared with 4 KiB pages.

**A5. Cross-process sharing.** *Status: done on Apple M4 (README item 22).*
- Requirement: N processes on one TYLE file use one copy of the weights.
- Technique: `MAP_SHARED` with `PROT_READ` over the page cache, and no per-process weight buffers.
- Acceptance: start 2 and 4 processes, then compare summed PSS with a single process. Do the same with GGUF plus runtime repack (each process holds its own CPU_REPACK buffer). Pass if summed PSS for weights stays within 5% of one copy *(proposed)*. macOS has no PSS: on Apple M4 each process reads its mapping with proc_pidinfo(PROC_PIDREGIONINFO), and the check requires one VM object across all processes, no shadow (copy-on-write) object or dirtied pages, a PSS equivalent (sum of private + shared/N resident pages) within 5% of one copy, and summed phys_footprint growth under 5% of one copy (`tools/check_shared_mapping.py`).

**A6. Model larger than RAM.** *Status: implemented on Apple M4 (README item 23); the full-size run (1.5x RAM, about 54 GiB) is pending.*
- Requirement: a model bigger than RAM still runs, with throughput limited by disk bandwidth and not by thrashing.
- Technique: sequential-window prefetch (as A3) plus `madvise(MADV_DONTNEED)` or `MADV_COLD` on layers already used. Decode must read every dense weight once per token, so the upper bound is disk bandwidth divided by model bytes. For MoE, only the active experts are read.
- Acceptance: run a model of at least 1.5× RAM; report tok/s against the disk-bandwidth bound and the major-fault rate per token.

**A7. Content hashes.**
- Requirement: a stale or corrupt pack is rejected with an error that names the tensor.
- Technique: store a hash for each tensor payload and one for the recipe (packer version, source llama.cpp commit, tile geometry, source quant). Hash the header and tensor directory on every load. Check payload hashes with `tyle verify` or an opt-in background thread, because hashing all payloads at load forces every page in and defeats lazy paging. Use a fast non-cryptographic hash (xxh3-64 or similar) for corruption checks.
- Acceptance: flip one byte in each of a tensor, the directory and the recipe; each case is caught by the intended check.

**A8. Quant-to-tile mapping.**
- Requirement: a written table of every ggml quant type with one of three statuses: *native tile* (done), *new TYLE tile* (needs a design), or *stored unpacked*.
- Technique: the 7 types llama.cpp's AMX path handles are *native tile*. Review q2_K, q3_K, the other iq types, mxfp4 and the f16/bf16/f32 types one by one. Types without a tile are stored row-major with an encoding tag, so one file can mix packed and unpacked tensors.
- Acceptance: the table lives in README.md, and the converter fails with the type name on any type that has no row in it.

### B. NUMA-native layout

**B9. Mirror cost and auto-switch.**
- Requirement: `numa-plan` computes the RAM cost of mirror mode and picks split mode when mirroring does not fit.
- Technique: mirror cost is `(nodes − 1) × weight_bytes`. Choose mirror only if every node has `weight_bytes + KV bytes + headroom` free (headroom 10% *(proposed)*). Otherwise choose split.
- Acceptance: unit tests on synthetic topologies for a fit case, a no-fit case and a boundary case. The chosen mode and the numbers are printed.

**B10. Topology in the file.**
- Requirement: the file works on any node count without repacking.
- Technique: shards are cut on N-tile boundaries (16 rows). Tiles are stored in `{NB, KB}` order, so a range of NB values is a contiguous byte range. The file records the target socket count as a hint only. At load, the runtime recomputes ranges for the actual node count.
- Acceptance: load a file planned for 2 nodes on 1, 2 and 4 nodes. The output is identical in each case and no tensor bytes are rewritten.

**B11. Per-node KV cache.**
- Requirement: each node's KV cache holds only the heads its threads compute.
- Technique: partition KV heads across nodes (a query-head group stays with its KV head under GQA), and allocate each partition on its node. If `n_kv_heads` is not divisible by the node count, report it and use a different split (for example by layer range). Do not silently mirror.
- Acceptance: `numastat -p` shows KV pages on the owning node; remote-access ratio for attention is under 5% *(proposed)*.

**B12. Linux memory-policy calls.** *(verify)*
- Requirement: weights and buffers land on the intended node, with a documented behavior when libnuma is missing.
- Technique: `mbind` with `MPOL_BIND` on mapped ranges, `move_pages` for pages already resident, and `numa_alloc_onnode` for anonymous buffers (KV, activations). A file-backed page lives once in the page cache, so true mirroring needs per-node copies in anonymous memory or separate per-node file sections; a single mapping can't be mirrored. Without libnuma, call the syscalls directly and read `/sys/devices/system/node`. Without NUMA support in the kernel, run single-node and log a warning.
- Acceptance: after load, `move_pages` query mode reports at least 95% of each shard on its target node *(proposed)*.

**B13. SNC and NPS.**
- Requirement: the plan works on sub-NUMA clustering and AMD NPS modes.
- Technique: treat each OS-reported NUMA node as a shard domain (not each socket). Read the distance matrix from sysfs. On AMD, optionally group threads by shared L3 (`cache/index3/shared_cpu_list`) to keep each CCD's threads on its own weight range.
- Acceptance: run on an SNC-enabled Xeon and on EPYC in NPS1 and NPS4; the plan matches `lscpu` and `numactl -H` in each.

**B14. `tyle numa-plan`.**
- Requirement: a CLI that reads topology and model, then emits the shard map and thread placement.
- Technique: inputs are node count, CPUs and free memory per node, distances, tensor sizes, and an optional mode override. The output is a JSON plan, and `--write` stores it in the file's NUMA section without touching tensor data. `--dry-run` prints the plan only.
- Acceptance: same input gives a byte-identical plan; the plan round-trips through the file writer and reader.

**B15. Fewer barriers in decode.**
- Requirement: at most 2 global synchronizations per transformer layer.
- Technique: split Q/K/V and gate/up along N (outputs are disjoint, so no reduction is needed). Split o_proj and down_proj along K, so each node produces a partial sum and one reduction follows. Use a two-level barrier (within node, then across nodes).
- Acceptance: count global barriers per token with a counter; compare decode tok/s with a single flat barrier.

**B16. Scaling test matrix.**
- Requirement: a fixed matrix with one scaling-efficiency number per cell.
- Technique: machines are a Xeon with AMX, an EPYC (NPS1 and NPS4), and a dual-socket Neoverse server such as a Graviton instance. For each, run 1 socket and 2 sockets, pinned. Scaling efficiency is `tok/s(2 sockets) ÷ (2 × tok/s(1 socket))`.
- Acceptance: 5 runs per cell, median and spread reported, plus the remote-DRAM access ratio from `perf` or `numastat`.

### C. Portable hardware dispatch

**C17. Multi-layout file structure.**
- Requirement: one file, one section per ISA layout, shared metadata and tokenizer.
- Technique: each tensor directory entry lists `(layout_id, offset, size, hash)` entries. The reader picks one layout and maps only that range, so unused layouts are never paged in. Metadata, tokenizer and the shard map exist once.
- Acceptance: a file with AMX and AVX2 layouts loads on each; `smaps` shows no resident pages from the unused layout.

**C18. `tyle slim`.**
- Requirement: strip layouts a given machine doesn't need.
- Technique: `tyle slim --keep avx2,fallback in.tyle out.tyle` copies metadata and the chosen sections, rewrites offsets, and keeps the recorded hashes.
- Acceptance: output size equals the kept sections plus metadata; the output passes `tyle verify` and gives the same logits as the source file on the kept layout.

**C19. Windows dispatch.** *(verify)*
- Requirement: AMX and AVX-512 paths run on Windows from a prebuilt wheel, with no `-march=native`.
- Technique: detect features with `__cpuidex` and `_xgetbv` (AMX needs the OS to enable the tile state in XCR0). Ship one kernel DLL per ISA (avx2, avx512_vnni, amx), each compiled with its own target flags, and `LoadLibrary` the one that CPUID allows. On Linux, AMX also needs a permission request via `arch_prctl(ARCH_REQ_XCOMP_PERM)`. Map the file with `CreateFileMapping` and `MapViewOfFile`.
- Acceptance: the wheel builds on MSVC or clang-cl without a native flag; on an AMX machine the log shows the AMX DLL loaded; on an AVX2-only machine it loads the AVX2 DLL.

**C20. ARM layout.**
- Requirement: a decision, with a test, on KleidiAI format versus a TYLE-native SME tile layout.
- Technique: KleidiAI packed formats are tied to specific kernel variants and versions. If TYLE stores KleidiAI layouts, the recipe ID records the KleidiAI version and variant (dotprod, i8mm, SME), and the verification harness compares bytes against the library's own packing routine, as A1 does for AMX. Define a TYLE SME layout only if KleidiAI lacks a needed shape.
- Acceptance: byte-exact match against KleidiAI's pack output for each stored variant.

**C21. Zen 4 and Zen 5.** *(verify)*
- Requirement: a layout choice for AMD that is measured against generic AVX2 and ZenDNN.
- Technique: detect AVX-512 VNNI and AVX-512 BF16 through CPUID and keep them as separate layout variants. Zen 4 executes 512-bit ops over a 256-bit datapath and Zen 5 has the wider one, so benchmark each. Use L3/CCD grouping from B13 for thread placement.
- Acceptance: on one Zen 4 and one Zen 5 machine, report prefill and decode tok/s for AVX2, AVX-512 VNNI, AVX-512 BF16 and ZenDNN.

**C22. T-MAC LUT as default for low-end CPUs.**
- Requirement: LUT becomes the default only where it wins.
- Technique: compare the LUT layout with the dot-product layout at 2, 3 and 4 bits on AVX2 and NEON machines. Include an accuracy check against the same quantized model (perplexity or logit difference).
- Acceptance: LUT is the default on an ISA only if decode tok/s is higher at equal accuracy on every machine tested for that ISA.

**C23. Versioned layout IDs.**
- Requirement: new ISAs can be added without breaking old readers.
- Technique: `layout_id = (family u16, variant u16, version u16)`. A reader skips IDs it doesn't know. Every file must carry the portable fallback layout (C12 in phase 1), so an old reader still loads. If no known layout exists, the reader errors and lists the IDs found.
- Acceptance: a file with a made-up future layout loads on the current reader through the fallback; a file without a fallback fails with the listed IDs.

**C24. Forced layout.**
- Requirement: `TYLE_FORCE_LAYOUT=<name>` selects a layout for debugging and fair benchmarks.
- Technique: the value is checked against both the file's sections and the CPU's features. A request the CPU can't run is an error (no silent substitution). The selected layout is always logged at startup and written into benchmark reports.
- Acceptance: forcing `avx2` on an AMX machine runs the AVX2 layout; forcing `amx` on an AVX2-only machine errors.

### D. CPU-first runtime features

**D25. Quantized tiled KV cache.**
- Requirement: a KV layout that AMX attention can read directly.
- Technique: int8 values with an fp16 scale per (head, token tile); K stored in tiles for QKᵀ, V stored transposed for PV; memory grown in fixed pages of tokens (for example 256 *(proposed)*).
- Acceptance: perplexity change under 1% relative to an fp16 KV cache *(proposed)*; prefill tok/s at 4k, 16k and 32k tokens compared with llama.cpp's default KV.

**D26. Separate prefill and decode layouts.**
- Requirement: record in the file which layout serves prefill and which serves decode, per tensor.
- Technique: two layout sections (for example AMX tiles and LUT). Both live in the file, but the loader maps only what each phase touches, and file size grows by the second layout's size.
- Acceptance: include both only if measured prefill and decode gains justify the added file size; report the size cost with the gains.

**D27. MoE expert placement and pinning.**
- Requirement: hot experts stay resident and cold experts page lazily.
- Technique: a calibration run counts expert activations; the file stores per-layer hotness and a node assignment. The loader `mlock`s hot experts (within `RLIMIT_MEMLOCK`) and leaves the rest to demand paging. Node assignment follows B10.
- Acceptance: on a MoE model, compare p50 and p99 per-token latency and major faults per token with and without pinning.

**D28. Speculative-decoding pairs.**
- Requirement: a draft and main model in one file sharing one tokenizer.
- Technique: tensors carry a `draft.` or `main.` prefix. The writer rejects the pair if the tokenizer tables differ. One mapping serves both.
- Acceptance: the writer refuses a mismatched pair; accepted-token rate and tok/s match running the two models as separate files.

**D29. llama.cpp integration path.**
- Requirement: an ordered plan, least invasive first.
- Technique: (1) a lossless GGUF ↔ TYLE converter; (2) a prototype in a fork that wraps the mmap'd region as a ggml buffer so tensors skip the CPU_REPACK step; (3) propose upstream only after benchmark evidence from D31. Check current ggml buffer-type APIs before step 2. *(verify)*
- Acceptance: GGUF → TYLE → GGUF returns identical tensor bytes; the fork loads a TYLE file and produces the same logits as the GGUF source.

**D30. `tyle serve`.**
- Requirement: an OpenAI-compatible server for standalone use.
- Technique: `/v1/models`, `/v1/completions` and `/v1/chat/completions` with SSE streaming. This is blocked until a runtime executes the AMX or LUT kernels, which does not exist yet; one option is linking llama.cpp's kernels.
- Acceptance: the official OpenAI Python client completes a chat request and a streamed request against it.

**D31. Benchmark report.**
- Requirement: one fixed report format for every comparison.
- Technique: metrics are cold and warm load time, RSS and summed PSS, time to first token, prefill tok/s at 512, 4k and 32k tokens, decode tok/s, remote-access ratio, scaling efficiency per socket, and perplexity change. Compare TYLE against mainline llama.cpp, ik_llama.cpp and the ZenDNN build on the same machine and model quant. Record every commit hash, build flag, command line, thread count and layout.
- Acceptance: 5 runs per cell, median and spread reported; another person can repeat a run from the report alone.

**D32. Flagship demo.**
- Requirement: pick by criteria, decided only after the runtime from D30 exists.
- Technique: score the three candidates on (a) how many of A, B, C and D the demo exercises, (b) how large the measured gap to llama.cpp is, (c) how many people can run it. A dual-socket Xeon with AMX running a MoE model touches A, B, C and D27 on one machine. A 70B dense model on dual-socket EPYC shows B most clearly. An 8B model on a Windows laptop shows C19 and reaches the most users.
- Acceptance: the chosen demo has a published benchmark report (D31) and a one-command reproduction.

---

## Where to start

**A2 (zero-repack mmap) and B5 (NUMA modes).** These are the two gaps that are clearly open, measurable, and tied to features TYLE already has: mmap'd tiles and NUMA shard maps. A1 is already done, so A2 builds directly on it.

---

## Sources

- [ggml: refactor online repacking (llama/10446)](https://huggingface.co/spaces/Xenobd/whisper.cpp/commit/163128e9f2f24320bfb690dcc26dcec0b5d2656f)
- [llama.cpp b8169: fix AMX and add batched support](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b8169)
- [Add Intel AMX support to ggml (#8998)](https://app.semanticdiff.com/gh/ggerganov/llama.cpp/pull/8998/overview)
- [Enabling AMX on Windows 11 with llama.cpp (Intel Community)](https://community.intel.com/t5/Intel-Xeon-Processor-and-Server/llama-cpp-How-to-enable-AMX-on-Windows-11-when-using-llama-cpp/m-p/1690197)
- [Scaling llama.cpp on Neoverse N2: cross-NUMA issues](https://semiengineering.com/scaling-llama-cpp-on-neoverse-n2-solving-cross-numa-performance-issues/)
- [llama.cpp NUMA warning on multi-socket systems (CraftRigs)](https://craftrigs.pages.dev/troubleshooting/llama-cpp-numa-warning-speed-fix-multi-socket)
- [ik_llama.cpp NUMA mirror mode fork](https://prismix.dev/news/b8e827d5a05e)
- [Accelerate llama.cpp on AMD EPYC with ZenDNN](https://www.amd.com/en/developer/resources/technical-articles/2026/llama-cpp-on-amd-epyc.html)
- [ik_llama.cpp discussion #25: CPU long-context performance](https://github.com/ikawrakow/ik_llama.cpp/discussions/25)
