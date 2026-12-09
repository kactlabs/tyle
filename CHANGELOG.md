# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Interleaved Q4_0 packing for aarch64 (`tyle.pack_q4_0_interleaved`, `make_q4_0_interleaved_tensor`,
  `q4_0_interleaved_view`): llama.cpp `repack.cpp` variants `4x4` (NEON dotprod), `4x8` (NEON i8mm) and `8x8`,
  stored as `GROUPWISE` encoding with `SIMD_BLOCKED` layout.
- KleidiAI Q4_0 packing (`tyle.pack_q4_0_kleidiai`) for the NEON dotprod, NEON i8mm and SVE i8mm recipes, and
  SME2 packing (`tyle.pack_q4_0_kleidiai_sme2`) whose layout depends on the streaming vector length.
- KleidiAI Q8_0 and Q6_K packing (`tyle.pack_q8_0_kleidiai`, `tyle.pack_q6_K_kleidiai`) with llama.cpp's per-row
  int8 requantization (`requantize_q8_0_per_channel`, `requantize_q6_K_per_channel`) and a Q6_K dequantizer
  (`tyle.dequantize_q6_K`). Recipes: `dotprod`, `i8mm`, `sve` and `sme`.
- KleidiAI Q4_K packing for SME2 (`tyle.pack_q4_K_kleidiai`).
- Tensor builders and views for every KleidiAI layout. Each tensor stores the KleidiAI version, pack function
  and recipe; SME tensors also store the vector length. Views reject a tensor packed for another KleidiAI
  version or vector length.
- Byte-exact verification tools against the original code: `tools/verify_llamacpp.py` (AMX `pack_B`),
  `tools/verify_llamacpp_repack.py` (Q4_0 interleave), `tools/verify_kleidiai.py` (Q4_0, including SME2),
  `tools/verify_kleidiai_q8.py` (Q8_0 and Q6_K requantization and packing) and `tools/verify_kleidiai_q4_k.py`
  (Q4_K).
- `tools/run_kleidiai_kernels.py`, which runs KleidiAI v1.32.0's SME2 GEMV kernels for Q4_0, Q8_0, Q6_K and Q4_K
  on TYLE-packed weights and compares `y = W x` with an exact model of each kernel. It needs an SME2 CPU such as
  Apple M4.
- Reference sources from llama.cpp commit `56354d96` (`repack_ref.*`, `kleidiai_llamacpp_ref.cpp`,
  `kleidiai_kernels_llamacpp_ref.cpp`, `ggml_quants_ref.c`) and unchanged KleidiAI v1.32.0 pack routines in
  `tyle/src/kleidiai_ref/`.
- Layout descriptors (`layout.unit`, `layout.unit_bytes`, `layout.fields`) on every AMX, Q4_0 interleave and
  KleidiAI tensor, recording where each field sits inside a packed unit, with `tyle.check_layout`,
  `tyle.layout_fields` and `tyle.field_view`.
- `tools/check_zero_repack.py`, which shows on Apple M4 that SME2 kernels use TYLE weights straight from a
  read-only, clean file mapping, and measures the memory and load time of llama.cpp-style runtime repacking for
  comparison.
- `tyle.Prefetcher`, a background thread that keeps read-ahead a window of steps ahead of the consumer in
  `exec_order_index` order, using macOS `F_RDADVISE` by default (`method="willneed"` for `MADV_WILLNEED`), and
  `tyle.exec_order_steps`, `tyle.evict_page_cache` and `tyle.resident_fraction`.
- `TyleFile.mapping` and `TyleFile.path`, set by `tyle.load`.
- `tools/bench_prefetch.py`, which measures cold first-token time with and without prefetch on Apple M4.
- `tools/check_shared_mapping.py`, which shows on Apple M4 that 1, 2 and 4 concurrent processes on one TYLE file
  share a single copy of the weights, and measures the per-process copies of llama.cpp-style runtime repacking.
- `release_behind` option for `tyle.Prefetcher`, which drops finished steps from memory with
  `msync(MS_INVALIDATE)` (`tyle.prefetch.release_range`), for models larger than RAM.
- `tools/bench_larger_than_ram.py`, which runs a model of at least 1.5x RAM on Apple M4 and reports tok/s against
  the disk bound, read amplification, resident fraction and swap growth.
- Test suite in `tests/` (standard library `unittest`, 232 tests) and `tools/mutation_check.py`, which applies
  small bugs to a scratch copy and reports any the tests miss.
- `tyle-phase2-requirements.md` with technique requirements and acceptance tests for items A1 to D32.

### Changed

- `tyle.write` streams tensor payloads to disk one at a time from zero-copy views instead of building all of them
  in memory first, so it can write models larger than RAM.
- `tools/verify_llamacpp.py` checks that `mmq_ref.cpp` and `ggml_common_ref.h` have the git blob hashes of
  llama.cpp commit `56354d96` before it runs.
- README documents the repack path order (AMX, aarch64 Q4_0, KleidiAI, RISC-V) and the status of each path.

### Fixed

- The reader gave a tensor the extras of every tensor whose name it prefixes, so a LUT weight `w` also received
  the keys of `w.scales`. Each `tensor.<name>.<key>` entry now goes to the tensor with the longest matching name.

## [0.2.0] - 2026-11-19

### Added

- AMX q8_0 weight packing (spec §4.4): `tyle.quantize_q8_0`, `pack_amx_q8_0`, `make_amx_q8_0_tensor` and
  `amx_q8_0_view`.
- Native C++ AMX packer `tyle._amxpack` (`tyle/src/tyle_pack.cpp`), a port of llama.cpp `mmq.cpp`, for `q4_0`,
  `q4_1`, `q8_0`, `q4_K`, `q5_K`, `q6_K` and `iq4_xs`: `tyle.pack_amx`, `make_amx_tensor`, `amx_view` and
  `amx_quants`.
- llama.cpp reference files `mmq_ref.cpp` and `ggml_common_ref.h` in `tyle/src/`.

### Changed

- Dependency versions are pinned in `requirements.txt`, which also lists the build and publish tools.
- Installing from source needs a C++ compiler.

## [0.1.0] - 2026-11-19

### Added

- TYLE container (spec v0.2 draft): 64-byte header, KV metadata, tensor directory, optional schedule hints and
  NUMA shard map, and page-aligned tensor data ordered by `exec_order_index` when `FLAG_EXEC_ORDER` is set.
- Reader returning zero-copy `numpy` views over an `mmap`, and writer (`tyle.load`, `tyle.write`).
- LUT packing (spec §4.3), a port of T-MAC `preprocess_weights`: `tyle.pack_lut_weights`, `make_lut_tensors`,
  `lut_view` and `lut_params`.
