// Verification harness: runs llama.cpp's own Q4_K RHS packing call into KleidiAI and exposes it to Python.
//
// q4_k_rhs_pack_config, q4_k_rhs_get_packed_size and q4_k_rhs_pack are NOT retyped here.
// tools/verify_kleidiai_q4_k.py cuts them out of kleidiai_kernels_llamacpp_ref.cpp (llama.cpp's
// ggml-cpu/kleidiai/kernels.cpp) verbatim into build/llamacpp_kleidiai_q4_k_extract.inc, and this file
// includes that. They call KleidiAI's kai_matmul_pack_rhs_nxk_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme,
// which is compiled separately from the unchanged KleidiAI source.
//
// That pack routine is plain C with NEON intrinsics, but it asks for the CPU's streaming vector length through
// kai_get_sme_vector_length_u8(), which KleidiAI implements in assembly. This harness defines that function
// itself so the tests can pick any vector length from 128 to 2048 bits on any AArch64 machine.
//
// Only thin stand-ins are written by hand: GGML_ASSERT, the Q4_K block length constant, and the vector length hook.
//
// Build and run: python tools/verify_kleidiai_q4_k.py
// Not part of the wheel: setuptools only builds tyle_pack.cpp.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "kai/kai_common.h"
#include "kai/ukernels/matmul/kai_matmul_pack_rhs.h"

#define GGML_ASSERT(x)                                                                          \
    do {                                                                                        \
        if (!(x)) {                                                                             \
            std::fprintf(stderr, "GGML_ASSERT failed: %s (%s:%d)\n", #x, __FILE__, __LINE__);   \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

static constexpr size_t KLEIDIAI_Q4_K_BLOCK_LENGTH = 256 / 8;  // QK_K / 8, as in kernels.cpp

static uint64_t g_svl_bytes = 64;

extern "C" uint64_t kai_get_sme_vector_length_u8(void) { return g_svl_bytes; }

#include "llamacpp_kleidiai_q4_k_extract.inc"

extern "C" {

// Streaming vector length in bytes (SVL bits / 8) that KleidiAI should see.
void ref_set_svl_bytes(uint64_t svl_bytes) { g_svl_bytes = svl_bytes; }

// Rows per panel: the pack API's n step, which llama.cpp passes as nr.
size_t ref_q4_k_nr(void) {
    const struct kai_matmul_pack_rhs_uker_api api =
        kai_matmul_pack_rhs_nxk_qai4c32p16vsx4s1s0sf16_qai4c32k256sf16s32s0_sme();
    const struct kai_matmul_pack_rhs_uker_config config = q4_k_rhs_pack_config();
    return api.get_step(&config).n;
}

size_t ref_q4_k_packed_size(size_t n, size_t k, size_t nr) {
    return q4_k_rhs_get_packed_size(n, k, nr, 0, KLEIDIAI_Q4_K_BLOCK_LENGTH);
}

// Packs N rows of raw block_q4_K (row stride rhs_stride bytes) the way llama.cpp's repack does.
void ref_q4_k_pack(size_t n, size_t k, size_t nr, size_t rhs_stride, const void * rhs, void * rhs_packed) {
    q4_k_rhs_pack(1, n, k, nr, 0, 0, KLEIDIAI_Q4_K_BLOCK_LENGTH, rhs_stride, rhs, nullptr, nullptr, rhs_packed, 0, nullptr);
}

}  // extern "C"
