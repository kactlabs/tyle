// Verification harness: runs llama.cpp's own Q4_0 online-repack code and exposes it to Python.
//
// make_block_q4_0x4, make_block_q4_0x8, repack_q4_0_to_q4_0_4_bl, repack_q4_0_to_q4_0_8_bl and the
// `block<K, N>` struct are NOT retyped here. tools/verify_llamacpp_repack.py cuts them out of
// repack_ref.cpp / repack_ref.h verbatim into build/llamacpp_repack_extract.inc, and this file
// includes that. The code is plain scalar C++, so it builds and runs natively on any CPU.
//
// Only the thin stand-ins below are written by hand: a minimal ggml_tensor, the GGML_* macros the
// extracted code uses, and QK_0<K>() for K == 4.
//
// Build and run: python tools/verify_llamacpp_repack.py
// Not part of the wheel: setuptools only builds tyle_pack.cpp.

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define GGML_COMMON_DECL_C
#include "ggml_common_ref.h"

#define GGML_RESTRICT __restrict__
#define GGML_UNUSED(x) (void) (x)
#define GGML_ASSERT(x)                                                         \
    do {                                                                       \
        if (!(x)) {                                                            \
            std::fprintf(stderr, "GGML_ASSERT failed: %s (%s:%d)\n", #x, __FILE__, __LINE__); \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

// minimal stand-in for ggml/include/ggml.h
enum ggml_type { GGML_TYPE_Q4_0 = 2 };
struct ggml_tensor {
    ggml_type type;
    int64_t   ne[4];
    void *    data;
};
static int64_t ggml_nrows(const ggml_tensor * t) { return t->ne[1] * t->ne[2] * t->ne[3]; }

// from repack.h: QK_0<K>() restricted to the K this harness needs
template <int K> constexpr int QK_0() {
    static_assert(K == 4, "harness only covers Q4_0");
    return QK4_0;
}

namespace {
#include "llamacpp_repack_extract.inc"
}  // namespace

extern "C" {

// Repacks N rows x K columns of raw block_q4_0 with llama.cpp's code. `out` must hold the same
// number of bytes as the input. Returns llama.cpp's return code (0 = ok, -1 = shape rejected),
// or -2 for an unsupported (rows, interleave) pair.
int ref_repack_q4_0(int rows, int interleave, const uint8_t * blocks, int N, int K, uint8_t * out) {
    ggml_tensor t;
    t.type = GGML_TYPE_Q4_0;
    t.ne[0] = K;
    t.ne[1] = N;
    t.ne[2] = 1;
    t.ne[3] = 1;
    t.data = out;
    const size_t data_size = static_cast<size_t>(N) * (K / QK4_0) * sizeof(block_q4_0);
    if (rows == 4 && (interleave == 4 || interleave == 8)) {
        return repack_q4_0_to_q4_0_4_bl(&t, interleave, blocks, data_size);
    }
    if (rows == 8 && interleave == 8) {
        return repack_q4_0_to_q4_0_8_bl(&t, interleave, blocks, data_size);
    }
    return -2;
}

}  // extern "C"
