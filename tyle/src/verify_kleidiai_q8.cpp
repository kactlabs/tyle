// Verification harness: runs llama.cpp's own Q8_0 requantization for KleidiAI and exposes it to Python.
//
// The loop that turns ggml block_q8_0 rows into per-row int8 data and scales is NOT retyped here.
// tools/verify_kleidiai_q8.py cuts it out of kleidiai_llamacpp_ref.cpp (llama.cpp's
// ggml-cpu/kleidiai/kleidiai.cpp, `repack`) verbatim into build/llamacpp_kleidiai_q8_extract.inc,
// and this file includes that.
//
// For Q6_K the fragment calls ggml's dequantize_row_q6_K, which tools/verify_kleidiai_q8.py also cuts out of
// ggml_quants_ref.c (llama.cpp ggml/src/ggml-quants.c) verbatim.
//
// Only thin stand-ins are written by hand: the variables the fragment expects around it, a minimal
// ggml_tensor and ggml_type, and an fp16 to fp32 conversion.
//
// Build and run: python tools/verify_kleidiai_q8.py
// Not part of the wheel: setuptools only builds tyle_pack.cpp.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define GGML_COMMON_DECL_C
#include "ggml_common_ref.h"

// IEEE half to float, all values including subnormals, infinities and NaN
static float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {  // subnormal: normalize
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}
#define GGML_FP16_TO_FP32(x) fp16_to_fp32(x)

// minimal stand-ins for ggml.h
enum ggml_type { GGML_TYPE_Q8_0, GGML_TYPE_Q6_K };
struct ggml_tensor {
    ggml_type type;
    size_t    nb[4];
};
#define GGML_RESTRICT __restrict__
#include <cassert>
#include "ggml_quants_dequantize_q6_K_extract.inc"  // ggml-quants.c dequantize_row_q6_K, verbatim

namespace {

// llama.cpp's requantization for one tensor of `type` whose rows are `row_stride` bytes apart.
// qdata_out holds N*K int8, scales_out N floats.
int requantize(ggml_type type, size_t row_stride, const uint8_t * blocks, int N, int K, int8_t * qdata_out,
               float * scales_out) {
    ggml_tensor tensor_storage = {};
    tensor_storage.type  = type;
    tensor_storage.nb[1] = row_stride;
    ggml_tensor * tensor = &tensor_storage;

    const size_t n    = static_cast<size_t>(N);
    const size_t k    = static_cast<size_t>(K);
    const void * data = blocks;
    const bool   want_q8    = true;
    const int    slot_total = 1;

    std::vector<int8_t> qdata;
    std::vector<float>  scales;
    std::vector<float>  row_f32;

#include "llamacpp_kleidiai_q8_extract.inc"

    std::memcpy(qdata_out, qdata.data(), qdata.size());
    std::memcpy(scales_out, scales.data(), scales.size() * sizeof(float));
    return 0;
}

}  // namespace

extern "C" {

// Requantizes N rows x K columns of raw block_q8_0 with llama.cpp's code.
int ref_requantize_q8_0(const uint8_t * blocks, int N, int K, int8_t * qdata_out, float * scales_out) {
    return requantize(GGML_TYPE_Q8_0, static_cast<size_t>(K / QK8_0) * sizeof(block_q8_0), blocks, N, K, qdata_out,
                      scales_out);
}

// Requantizes N rows x K columns of raw block_q6_K with llama.cpp's code (dequantize_row_q6_K, then the same step).
int ref_requantize_q6_K(const uint8_t * blocks, int N, int K, int8_t * qdata_out, float * scales_out) {
    return requantize(GGML_TYPE_Q6_K, static_cast<size_t>(K / QK_K) * sizeof(block_q6_K), blocks, N, K, qdata_out,
                      scales_out);
}

// Dequantizes N rows x K columns of raw block_q6_K with ggml's dequantize_row_q6_K. out holds N*K floats.
void ref_dequantize_q6_K(const uint8_t * blocks, int N, int K, float * out) {
    const size_t row_bytes = static_cast<size_t>(K / QK_K) * sizeof(block_q6_K);
    for (int row = 0; row < N; ++row) {
        dequantize_row_q6_K(reinterpret_cast<const block_q6_K *>(blocks + row * row_bytes), out + static_cast<size_t>(row) * K, K);
    }
}

}  // extern "C"
