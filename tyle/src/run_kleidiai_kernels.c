// Kernel harness: runs real KleidiAI SME2 micro-kernels on weights that TYLE packed, and exposes them to Python.
//
// Unlike the verify_* harnesses, which compare packed bytes, this one executes the matmul. The kernels and LHS
// packers are compiled from the unchanged KleidiAI v1.32.0 source archive (tools/run_kleidiai_kernels.py
// downloads it and checks the MD5 that llama.cpp pins). This file only wires them together the way llama.cpp's
// ggml-cpu/kleidiai backend does for a single-row matmul (GEMV, m = 1).
//
// Needs a CPU with SME2 at run time. Build and run: python tools/run_kleidiai_kernels.py

#include <float.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "kai/kai_common.h"
#include "kai/ukernels/matmul/kai_matmul.h"
#include "kai/ukernels/matmul/kai_matmul_pack_lhs.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi8cxp/kai_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4vlx4_1x4vl_sme2_dot.h"
#include "kai/ukernels/matmul/matmul_clamp_f32_qsi8d32p_qsi4c32p/kai_matmul_clamp_f32_qsi8d32p1x4_qsi4c32p4vlx4_1x4vl_sme2_sdot.h"
#include "kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.h"
#include "kai/ukernels/matmul/pack/kai_lhs_quant_pack_qsi8d32p_f32_neon.h"

// kai_common.h declares this only when SVE2 is enabled, and this file is compiled without SVE (see
// KERNEL_FLAGS in tools/run_kleidiai_kernels.py). It is implemented in kai_common_sme_asm.S with RDSVL.
uint64_t kai_get_sme_vector_length_u8(void);

// Streaming vector length in bytes. Needs SME.
uint64_t tyle_svl_bytes(void) { return kai_get_sme_vector_length_u8(); }

// Q4_0, SME2 GEMV: kai_matmul_clamp_f32_qsi8d32p1x4_qsi4c32p4vlx4_1x4vl_sme2_sdot, with the activation packed by
// kai_lhs_quant_pack_qsi8d32p_f32_neon (llama.cpp's gemv_lhs_info for this kernel). rhs_packed is the output of
// kai_run_rhs_pack_nxk_qsi4c32ps1s0scalef16_qsu4c32s16s0_neon, or tyle.pack_q4_0_kleidiai_sme2.
// Returns 0, or -1 if the activation buffer could not be allocated.
int tyle_gemv_q4_0_sme2(const void * rhs_packed, size_t n, size_t k, const float * x, float * y) {
    const size_t bl = 32;
    const size_t mr = kai_get_mr_matmul_clamp_f32_qsi8d32p1x4_qsi4c32p4vlx4_1x4vl_sme2_sdot();
    const size_t kr = kai_get_kr_matmul_clamp_f32_qsi8d32p1x4_qsi4c32p4vlx4_1x4vl_sme2_sdot();
    const size_t sr = kai_get_sr_matmul_clamp_f32_qsi8d32p1x4_qsi4c32p4vlx4_1x4vl_sme2_sdot();
    const size_t lhs_size = kai_get_lhs_packed_size_lhs_quant_pack_qsi8d32p_f32_neon(1, k, bl, mr, kr, sr);
    void * lhs_packed = malloc(lhs_size);
    if (lhs_packed == NULL) {
        return -1;
    }
    kai_run_lhs_quant_pack_qsi8d32p_f32_neon(1, k, bl, mr, kr, sr, 0, x, k * sizeof(float), lhs_packed);
    kai_run_matmul_clamp_f32_qsi8d32p1x4_qsi4c32p4vlx4_1x4vl_sme2_sdot(
        1, n, k, bl, lhs_packed, rhs_packed, y, n * sizeof(float), sizeof(float), -FLT_MAX, FLT_MAX);
    free(lhs_packed);
    return 0;
}

// nr of that kernel, which must equal the nr the weights were packed with.
size_t tyle_gemv_q4_0_sme2_nr(void) { return kai_get_nr_matmul_clamp_f32_qsi8d32p1x4_qsi4c32p4vlx4_1x4vl_sme2_sdot(); }

// Q8_0 and Q6_K (int8 per row), SME2 GEMV: kai_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4vlx4_1x4vl_sme2_dot, with the
// activation packed by kai_lhs_quant_pack_qai8dxp_f32 (llama.cpp's gemv_lhs_info for this kernel). rhs_packed is
// the output of kai_run_rhs_pack_nxk_qsi8cxp_qsi8cx_neon, or tyle.pack_q8_0_kleidiai / pack_q6_K_kleidiai with
// recipe "sme".
int tyle_gemv_q8_sme2(const void * rhs_packed, size_t n, size_t k, const float * x, float * y) {
    const size_t mr = kai_get_mr_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4vlx4_1x4vl_sme2_dot();
    const size_t kr = kai_get_kr_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4vlx4_1x4vl_sme2_dot();
    const size_t sr = kai_get_sr_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4vlx4_1x4vl_sme2_dot();
    const size_t lhs_size = kai_get_lhs_packed_size_lhs_quant_pack_qai8dxp_f32(1, k, mr, kr, sr);
    void * lhs_packed = malloc(lhs_size);
    if (lhs_packed == NULL) {
        return -1;
    }
    kai_run_lhs_quant_pack_qai8dxp_f32(1, k, mr, kr, sr, 0, x, k * sizeof(float), lhs_packed);
    kai_run_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4vlx4_1x4vl_sme2_dot(
        1, n, k, lhs_packed, rhs_packed, y, n * sizeof(float), sizeof(float), -FLT_MAX, FLT_MAX);
    free(lhs_packed);
    return 0;
}

size_t tyle_gemv_q8_sme2_nr(void) { return kai_get_nr_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4vlx4_1x4vl_sme2_dot(); }
size_t tyle_gemv_q8_sme2_kr(void) { return kai_get_kr_matmul_clamp_f32_qai8dxp1x4_qsi8cxp4vlx4_1x4vl_sme2_dot(); }

// Q4_K, SME2 GEMV: kai_matmul_clamp_f32_qsi8d32p1x4_qai4c32p16vsx4s1s0sf16_1x16vs_sme2_dot through the uker API,
// with the activation packed by kai_matmul_pack_lhs_mxk_qsi8d32p1x4sf16_f32_neon, as llama.cpp's q4_k_gemv_adapter
// and q4_k_lhs_pack do (bl = 32). rhs_packed is llama.cpp's q4_k_rhs_pack output, or tyle.pack_q4_K_kleidiai.
int tyle_gemv_q4_k_sme2(const void * rhs_packed, size_t n, size_t k, const float * x, float * y) {
    const struct kai_matmul_pack_lhs_uker_api lhs_api = kai_matmul_pack_lhs_mxk_qsi8d32p1x4sf16_f32_neon();
    const struct kai_matmul_pack_lhs_uker_config lhs_config = {0};
    const struct kai_matmul_pack_lhs_uker_lhs_packed_dim_args lhs_shape = {1, k};
    const struct kai_matmul_pack_lhs_uker_lhs_packed_stride_args lhs_packed_stride =
        lhs_api.get_lhs_packed_stride(&lhs_config, &lhs_shape);
    void * lhs_packed = malloc(lhs_api.get_lhs_packed_size(&lhs_config, &lhs_shape, &lhs_packed_stride));
    if (lhs_packed == NULL) {
        return -1;
    }
    struct kai_matmul_pack_lhs_uker_args lhs_args = {0};
    lhs_args.shape.m = 1;
    lhs_args.shape.k = k;
    lhs_args.operand.lhs.ptr = x;
    lhs_args.operand.lhs.stride.m = k * sizeof(float);
    lhs_args.operand.lhs_packed.ptr = lhs_packed;
    lhs_args.operand.lhs_packed.stride = lhs_packed_stride;
    lhs_api.run(&lhs_config, &lhs_args);

    const struct kai_matmul_uker_api api = kai_matmul_clamp_f32_qsi8d32p1x4_qai4c32p16vsx4s1s0sf16_1x16vs_sme2_dot();
    struct kai_matmul_uker_config config = {0};
    config.format.bl = 32;
    const struct kai_matmul_uker_lhs_dim_args lhs_dim = {1, k};
    const struct kai_matmul_uker_rhs_dim_args rhs_dim = {n, k};
    struct kai_matmul_uker_args args = {0};
    args.flags = 0;
    args.shape.m = 1;
    args.shape.n = n;
    args.shape.k = k;
    args.operand.lhs.ptr = lhs_packed;
    args.operand.lhs.stride = api.get_lhs_stride(&config, &lhs_dim);
    args.operand.rhs.ptr = rhs_packed;
    args.operand.rhs.stride = api.get_rhs_stride(&config, &rhs_dim);
    args.operand.dst.ptr = y;
    args.operand.dst.stride.m = n * sizeof(float);
    api.run(&config, &args);
    free(lhs_packed);
    return 0;
}

size_t tyle_gemv_q4_k_sme2_nr(void) {
    const struct kai_matmul_uker_api api = kai_matmul_clamp_f32_qsi8d32p1x4_qai4c32p16vsx4s1s0sf16_1x16vs_sme2_dot();
    struct kai_matmul_uker_config config = {0};
    config.format.bl = 32;
    return api.get_step(&config).n;
}
