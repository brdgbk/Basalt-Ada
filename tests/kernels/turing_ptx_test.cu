// tests/kernels/turing_ptx_test.cu - the sm_75 templates of BASALT_TURING_PTX against a CPU reference, one instruction
// form at a time, each run by one warp with its fragments laid out as the PTX ISA gives them:
//   mma m16n8k16 f16 (f32 and f16 accumulators), m16n8k16 bf16, m16n8k8 tf32, m16n8k32 e4m3,
//   mma m16n8k16 / m16n8k32 s8 and m16n8k32 u8 x s8,
//   cvt.rn.f16x2.e4m3x2 over every code (NaN as 0x7FFF), cvt.rn.bf16x2.f32, cvt.rna.tf32.f32, max.f16x2,
//   cp.async of 4, 8 and 16 bytes with a full, a zero and a partial src-size.
// On sm_80 and newer the same asm statements run the native instructions, so one test checks both.  Integer products
// and the e4m3 one are exact; f16 / bf16 products are checked against an FP32-accumulation bound; tf32 inputs round to
// f16 on sm_75 (10 mantissa bits, as tf32), so its bound is f16's.  Exit 77 without a GPU.
#include "basalt/kernels/turing_ptx.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

#define CK(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            std::printf("FAIL %s: %s\n", #x, cudaGetErrorString(e_));                          \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

// ---- host number formats ----
float h2f(uint16_t h) {
    __half x;
    std::memcpy(&x, &h, 2);
    return __half2float(x);
}
uint16_t f2h(float f) {
    const __half x = __float2half_rn(f);
    uint16_t h;
    std::memcpy(&h, &x, 2);
    return h;
}
float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f2bf_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float e4m3f(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
    return s ? -v : v;
}
uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// ---- device kernels: one warp, fragments per the PTX ISA (g = lane / 4, t = lane % 4) ----
__device__ uint32_t pack16(uint16_t lo, uint16_t hi) { return (uint32_t) lo | ((uint32_t) hi << 16); }
__device__ uint32_t pack8(const uint8_t* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t) p[3] << 24); }

// A 16 x 16 row-major 16-bit, B 16 x 8 (k, n) stored [n][k], C/D 16 x 8 f32 row-major
__global__ void k_mma_16816(const uint16_t* A, const uint16_t* B, const float* C, float* D, int bf16) {
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    uint32_t a[4], b[2];
    float c[4], d[4];
    a[0] = pack16(A[g * 16 + 2 * t], A[g * 16 + 2 * t + 1]);
    a[1] = pack16(A[(g + 8) * 16 + 2 * t], A[(g + 8) * 16 + 2 * t + 1]);
    a[2] = pack16(A[g * 16 + 2 * t + 8], A[g * 16 + 2 * t + 9]);
    a[3] = pack16(A[(g + 8) * 16 + 2 * t + 8], A[(g + 8) * 16 + 2 * t + 9]);
    b[0] = pack16(B[g * 16 + 2 * t], B[g * 16 + 2 * t + 1]);
    b[1] = pack16(B[g * 16 + 2 * t + 8], B[g * 16 + 2 * t + 9]);
    c[0] = C[g * 8 + 2 * t]; c[1] = C[g * 8 + 2 * t + 1]; c[2] = C[(g + 8) * 8 + 2 * t]; c[3] = C[(g + 8) * 8 + 2 * t + 1];
    if (bf16) {
        asm volatile(BASALT_TURING_PTX("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%10,%11,%12,%13};",
            "{ .reg .b32 t75_0; .reg .b32 t75_1, t75_2; .reg .f32 t75_3, t75_4; .reg .b16 t75_5, t75_6;\n"
            "shl.b32 t75_1, %4, 16; and.b32 t75_2, %4, 0xFFFF0000; mov.b32 t75_3, t75_1;\n"
            "min.f32 t75_3, t75_3, 0f477FE000; max.f32 t75_3, t75_3, 0fC77FE000; mov.b32 t75_4, t75_2;\n"
            "min.f32 t75_4, t75_4, 0f477FE000; max.f32 t75_4, t75_4, 0fC77FE000; cvt.rn.f16.f32 t75_5, t75_3;\n"
            "cvt.rn.f16.f32 t75_6, t75_4; mov.b32 t75_0, {t75_5, t75_6}; .reg .b32 t75_7; .reg .b32 t75_8, t75_9;\n"
            ".reg .f32 t75_10, t75_11; .reg .b16 t75_12, t75_13; shl.b32 t75_8, %5, 16;\n"
            "and.b32 t75_9, %5, 0xFFFF0000; mov.b32 t75_10, t75_8; min.f32 t75_10, t75_10, 0f477FE000;\n"
            "max.f32 t75_10, t75_10, 0fC77FE000; mov.b32 t75_11, t75_9; min.f32 t75_11, t75_11, 0f477FE000;\n"
            "max.f32 t75_11, t75_11, 0fC77FE000; cvt.rn.f16.f32 t75_12, t75_10; cvt.rn.f16.f32 t75_13, t75_11;\n"
            "mov.b32 t75_7, {t75_12, t75_13}; .reg .b32 t75_14; .reg .b32 t75_15, t75_16; .reg .f32 t75_17, t75_18;\n"
            ".reg .b16 t75_19, t75_20; shl.b32 t75_15, %6, 16; and.b32 t75_16, %6, 0xFFFF0000;\n"
            "mov.b32 t75_17, t75_15; min.f32 t75_17, t75_17, 0f477FE000; max.f32 t75_17, t75_17, 0fC77FE000;\n"
            "mov.b32 t75_18, t75_16; min.f32 t75_18, t75_18, 0f477FE000; max.f32 t75_18, t75_18, 0fC77FE000;\n"
            "cvt.rn.f16.f32 t75_19, t75_17; cvt.rn.f16.f32 t75_20, t75_18; mov.b32 t75_14, {t75_19, t75_20};\n"
            ".reg .b32 t75_21; .reg .b32 t75_22, t75_23; .reg .f32 t75_24, t75_25; .reg .b16 t75_26, t75_27;\n"
            "shl.b32 t75_22, %7, 16; and.b32 t75_23, %7, 0xFFFF0000; mov.b32 t75_24, t75_22;\n"
            "min.f32 t75_24, t75_24, 0f477FE000; max.f32 t75_24, t75_24, 0fC77FE000; mov.b32 t75_25, t75_23;\n"
            "min.f32 t75_25, t75_25, 0f477FE000; max.f32 t75_25, t75_25, 0fC77FE000; cvt.rn.f16.f32 t75_26, t75_24;\n"
            "cvt.rn.f16.f32 t75_27, t75_25; mov.b32 t75_21, {t75_26, t75_27}; .reg .b32 t75_28;\n"
            ".reg .b32 t75_29, t75_30; .reg .f32 t75_31, t75_32; .reg .b16 t75_33, t75_34; shl.b32 t75_29, %8, 16;\n"
            "and.b32 t75_30, %8, 0xFFFF0000; mov.b32 t75_31, t75_29; min.f32 t75_31, t75_31, 0f477FE000;\n"
            "max.f32 t75_31, t75_31, 0fC77FE000; mov.b32 t75_32, t75_30; min.f32 t75_32, t75_32, 0f477FE000;\n"
            "max.f32 t75_32, t75_32, 0fC77FE000; cvt.rn.f16.f32 t75_33, t75_31; cvt.rn.f16.f32 t75_34, t75_32;\n"
            "mov.b32 t75_28, {t75_33, t75_34}; .reg .b32 t75_35; .reg .b32 t75_36, t75_37; .reg .f32 t75_38, t75_39;\n"
            ".reg .b16 t75_40, t75_41; shl.b32 t75_36, %9, 16; and.b32 t75_37, %9, 0xFFFF0000;\n"
            "mov.b32 t75_38, t75_36; min.f32 t75_38, t75_38, 0f477FE000; max.f32 t75_38, t75_38, 0fC77FE000;\n"
            "mov.b32 t75_39, t75_37; min.f32 t75_39, t75_39, 0f477FE000; max.f32 t75_39, t75_39, 0fC77FE000;\n"
            "cvt.rn.f16.f32 t75_40, t75_38; cvt.rn.f16.f32 t75_41, t75_39; mov.b32 t75_35, {t75_40, t75_41};\n"
            ".reg .f32 t75_42, t75_43, t75_44, t75_45;\n"
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {t75_42, t75_43, t75_44, t75_45}, {t75_0, t75_7}, {t75_28}, {%10, %11, %12, %13};\n"
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {t75_14, t75_21}, {t75_35}, {t75_42, t75_43, t75_44, t75_45};\n"
            "}")
                     : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                       "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    } else {
        asm volatile(BASALT_TURING_PTX("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%10,%11,%12,%13};",
            "{ .reg .f32 t75_0, t75_1, t75_2, t75_3;\n"
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {t75_0, t75_1, t75_2, t75_3}, {%4, %5}, {%8}, {%10, %11, %12, %13};\n"
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%6, %7}, {%9}, {t75_0, t75_1, t75_2, t75_3};\n"
            "}")
                     : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                       "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    }
    D[g * 8 + 2 * t] = d[0]; D[g * 8 + 2 * t + 1] = d[1]; D[(g + 8) * 8 + 2 * t] = d[2]; D[(g + 8) * 8 + 2 * t + 1] = d[3];
}

// the f16-accumulator form; C/D 16 x 8 f16
__global__ void k_mma_16816_h(const uint16_t* A, const uint16_t* B, const uint16_t* C, uint16_t* D) {
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    uint32_t a[4], b[2], c[2], d[2];
    a[0] = pack16(A[g * 16 + 2 * t], A[g * 16 + 2 * t + 1]);
    a[1] = pack16(A[(g + 8) * 16 + 2 * t], A[(g + 8) * 16 + 2 * t + 1]);
    a[2] = pack16(A[g * 16 + 2 * t + 8], A[g * 16 + 2 * t + 9]);
    a[3] = pack16(A[(g + 8) * 16 + 2 * t + 8], A[(g + 8) * 16 + 2 * t + 9]);
    b[0] = pack16(B[g * 16 + 2 * t], B[g * 16 + 2 * t + 1]);
    b[1] = pack16(B[g * 16 + 2 * t + 8], B[g * 16 + 2 * t + 9]);
    c[0] = pack16(C[g * 8 + 2 * t], C[g * 8 + 2 * t + 1]);
    c[1] = pack16(C[(g + 8) * 8 + 2 * t], C[(g + 8) * 8 + 2 * t + 1]);
    asm volatile(BASALT_TURING_PTX("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};",
        "{ .reg .b32 t75_0, t75_1;\n"
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {t75_0, t75_1}, {%2, %3}, {%6}, {%8, %9};\n"
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0, %1}, {%4, %5}, {%7}, {t75_0, t75_1}; }")
                 : "=r"(d[0]), "=r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(c[0]), "r"(c[1]));
    D[g * 8 + 2 * t] = (uint16_t) d[0]; D[g * 8 + 2 * t + 1] = (uint16_t) (d[0] >> 16);
    D[(g + 8) * 8 + 2 * t] = (uint16_t) d[1]; D[(g + 8) * 8 + 2 * t + 1] = (uint16_t) (d[1] >> 16);
}

// A 16 x 8 f32 (tf32 bits) row-major, B 8 x 8 stored [n][k], C/D 16 x 8 f32
__global__ void k_mma_tf32(const float* A, const float* B, const float* C, float* D) {
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    uint32_t a[4], b[2];
    float c[4], d[4];
    a[0] = __float_as_uint(A[g * 8 + t]); a[1] = __float_as_uint(A[(g + 8) * 8 + t]);
    a[2] = __float_as_uint(A[g * 8 + t + 4]); a[3] = __float_as_uint(A[(g + 8) * 8 + t + 4]);
    b[0] = __float_as_uint(B[g * 8 + t]); b[1] = __float_as_uint(B[g * 8 + t + 4]);
    c[0] = C[g * 8 + 2 * t]; c[1] = C[g * 8 + 2 * t + 1]; c[2] = C[(g + 8) * 8 + 2 * t]; c[3] = C[(g + 8) * 8 + 2 * t + 1];
    asm volatile(BASALT_TURING_PTX("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%10,%11,%12,%13};",
        "{ .reg .b32 t75_0; .reg .f32 t75_1, t75_2; .reg .b16 t75_3, t75_4; mov.b32 t75_1, %4;\n"
        "min.f32 t75_1, t75_1, 0f477FE000; max.f32 t75_1, t75_1, 0fC77FE000; mov.b32 t75_2, %6;\n"
        "min.f32 t75_2, t75_2, 0f477FE000; max.f32 t75_2, t75_2, 0fC77FE000; cvt.rn.f16.f32 t75_3, t75_1;\n"
        "cvt.rn.f16.f32 t75_4, t75_2; mov.b32 t75_0, {t75_3, t75_4}; .reg .b32 t75_5; .reg .f32 t75_6, t75_7;\n"
        ".reg .b16 t75_8, t75_9; mov.b32 t75_6, %5; min.f32 t75_6, t75_6, 0f477FE000;\n"
        "max.f32 t75_6, t75_6, 0fC77FE000; mov.b32 t75_7, %7; min.f32 t75_7, t75_7, 0f477FE000;\n"
        "max.f32 t75_7, t75_7, 0fC77FE000; cvt.rn.f16.f32 t75_8, t75_6; cvt.rn.f16.f32 t75_9, t75_7;\n"
        "mov.b32 t75_5, {t75_8, t75_9}; .reg .b32 t75_10; .reg .f32 t75_11, t75_12; .reg .b16 t75_13, t75_14;\n"
        "mov.b32 t75_11, %8; min.f32 t75_11, t75_11, 0f477FE000; max.f32 t75_11, t75_11, 0fC77FE000;\n"
        "mov.b32 t75_12, %9; min.f32 t75_12, t75_12, 0f477FE000; max.f32 t75_12, t75_12, 0fC77FE000;\n"
        "cvt.rn.f16.f32 t75_13, t75_11; cvt.rn.f16.f32 t75_14, t75_12; mov.b32 t75_10, {t75_13, t75_14};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {t75_0, t75_5}, {t75_10}, {%10, %11, %12, %13};\n"
        "}")
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                   "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    D[g * 8 + 2 * t] = d[0]; D[g * 8 + 2 * t + 1] = d[1]; D[(g + 8) * 8 + 2 * t] = d[2]; D[(g + 8) * 8 + 2 * t + 1] = d[3];
}

// A 16 x 32 bytes row-major, B 32 x 8 stored [n][k]; kind 0: e4m3 (f32 C/D), 1: s8 x s8, 2: u8 x s8 (s32 C/D)
__global__ void k_mma_k32(const uint8_t* A, const uint8_t* B, const float* Cf, float* Df, const int* Ci, int* Di, int kind) {
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    uint32_t a[4], b[2];
    a[0] = pack8(A + g * 32 + 4 * t); a[1] = pack8(A + (g + 8) * 32 + 4 * t);
    a[2] = pack8(A + g * 32 + 16 + 4 * t); a[3] = pack8(A + (g + 8) * 32 + 16 + 4 * t);
    b[0] = pack8(B + g * 32 + 4 * t); b[1] = pack8(B + g * 32 + 16 + 4 * t);
    const int o[4] = {g * 8 + 2 * t, g * 8 + 2 * t + 1, (g + 8) * 8 + 2 * t, (g + 8) * 8 + 2 * t + 1};
    if (kind == 0) {
        float c[4] = {Cf[o[0]], Cf[o[1]], Cf[o[2]], Cf[o[3]]}, d[4];
        asm volatile(BASALT_TURING_PTX("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%10,%11,%12,%13};",
            "{ .reg .b32 t75_0; mov.b32 t75_0, 0x5C005C00; .reg .b32 t75_1, t75_2, t75_3;\n"
            "prmt.b32 t75_3, %4, 0, 0x4140; .reg .b32 t75_4, t75_5; and.b32 t75_4, t75_3, 0x007F007F;\n"
            "shl.b32 t75_4, t75_4, 7; and.b32 t75_5, t75_3, 0x00800080; shl.b32 t75_5, t75_5, 8;\n"
            "or.b32 t75_4, t75_4, t75_5; mul.rn.f16x2 t75_1, t75_4, t75_0; .reg .b32 t75_6;\n"
            "prmt.b32 t75_6, %4, 0, 0x4342; .reg .b32 t75_7, t75_8; and.b32 t75_7, t75_6, 0x007F007F;\n"
            "shl.b32 t75_7, t75_7, 7; and.b32 t75_8, t75_6, 0x00800080; shl.b32 t75_8, t75_8, 8;\n"
            "or.b32 t75_7, t75_7, t75_8; mul.rn.f16x2 t75_2, t75_7, t75_0; .reg .b32 t75_9, t75_10, t75_11;\n"
            "prmt.b32 t75_11, %5, 0, 0x4140; .reg .b32 t75_12, t75_13; and.b32 t75_12, t75_11, 0x007F007F;\n"
            "shl.b32 t75_12, t75_12, 7; and.b32 t75_13, t75_11, 0x00800080; shl.b32 t75_13, t75_13, 8;\n"
            "or.b32 t75_12, t75_12, t75_13; mul.rn.f16x2 t75_9, t75_12, t75_0; .reg .b32 t75_14;\n"
            "prmt.b32 t75_14, %5, 0, 0x4342; .reg .b32 t75_15, t75_16; and.b32 t75_15, t75_14, 0x007F007F;\n"
            "shl.b32 t75_15, t75_15, 7; and.b32 t75_16, t75_14, 0x00800080; shl.b32 t75_16, t75_16, 8;\n"
            "or.b32 t75_15, t75_15, t75_16; mul.rn.f16x2 t75_10, t75_15, t75_0; .reg .b32 t75_17, t75_18, t75_19;\n"
            "prmt.b32 t75_19, %6, 0, 0x4140; .reg .b32 t75_20, t75_21; and.b32 t75_20, t75_19, 0x007F007F;\n"
            "shl.b32 t75_20, t75_20, 7; and.b32 t75_21, t75_19, 0x00800080; shl.b32 t75_21, t75_21, 8;\n"
            "or.b32 t75_20, t75_20, t75_21; mul.rn.f16x2 t75_17, t75_20, t75_0; .reg .b32 t75_22;\n"
            "prmt.b32 t75_22, %6, 0, 0x4342; .reg .b32 t75_23, t75_24; and.b32 t75_23, t75_22, 0x007F007F;\n"
            "shl.b32 t75_23, t75_23, 7; and.b32 t75_24, t75_22, 0x00800080; shl.b32 t75_24, t75_24, 8;\n"
            "or.b32 t75_23, t75_23, t75_24; mul.rn.f16x2 t75_18, t75_23, t75_0; .reg .b32 t75_25, t75_26, t75_27;\n"
            "prmt.b32 t75_27, %7, 0, 0x4140; .reg .b32 t75_28, t75_29; and.b32 t75_28, t75_27, 0x007F007F;\n"
            "shl.b32 t75_28, t75_28, 7; and.b32 t75_29, t75_27, 0x00800080; shl.b32 t75_29, t75_29, 8;\n"
            "or.b32 t75_28, t75_28, t75_29; mul.rn.f16x2 t75_25, t75_28, t75_0; .reg .b32 t75_30;\n"
            "prmt.b32 t75_30, %7, 0, 0x4342; .reg .b32 t75_31, t75_32; and.b32 t75_31, t75_30, 0x007F007F;\n"
            "shl.b32 t75_31, t75_31, 7; and.b32 t75_32, t75_30, 0x00800080; shl.b32 t75_32, t75_32, 8;\n"
            "or.b32 t75_31, t75_31, t75_32; mul.rn.f16x2 t75_26, t75_31, t75_0; .reg .b32 t75_33, t75_34, t75_35;\n"
            "prmt.b32 t75_35, %8, 0, 0x4140; .reg .b32 t75_36, t75_37; and.b32 t75_36, t75_35, 0x007F007F;\n"
            "shl.b32 t75_36, t75_36, 7; and.b32 t75_37, t75_35, 0x00800080; shl.b32 t75_37, t75_37, 8;\n"
            "or.b32 t75_36, t75_36, t75_37; mul.rn.f16x2 t75_33, t75_36, t75_0; .reg .b32 t75_38;\n"
            "prmt.b32 t75_38, %8, 0, 0x4342; .reg .b32 t75_39, t75_40; and.b32 t75_39, t75_38, 0x007F007F;\n"
            "shl.b32 t75_39, t75_39, 7; and.b32 t75_40, t75_38, 0x00800080; shl.b32 t75_40, t75_40, 8;\n"
            "or.b32 t75_39, t75_39, t75_40; mul.rn.f16x2 t75_34, t75_39, t75_0; .reg .b32 t75_41, t75_42, t75_43;\n"
            "prmt.b32 t75_43, %9, 0, 0x4140; .reg .b32 t75_44, t75_45; and.b32 t75_44, t75_43, 0x007F007F;\n"
            "shl.b32 t75_44, t75_44, 7; and.b32 t75_45, t75_43, 0x00800080; shl.b32 t75_45, t75_45, 8;\n"
            "or.b32 t75_44, t75_44, t75_45; mul.rn.f16x2 t75_41, t75_44, t75_0; .reg .b32 t75_46;\n"
            "prmt.b32 t75_46, %9, 0, 0x4342; .reg .b32 t75_47, t75_48; and.b32 t75_47, t75_46, 0x007F007F;\n"
            "shl.b32 t75_47, t75_47, 7; and.b32 t75_48, t75_46, 0x00800080; shl.b32 t75_48, t75_48, 8;\n"
            "or.b32 t75_47, t75_47, t75_48; mul.rn.f16x2 t75_42, t75_47, t75_0;\n"
            ".reg .f32 t75_49, t75_50, t75_51, t75_52;\n"
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {t75_49, t75_50, t75_51, t75_52}, {t75_1, t75_9}, {t75_33}, {%10, %11, %12, %13};\n"
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {t75_49, t75_50, t75_51, t75_52}, {t75_2, t75_10}, {t75_34}, {t75_49, t75_50, t75_51, t75_52};\n"
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {t75_49, t75_50, t75_51, t75_52}, {t75_17, t75_25}, {t75_41}, {t75_49, t75_50, t75_51, t75_52};\n"
            "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {t75_18, t75_26}, {t75_42}, {t75_49, t75_50, t75_51, t75_52};\n"
            "}")
                     : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                       "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
        for (int i = 0; i < 4; ++i) Df[o[i]] = d[i];
    } else {
        int c[4] = {Ci[o[0]], Ci[o[1]], Ci[o[2]], Ci[o[3]]}, d[4];
        if (kind == 1)
            asm volatile(BASALT_TURING_PTX("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                         "{%10,%11,%12,%13};",
                "{ .reg .b32 t75_0, t75_1, t75_2, t75_3;\n"
                "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {t75_0, t75_1}, {%4}, {%8}, {%10, %11};\n"
                "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {t75_2, t75_3}, {%5}, {%8}, {%12, %13};\n"
                "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {t75_0, t75_1}, {%6}, {%9}, {t75_0, t75_1};\n"
                "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {t75_2, t75_3}, {%7}, {%9}, {t75_2, t75_3};\n"
                "mov.b32 %0, t75_0; mov.b32 %1, t75_1; mov.b32 %2, t75_2; mov.b32 %3, t75_3; }")
                         : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                           "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
        else
            asm volatile(BASALT_TURING_PTX("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                         "{%10,%11,%12,%13};",
                "{ .reg .b32 t75_0, t75_1, t75_2, t75_3;\n"
                "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {t75_0, t75_1}, {%4}, {%8}, {%10, %11};\n"
                "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {t75_2, t75_3}, {%5}, {%8}, {%12, %13};\n"
                "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {t75_0, t75_1}, {%6}, {%9}, {t75_0, t75_1};\n"
                "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {t75_2, t75_3}, {%7}, {%9}, {t75_2, t75_3};\n"
                "mov.b32 %0, t75_0; mov.b32 %1, t75_1; mov.b32 %2, t75_2; mov.b32 %3, t75_3; }")
                         : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                           "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
        for (int i = 0; i < 4; ++i) Di[o[i]] = d[i];
    }
}

// A 16 x 16 s8 row-major, B 16 x 8 stored [n][k], C/D s32
__global__ void k_mma_s8_k16(const uint8_t* A, const uint8_t* B, const int* C, int* D) {
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    const uint32_t a0 = pack8(A + g * 16 + 4 * t), a1 = pack8(A + (g + 8) * 16 + 4 * t), b0 = pack8(B + g * 16 + 4 * t);
    const int o[4] = {g * 8 + 2 * t, g * 8 + 2 * t + 1, (g + 8) * 8 + 2 * t, (g + 8) * 8 + 2 * t + 1};
    int d[4] = {C[o[0]], C[o[1]], C[o[2]], C[o[3]]};
    asm volatile(BASALT_TURING_PTX("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};",
        "{ .reg .b32 t75_0, t75_1, t75_2, t75_3;\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {t75_0, t75_1}, {%4}, {%6}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {t75_2, t75_3}, {%5}, {%6}, {%2, %3}; mov.b32 %0, t75_0;\n"
        "mov.b32 %1, t75_1; mov.b32 %2, t75_2; mov.b32 %3, t75_3; }")
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
    for (int i = 0; i < 4; ++i) D[o[i]] = d[i];
}

// conversions and min / max, one value pair a thread
__global__ void k_cvt(const uint16_t* codes, uint32_t* e4m3_f16, const float* f, uint32_t* bf, uint32_t* tf,
                      const uint32_t* ha, const uint32_t* hb, uint32_t* hmax, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t r;
    const uint16_t c = codes[i];
    asm volatile(BASALT_TURING_PTX("cvt.rn.f16x2.e4m3x2 %0, %1;",
        "{ .reg .b32 t75_0; cvt.u32.u16 t75_0, %1; .reg .b32 t75_1; prmt.b32 t75_0, t75_0, 0, 0x4140;\n"
        ".reg .b32 t75_2; mov.b32 t75_2, 0x5C005C00; .reg .b32 t75_3, t75_4; and.b32 t75_3, t75_0, 0x007F007F;\n"
        "shl.b32 t75_3, t75_3, 7; and.b32 t75_4, t75_0, 0x00800080; shl.b32 t75_4, t75_4, 8;\n"
        "or.b32 t75_3, t75_3, t75_4; mul.rn.f16x2 t75_1, t75_3, t75_2; { .reg .b32 t75_n; .reg .b16 t75_a, t75_b, t75_c, t75_d; .reg .pred t75_p, t75_q;\n"
        "and.b32 t75_n, t75_0, 0x007F007F; mov.b32 {t75_a, t75_b}, t75_n; setp.eq.u16 t75_p, t75_a, 0x7F;\n"
        "setp.eq.u16 t75_q, t75_b, 0x7F; mov.b32 {t75_c, t75_d}, t75_1; selp.b16 t75_c, 0x7FFF, t75_c, t75_p;\n"
        "selp.b16 t75_d, 0x7FFF, t75_d, t75_q; mov.b32 t75_1, {t75_c, t75_d}; } mov.b32 %0, t75_1; }") : "=r"(r) : "h"(c));
    e4m3_f16[i] = r;
    asm volatile(BASALT_TURING_PTX("cvt.rn.bf16x2.f32 %0, %1, %2;",
        "{ .reg .b32 t75_0, t75_1; mov.b32 t75_0, %2; shr.u32 t75_1, t75_0, 16; and.b32 t75_1, t75_1, 1;\n"
        "add.u32 t75_1, t75_1, 0x7FFF; { .reg .b32 t75_na; .reg .pred t75_pa; and.b32 t75_na, t75_0, 0x7FFFFFFF; setp.gt.u32 t75_pa, t75_na, 0x7F800000;\n"
        "add.u32 t75_0, t75_0, t75_1; selp.b32 t75_0, 0x7FFF0000, t75_0, t75_pa; } .reg .b32 t75_2, t75_3; mov.b32 t75_2, %1;\n"
        "shr.u32 t75_3, t75_2, 16; and.b32 t75_3, t75_3, 1; add.u32 t75_3, t75_3, 0x7FFF;\n"
        "{ .reg .b32 t75_nb; .reg .pred t75_pb; and.b32 t75_nb, t75_2, 0x7FFFFFFF; setp.gt.u32 t75_pb, t75_nb, 0x7F800000;\n"
        "add.u32 t75_2, t75_2, t75_3; selp.b32 t75_2, 0x7FFF0000, t75_2, t75_pb; } prmt.b32 %0, t75_0, t75_2, 0x7632; }") : "=r"(r) : "f"(f[2 * i + 1]), "f"(f[2 * i]));
    bf[i] = r;
    asm volatile(BASALT_TURING_PTX("cvt.rna.tf32.f32 %0, %1;",
        "{ .reg .b32 t75_0; mov.b32 t75_0, %1; { .reg .b32 t75_nt; .reg .pred t75_pt; and.b32 t75_nt, t75_0, 0x7FFFFFFF; setp.gt.u32 t75_pt, t75_nt, 0x7F800000;\n"
        "add.u32 t75_0, t75_0, 0x1000; selp.b32 t75_0, 0x7FFFFFFF, t75_0, t75_pt; } and.b32 %0, t75_0, 0xFFFFE000; }") : "=r"(r) : "f"(f[2 * i]));
    tf[i] = r;
    asm volatile(BASALT_TURING_PTX("max.f16x2 %0, %1, %2;",
        "{ .reg .b16 t75_0, t75_1, t75_2, t75_3, t75_4, t75_5; .reg .pred t75_6, t75_7;\n"
        "mov.b32 {t75_0, t75_1}, %1; mov.b32 {t75_2, t75_3}, %2; setp.gt.f16 t75_6, t75_0, t75_2;\n"
        "setp.gt.f16 t75_7, t75_1, t75_3; selp.b16 t75_4, t75_0, t75_2, t75_6;\n"
        "selp.b16 t75_5, t75_1, t75_3, t75_7; mov.b32 %0, {t75_4, t75_5}; }") : "=r"(r) : "r"(ha[i]), "r"(hb[i]));
    hmax[i] = r;
}

// cp.async into shared memory and back: 16 bytes with a full, zero or 6-byte src-size, 8 bytes full or zero, 4 bytes
__global__ void k_cp(const uint32_t* src, uint32_t* dst) {
    __shared__ __align__(16) uint32_t sm[3][32][4];
    const int lane = threadIdx.x;
    for (int i = 0; i < 12; ++i) (&sm[0][0][0])[lane * 12 + i] = 0xDEADBEEFu;
    __syncthreads();
    const unsigned z = lane < 16 ? 16u : lane < 24 ? 0u : 6u;
    const unsigned s16 = (unsigned) __cvta_generic_to_shared(&sm[0][lane][0]);
    const unsigned s8 = (unsigned) __cvta_generic_to_shared(&sm[1][lane][0]);
    const unsigned s4 = (unsigned) __cvta_generic_to_shared(&sm[2][lane][0]);
#if BASALT_TURING
    basalt_turing_cp<16>((unsigned) (s16), (const void*) (src + lane * 4), (unsigned) (z));
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s16), "l"(src + lane * 4), "r"(z) : "memory");
#endif
    if (lane < 16) asm volatile(BASALT_TURING_PTX("cp.async.ca.shared.global [%0], [%1], 8;",
        "{ .reg .b32 t75_0, t75_1; ld.global.v2.b32 {t75_0, t75_1}, [%1]; st.shared.v2.b32 [%0], {t75_0, t75_1};\n"
        "}") ::"r"(s8), "l"(src + lane * 4) : "memory");
    else asm volatile(BASALT_TURING_PTX("cp.async.ca.shared.global [%0], [%1], 8, %2;",
        "{ .reg .b32 t75_0, t75_1; .reg .pred t75_2; setp.ne.s32 t75_2, %2, 0; mov.b32 t75_0, 0;\n"
        "mov.b32 t75_1, 0; @t75_2 ld.global.v2.b32 {t75_0, t75_1}, [%1]; st.shared.v2.b32 [%0], {t75_0, t75_1}; }") ::"r"(s8), "l"(src + lane * 4), "r"(0u) : "memory");
    asm volatile(BASALT_TURING_PTX("cp.async.ca.shared.global [%0], [%1], 4;",
        "{ .reg .b32 t75_0; ld.global.b32 t75_0, [%1]; st.shared.b32 [%0], t75_0; }") ::"r"(s4), "l"(src + lane * 4) : "memory");
    asm volatile(BASALT_TURING_PTX("cp.async.commit_group;",
        "") ::: "memory");
    asm volatile(BASALT_TURING_PTX("cp.async.wait_group 0;",
        "") ::: "memory");
    __syncthreads();
    for (int i = 0; i < 12; ++i) dst[lane * 12 + i] = (&sm[0][0][0])[lane * 12 + i];
}

template <class T> T* dev(const std::vector<T>& v) {
    T* p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> std::vector<T> host(const T* p, size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU 0: %s, compute capability %d.%d\n", prop.name, prop.major, prop.minor);
    std::mt19937 rng(75);
    std::uniform_real_distribution<float> u(-2.0f, 2.0f);

    // f16 and bf16 m16n8k16, f32 accumulators
    for (int bf = 0; bf < 2; ++bf) {
        std::vector<uint16_t> A(256), B(128);
        std::vector<float> C(128), ref(128);
        for (auto& x : A) x = bf ? f2bf_rne(u(rng)) : f2h(u(rng));
        for (auto& x : B) x = bf ? f2bf_rne(u(rng)) : f2h(u(rng));
        for (auto& x : C) x = u(rng);
        double worst = 0;
        for (int m = 0; m < 16; ++m)
            for (int n = 0; n < 8; ++n) {
                double s = C[m * 8 + n], mag = std::fabs(C[m * 8 + n]);
                for (int k = 0; k < 16; ++k) {
                    const double p = (double) (bf ? bf2f(A[m * 16 + k]) : h2f(A[m * 16 + k])) *
                                     (bf ? bf2f(B[n * 16 + k]) : h2f(B[n * 16 + k]));
                    s += p;
                    mag += std::fabs(p);
                }
                ref[m * 8 + n] = (float) s;
                worst = std::max(worst, mag);
            }
        uint16_t *dA = dev(A), *dB = dev(B);
        float *dC = dev(C), *dD = dev(std::vector<float>(128));
        k_mma_16816<<<1, 32>>>(dA, dB, dC, dD, bf);
        CK(cudaDeviceSynchronize());
        const auto D = host(dD, 128);
        double err = 0;
        for (int i = 0; i < 128; ++i) err = std::max(err, (double) std::fabs(D[i] - ref[i]));
        std::printf("     max |err| %.3g (bound %.3g)\n", err, worst * 1e-5);
        check(err <= worst * 1e-5, bf ? "mma m16n8k16 bf16 -> f32" : "mma m16n8k16 f16 -> f32");
    }
    // f16 m16n8k16, f16 accumulators
    {
        std::vector<uint16_t> A(256), B(128), C(128);
        for (auto& x : A) x = f2h(u(rng) * 0.5f);
        for (auto& x : B) x = f2h(u(rng) * 0.5f);
        for (auto& x : C) x = f2h(u(rng));
        uint16_t *dA = dev(A), *dB = dev(B), *dC = dev(C), *dD = dev(std::vector<uint16_t>(128));
        k_mma_16816_h<<<1, 32>>>(dA, dB, dC, dD);
        CK(cudaDeviceSynchronize());
        const auto D = host(dD, 128);
        double err = 0;
        for (int m = 0; m < 16; ++m)
            for (int n = 0; n < 8; ++n) {
                double s = h2f(C[m * 8 + n]);
                for (int k = 0; k < 16; ++k) s += (double) h2f(A[m * 16 + k]) * h2f(B[n * 16 + k]);
                err = std::max(err, std::fabs(h2f(D[m * 8 + n]) - s));
            }
        std::printf("     max |err| %.3g (bound 0.02)\n", err);
        check(err <= 0.02, "mma m16n8k16 f16 -> f16");
    }
    // tf32 m16n8k8
    {
        std::vector<float> A(128), B(64), C(128), ref(128);
        for (auto& x : A) x = u(rng) * 8.0f;
        for (auto& x : B) x = u(rng) * 8.0f;
        for (auto& x : C) x = u(rng);
        double worst = 0;
        for (int m = 0; m < 16; ++m)
            for (int n = 0; n < 8; ++n) {
                double s = C[m * 8 + n], mag = std::fabs(C[m * 8 + n]);
                for (int k = 0; k < 8; ++k) {
                    s += (double) A[m * 8 + k] * B[n * 8 + k];
                    mag += std::fabs((double) A[m * 8 + k] * B[n * 8 + k]);
                }
                ref[m * 8 + n] = (float) s;
                worst = std::max(worst, mag);
            }
        float *dA = dev(A), *dB = dev(B), *dC = dev(C), *dD = dev(std::vector<float>(128));
        k_mma_tf32<<<1, 32>>>(dA, dB, dC, dD);
        CK(cudaDeviceSynchronize());
        const auto D = host(dD, 128);
        double err = 0;
        for (int i = 0; i < 128; ++i) err = std::max(err, (double) std::fabs(D[i] - ref[i]));
        std::printf("     max |err| %.3g (bound %.3g)\n", err, worst * 2e-3);
        check(err <= worst * 2e-3, "mma m16n8k8 tf32 -> f32");
    }
    // k32: e4m3 (exact products, f32 sums), s8 x s8, u8 x s8
    for (int kind = 0; kind < 3; ++kind) {
        std::vector<uint8_t> A(512), B(256);
        for (auto& x : A) { x = (uint8_t) rng(); if (kind == 0 && (x & 0x7F) == 0x7F) x ^= 1; }
        for (auto& x : B) { x = (uint8_t) rng(); if (kind == 0 && (x & 0x7F) == 0x7F) x ^= 1; }
        std::vector<float> Cf(128);
        std::vector<int> Ci(128);
        for (auto& x : Cf) x = u(rng);
        for (auto& x : Ci) x = (int) (rng() % 20001) - 10000;
        uint8_t *dA = dev(A), *dB = dev(B);
        float *dCf = dev(Cf), *dDf = dev(std::vector<float>(128));
        int *dCi = dev(Ci), *dDi = dev(std::vector<int>(128));
        k_mma_k32<<<1, 32>>>(dA, dB, dCf, dDf, dCi, dDi, kind);
        CK(cudaDeviceSynchronize());
        const auto Df = host(dDf, 128);
        const auto Di = host(dDi, 128);
        double err = 0, worst = 0;
        bool exact = true;
        for (int m = 0; m < 16; ++m)
            for (int n = 0; n < 8; ++n) {
                if (kind == 0) {
                    double s = Cf[m * 8 + n], mag = std::fabs(Cf[m * 8 + n]);
                    for (int k = 0; k < 32; ++k) {
                        const double p = (double) e4m3f(A[m * 32 + k]) * e4m3f(B[n * 32 + k]);
                        s += p;
                        mag += std::fabs(p);
                    }
                    err = std::max(err, std::fabs(Df[m * 8 + n] - s));
                    worst = std::max(worst, mag);
                } else {
                    long long s = Ci[m * 8 + n];
                    for (int k = 0; k < 32; ++k)
                        s += (long long) (kind == 1 ? (int) (int8_t) A[m * 32 + k] : (int) A[m * 32 + k]) *
                             (int8_t) B[n * 32 + k];
                    exact = exact && s == Di[m * 8 + n];
                }
            }
        if (kind == 0) {
            std::printf("     max |err| %.3g (bound %.3g)\n", err, worst * 1e-6);
            check(err <= worst * 1e-6, "mma m16n8k32 e4m3 -> f32");
        } else {
            check(exact, kind == 1 ? "mma m16n8k32 s8 x s8 (exact)" : "mma m16n8k32 u8 x s8 (exact)");
        }
    }
    // s8 m16n8k16
    {
        std::vector<uint8_t> A(256), B(128);
        std::vector<int> C(128);
        for (auto& x : A) x = (uint8_t) rng();
        for (auto& x : B) x = (uint8_t) rng();
        for (auto& x : C) x = (int) (rng() % 20001) - 10000;
        uint8_t *dA = dev(A), *dB = dev(B);
        int *dC = dev(C), *dD = dev(std::vector<int>(128));
        k_mma_s8_k16<<<1, 32>>>(dA, dB, dC, dD);
        CK(cudaDeviceSynchronize());
        const auto D = host(dD, 128);
        bool exact = true;
        for (int m = 0; m < 16; ++m)
            for (int n = 0; n < 8; ++n) {
                long long s = C[m * 8 + n];
                for (int k = 0; k < 16; ++k) s += (long long) (int8_t) A[m * 16 + k] * (int8_t) B[n * 16 + k];
                exact = exact && s == D[m * 8 + n];
            }
        check(exact, "mma m16n8k16 s8 x s8 (exact)");
    }
    // conversions: every pair of e4m3 codes (a NaN code gives the canonical f16 NaN 0x7FFF), random floats for bf16 / tf32,
    // random f16 pairs
    {
        std::vector<uint16_t> codes;
        for (int lo = 0; lo < 256; ++lo)
            for (int hi = 0; hi < 256; hi += 17)
                codes.push_back((uint16_t) (lo | (hi << 8)));
        const int n = (int) codes.size();
        std::vector<float> f(2 * n);
        std::lognormal_distribution<float> ln(0.0f, 6.0f);
        for (auto& x : f) x = (rng() & 1 ? -1.0f : 1.0f) * ln(rng);
        {   // NaNs of both signs and payloads, infinities and the largest finite values
            const uint32_t edge[] = {0x7FC00000u, 0xFFC00000u, 0x7F800001u, 0xFFFFFFFFu, 0x7FFFFFFFu, 0x7F800000u,
                                     0xFF800000u, 0x7F7FFFFFu, 0xFF7FFFFFu};
            for (size_t i = 0; i < sizeof edge / sizeof edge[0]; ++i) std::memcpy(&f[i], &edge[i], 4);
        }
        std::vector<uint32_t> ha(n), hb(n);
        for (int i = 0; i < n; ++i) {
            ha[i] = f2h(u(rng)) | ((uint32_t) f2h(u(rng)) << 16);
            hb[i] = f2h(u(rng)) | ((uint32_t) f2h(u(rng)) << 16);
        }
        uint16_t* dcodes = dev(codes);
        float* df = dev(f);
        uint32_t *dha = dev(ha), *dhb = dev(hb);
        uint32_t *de = dev(std::vector<uint32_t>(n)), *dbf = dev(std::vector<uint32_t>(n)),
                 *dtf = dev(std::vector<uint32_t>(n)), *dmx = dev(std::vector<uint32_t>(n));
        k_cvt<<<(n + 127) / 128, 128>>>(dcodes, de, df, dbf, dtf, dha, dhb, dmx, n);
        CK(cudaDeviceSynchronize());
        const auto e = host(de, n), bf = host(dbf, n), tf = host(dtf, n), mx = host(dmx, n);
        bool ok_e = true, ok_bf = true, ok_tf = true, ok_mx = true;
        for (int i = 0; i < n; ++i) {
            auto e4m3_ok = [&](uint16_t got, uint8_t code) {
                return (code & 0x7F) == 0x7F ? got == 0x7FFF : h2f(got) == e4m3f(code);
            };
            ok_e = ok_e && e4m3_ok((uint16_t) e[i], (uint8_t) codes[i]) && e4m3_ok((uint16_t) (e[i] >> 16), (uint8_t) (codes[i] >> 8));
            auto bf_ok = [](uint16_t got, float x) {   // a NaN must stay a NaN (the native one is canonical)
                return std::isnan(x) ? (got & 0x7FFF) > 0x7F80 : got == f2bf_rne(x);
            };
            ok_bf = ok_bf && bf_ok((uint16_t) bf[i], f[2 * i]) && bf_ok((uint16_t) (bf[i] >> 16), f[2 * i + 1]);
            const uint32_t want_tf = (fbits(f[2 * i]) + 0x1000u) & 0xFFFFE000u;
            if (std::isnan(f[2 * i])) ok_tf = ok_tf && (tf[i] & 0x7FFFE000u) > 0x7F800000u;   // a NaN stays a NaN
            else ok_tf = ok_tf && (tf[i] & 0xFFFFE000u) == want_tf;
            const float a0 = h2f((uint16_t) ha[i]), a1 = h2f((uint16_t) (ha[i] >> 16));
            const float b0 = h2f((uint16_t) hb[i]), b1 = h2f((uint16_t) (hb[i] >> 16));
            ok_mx = ok_mx && h2f((uint16_t) mx[i]) == std::max(a0, b0) && h2f((uint16_t) (mx[i] >> 16)) == std::max(a1, b1);
        }
        check(ok_e, "cvt.rn.f16x2.e4m3x2 (every code, exact, NaN canonical)");
        check(ok_bf, "cvt.rn.bf16x2.f32 (round to nearest even, NaN canonical)");
        check(ok_tf, "cvt.rna.tf32.f32");
        check(ok_mx, "max.f16x2");
    }
    // cp.async
    {
        std::vector<uint32_t> src(128);
        for (int i = 0; i < 128; ++i) src[i] = 0x1000u + (uint32_t) i;
        uint32_t *ds = dev(src), *dd = dev(std::vector<uint32_t>(32 * 12));
        k_cp<<<1, 32>>>(ds, dd);
        CK(cudaDeviceSynchronize());
        const auto d = host(dd, 32 * 12);
        bool ok = true;
        for (int lane = 0; lane < 32; ++lane)
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = src[lane * 4 + w];
                const uint32_t part = w == 0 ? v : w == 1 ? (v & 0xFFFFu) : 0u;                        // 6 of 16 bytes
                ok = ok && d[0 * 128 + lane * 4 + w] == (lane < 16 ? v : lane < 24 ? 0u : part);         // 16 bytes
                ok = ok && d[1 * 128 + lane * 4 + w] == (w < 2 ? (lane < 16 ? v : 0u) : 0xDEADBEEFu);  // 8 bytes
                ok = ok && d[2 * 128 + lane * 4 + w] == (w < 1 ? v : 0xDEADBEEFu);                     // 4 bytes
            }
        check(ok, "cp.async 16 / 8 / 4 bytes, full, zero and partial src-size");
    }
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
