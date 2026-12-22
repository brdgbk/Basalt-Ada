#pragma once
// src/kernels/cuda/mx_mma.cuh - the exact operand conversions and the k16 tensor-core products the int8-activation
// block kernels share (nvfp4_grouped_mma.cuh's grouped experts, native_mmvq_mx.cu's dense rows): E4M3 codes and int8
// activations as f16 pairs, BF16 weights against int8 activations as bf16 pairs, each conversion exact, so a k16 MMA
// from zero is the block's exact dot product up to its fp32 accumulation.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include "basalt/kernels/turing_ptx.cuh"

namespace basalt::kernels::mxmma {

/// MXFP8's UE8M0 block scale: 2^(u - 127), 0xFF (NaN) as 0, 0 as 2^-127.
__device__ __forceinline__ float ue8m0_f32(uint32_t u) {
    uint32_t bits = u << 23;
    bits = u == 0u ? 0x00400000u : bits;
    bits = u == 0xFFu ? 0u : bits;
    return __uint_as_float(bits);
}

/// Two int8 (the low 16 bits, the lower byte the lower half) as an f16 pair, exactly.
/// Biasing each byte by +128 into [0, 255], inserting into the low mantissa bits of f16 1024.0 (0x6400, ULP 1.0),
/// and subtracting 1152.0 (0x6480) recovers every signed int8 value with exact IEEE-754 rounding.
__device__ __forceinline__ uint32_t s8x2_half2(uint32_t w) {
    const uint32_t shifted = w ^ 0x80808080u;
    const uint32_t packed = __byte_perm(shifted, 0x6464u, 0x5140u);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&packed),
                              __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

/// Four int8 packed in `w` as two exact f16 pairs (`lo`: bytes 0, 1; `hi`: bytes 2, 3), sharing one sign-bias XOR.
__device__ __forceinline__ void s8x4_half2(uint32_t w, uint32_t& lo, uint32_t& hi) {
    const uint32_t shifted = w ^ 0x80808080u;
    const uint32_t p0 = __byte_perm(shifted, 0x6464u, 0x5140u);
    const uint32_t p1 = __byte_perm(shifted, 0x6464u, 0x5342u);
    const __half2 bias = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
    const __half2 h0 = __hsub2(*reinterpret_cast<const __half2*>(&p0), bias);
    const __half2 h1 = __hsub2(*reinterpret_cast<const __half2*>(&p1), bias);
    lo = *reinterpret_cast<const uint32_t*>(&h0);
    hi = *reinterpret_cast<const uint32_t*>(&h1);
}

/// Two int8 (the low 16 bits, the lower byte the lower half) as a bf16 pair, exactly (|v| <= 128 has 8 bits).
__device__ __forceinline__ uint32_t s8x2_bf16x2(uint32_t w) {
    const __nv_bfloat162 b = __floats2bfloat162_rn((float) (int8_t) (w & 0xFFu), (float) (int8_t) (w >> 8));
    return *reinterpret_cast<const uint32_t*>(&b);
}

/// Two E4M3 codes (the low 16 bits) as an f16 pair, exactly.
__device__ __forceinline__ uint32_t e4m3x2_half2(uint32_t w) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w & 0xFFFFu), __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&h);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
/// d = a b + c on mma.m16n8k16 with f16 operands and fp32 accumulation.
__device__ __forceinline__ void mma_f16_k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const float (&c)[4]) {
    asm(BASALT_TURING_PTX("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n",
        "{ .reg .f32 t75_0, t75_1, t75_2, t75_3;\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {t75_0, t75_1, t75_2, t75_3}, {%4, %5}, {%8}, {%10, %11, %12, %13};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%6, %7}, {%9}, {t75_0, t75_1, t75_2, t75_3};\n"
        "}")
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
/// d = a b + c on mma.m16n8k16 with bf16 operands and fp32 accumulation.
__device__ __forceinline__ void mma_bf16_k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, const float (&c)[4]) {
    asm(BASALT_TURING_PTX("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n",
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
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

/// Widen E4M3 exactly and accumulate both halves in f32. The native FP8 product drops low accumulator bits.
__device__ __forceinline__ void mma_e4m3_f32(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t lo = a[2 * k], hi = a[2 * k + 1], b = k ? b1 : b0;
        const uint32_t h[4] = {e4m3x2_half2(lo), e4m3x2_half2(hi), e4m3x2_half2(lo >> 16), e4m3x2_half2(hi >> 16)};
        mma_f16_k16(c, h, e4m3x2_half2(b), e4m3x2_half2(b >> 16), c);
    }
}
#endif

}  // namespace basalt::kernels::mxmma
