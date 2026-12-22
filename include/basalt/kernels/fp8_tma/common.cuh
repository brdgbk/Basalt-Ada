// include/basalt/kernels/fp8_tma/common.cuh - device primitives of NInfer's kernels (Apache-2.0, see THIRD_PARTY_LICENSES),
// ported verbatim for the kernels that follow NInfer's code: memory and cache hints, ldmatrix and the FP8/BF16 MMAs,
// cp.async and mbarrier/TMA pipelines, warp and block reductions, BF16 and E4M3 conversions, PDL, launch helpers.
// Sources: ninfer src/ops/common/{cuda/memory,mma,pipeline,reduce,numeric/math,convert,quant/fp8}.cuh,
// src/core/pdl.cuh, src/ops/common/host/launch.h.
#pragma once

#include "basalt/core/cuda_cc.hpp"
#include "basalt/log.hpp"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>
#include "basalt/kernels/turing_ptx.cuh"

namespace basalt::kernels::fp8_tma {

enum class Cache { ca, cg };

/// A failed CUDA call in host launch code: report and stop (the engine's launch paths have no recovery).
inline void cuda_check(cudaError_t e, const char* what, const char* file, int line) {
    if (e == cudaSuccess) return;
    basalt::log::error("basalt", "%s failed at %s:%d: %s", what, file, line, cudaGetErrorString(e));
    std::abort();
}
#define FP8_TMA_CUDA_CHECK(expr) ::basalt::kernels::fp8_tma::cuda_check((expr), #expr, __FILE__, __LINE__)

template <class T>
__host__ __device__ constexpr T div_up(T a, T b) {
    return (a + b - 1) / b;
}
template <class T>
__host__ __device__ constexpr T round_up(T a, T b) {
    return div_up(a, b) * b;
}

// ---- memory -----------------------------------------------------------------------------------------------------

template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 || sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}

template <class V, class T>
__device__ __forceinline__ V load_ldg(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 || sizeof(V) == 16);
    return __ldg(reinterpret_cast<const V*>(ptr));
}

template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 || sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}

__device__ __forceinline__ uint4 streaming_load(const uint4* input) {
    uint4 value;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(input));
    return value;
}

__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ std::uint64_t l2_retained_policy() {
    std::uint64_t policy;
    asm volatile(BASALT_TURING_PTX("createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 %0, 1.0;",
        "mov.b64 %0, 0;") : "=l"(policy));
    return policy;
}

// Storage and launch must select the same static/dynamic representation.
template <int Bytes>
__device__ __forceinline__ unsigned char* shared_storage() {
    static_assert(Bytes > 0 && Bytes <= basalt::core::kSmemOptIn);
    if constexpr (Bytes > 48 * 1024) {
        extern __shared__ __align__(16) unsigned char fp8_tma_dynamic_storage[];
        return fp8_tma_dynamic_storage;
    } else {
        __shared__ __align__(16) unsigned char static_storage[Bytes];
        return static_storage;
    }
}

// ---- mma ----------------------------------------------------------------------------------------------------------

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                         unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile(BASALT_TURING_PTX("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n",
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
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {t75_42, t75_43, t75_44, t75_45}, {t75_0, t75_7}, {t75_28}, {%0, %1, %2, %3};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {t75_14, t75_21}, {t75_35}, {t75_42, t75_43, t75_44, t75_45};\n"
        "}")
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// On RTX 5090, block-scaled FP8 avoids the plain form's half-rate FP32 accumulation.
// UE8M0 0x7f is exactly 1: preserve the raw E4M3 dot product and keep the callers'
// existing row scales in FP32 after the MMA. No operand repacking is needed.
__device__ __forceinline__ void mma_fp8_e4m3(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                             unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr unsigned kUnitScale8 = 0x7Fu;
    constexpr unsigned short kScaleBlockId = 0;
    constexpr unsigned short kScaleThreadId = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                 "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(kUnitScale8), "h"(kScaleBlockId),
                   "h"(kScaleThreadId), "r"(kUnitScale8), "h"(kScaleBlockId), "h"(kScaleThreadId));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(BASALT_TURING_PTX("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n",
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
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {t75_49, t75_50, t75_51, t75_52}, {t75_1, t75_9}, {t75_33}, {%0, %1, %2, %3};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {t75_49, t75_50, t75_51, t75_52}, {t75_2, t75_10}, {t75_34}, {t75_49, t75_50, t75_51, t75_52};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {t75_49, t75_50, t75_51, t75_52}, {t75_17, t75_25}, {t75_41}, {t75_49, t75_50, t75_51, t75_52};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {t75_18, t75_26}, {t75_42}, {t75_49, t75_50, t75_51, t75_52};\n"
        "}")
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) c0; (void) c1; (void) c2; (void) c3;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

// ---- pipeline -----------------------------------------------------------------------------------------------------

template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async(void* smem_dst, const void* gmem_src) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16, "cp_async supports 4, 8, or 16 bytes");
    if constexpr (Policy == Cache::cg) {
        static_assert(Bytes == 16, "cp.async.cg requires a 16-byte copy");
        asm volatile(BASALT_TURING_PTX("cp.async.cg.shared.global [%0], [%1], 16;\n",
            "{ .reg .b32 t75_0, t75_1, t75_2, t75_3; ld.global.v4.b32 {t75_0, t75_1, t75_2, t75_3}, [%1];\n"
            "st.shared.v4.b32 [%0], {t75_0, t75_1, t75_2, t75_3}; }") : : "r"(smem_addr(smem_dst)), "l"(gmem_src));
    } else {
#if BASALT_TURING
        basalt_turing_cp<Bytes>(smem_addr(smem_dst), gmem_src);
#else
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "n"(Bytes));
#endif
    }
}

template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async_zfill(void* smem_dst, const void* gmem_src, int src_bytes) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16, "cp_async_zfill supports 4, 8, or 16 bytes");
    if constexpr (Policy == Cache::cg) {
        static_assert(Bytes == 16, "cp.async.cg requires a 16-byte copy");
        asm volatile(BASALT_TURING_PTX("cp.async.cg.shared.global [%0], [%1], 16, %2;\n",
            "{ .reg .b32 t75_0, t75_1, t75_2, t75_3; .reg .pred t75_4; setp.ne.s32 t75_4, %2, 0; mov.b32 t75_0, 0;\n"
            "mov.b32 t75_1, 0; mov.b32 t75_2, 0; mov.b32 t75_3, 0;\n"
            "@t75_4 ld.global.v4.b32 {t75_0, t75_1, t75_2, t75_3}, [%1];\n"
            "st.shared.v4.b32 [%0], {t75_0, t75_1, t75_2, t75_3}; }")
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
    } else {
#if BASALT_TURING
        basalt_turing_cp<Bytes>(smem_addr(smem_dst), gmem_src, src_bytes);
#else
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "n"(Bytes), "r"(src_bytes));
#endif
    }
}

__device__ __forceinline__ void cp_commit() { asm volatile(BASALT_TURING_PTX("cp.async.commit_group;\n",
    "\n")); }

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    static_assert(Groups >= 0 && Groups <= 7, "cp_wait group count must fit the PTX immediate");
    asm volatile(BASALT_TURING_PTX("cp.async.wait_group %0;\n",
        "\n") : : "n"(Groups));
}

__device__ __forceinline__ void cta_mbarrier_init(std::uint64_t* barrier, std::uint32_t arrivals) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(smem_addr(barrier)), "r"(arrivals) : "memory");
#else
    (void) barrier; (void) arrivals;
#endif
}

__device__ __forceinline__ void cta_mbarrier_wait(std::uint64_t* barrier, std::uint32_t phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr std::uint32_t kSuspendTicks = 0x989680;
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_loop_%=: \n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra wait_done_%=;\n"
                 "bra wait_loop_%=;\n"
                 "wait_done_%=: \n"
                 "}\n"
                 :
                 : "r"(smem_addr(barrier)), "r"(phase), "r"(kSuspendTicks)
                 : "memory");
#else
    (void) barrier; (void) phase;
#endif
}

__device__ __forceinline__ void cta_mbarrier_arrive(std::uint64_t* barrier) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" : : "r"(smem_addr(barrier)) : "memory");
#else
    (void) barrier;
#endif
}

__device__ __forceinline__ void cta_mbarrier_arrive_expect_tx(std::uint64_t* barrier, std::uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(smem_addr(barrier)), "r"(bytes)
                 : "memory");
#else
    (void) barrier; (void) bytes;
#endif
}

// A consumer's generic-proxy reads of a stage, ordered before the producer's async-proxy refill of it: the empty arrive
// alone orders them only against generic writes, so a late shared read could see the next tile.
__device__ __forceinline__ void cta_fence_reads_before_refill() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
#endif
}

__device__ __forceinline__ void cta_mbarrier_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
#endif
}

// The caller owns tensor-map geometry, shared layout, and mbarrier transaction accounting.
__device__ __forceinline__ void tma_load_2d(void* destination, const CUtensorMap* map, int c0, int c1,
                                            std::uint64_t* barrier) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(destination)), "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(barrier))
                 : "memory");
#else
    (void) destination; (void) map; (void) c0; (void) c1; (void) barrier;
#endif
}

// ---- reductions ---------------------------------------------------------------------------------------------------

inline constexpr int kWarpSize = 32;
inline constexpr unsigned kFullWarpMask = 0xffffffffu;

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(mask, x, offset, Width);
    return x;
}

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_reduce_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) x += __shfl_down_sync(mask, x, offset, Width);
    return x;
}

template <int Width = kWarpSize>
__device__ __forceinline__ float warp_max(float x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_xor_sync(mask, x, offset, Width));
    return x;
}

template <int BlockSize>
__device__ __forceinline__ float block_reduce_sum(float x, float* sums) {
    static_assert(BlockSize >= kWarpSize && BlockSize <= 1024);
    static_assert((BlockSize & (BlockSize - 1)) == 0);
    constexpr int Warps = BlockSize / kWarpSize;
    x = warp_reduce_sum(x);
    if constexpr (Warps == 1) return x;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    if (lane == 0) sums[warp] = x;
    __syncthreads();
    x = threadIdx.x < Warps ? sums[lane] : 0.0f;
    if (warp == 0) x = warp_reduce_sum<Warps>(x);
    return x;
}

template <int BlockSize>
__device__ __forceinline__ float block_max_broadcast(float value) {
    static_assert(BlockSize >= kWarpSize && BlockSize <= 1024);
    static_assert((BlockSize & (BlockSize - 1)) == 0);
    constexpr int kWarps = BlockSize / kWarpSize;
    __shared__ float warp_maxima[kWarps];
    __shared__ float result;
    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
    value = warp_max(value);
    if (lane == 0) warp_maxima[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < kWarps ? warp_maxima[lane] : -CUDART_INF_F;
        value = warp_max(value);
        if (lane == 0) result = value;
    }
    __syncthreads();
    return result;
}

// ---- math and conversions -----------------------------------------------------------------------------------------

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

template <int Pairs>
struct alignas(Pairs * static_cast<int>(sizeof(__nv_bfloat162))) Bf16PairPack {
    static_assert(Pairs == 1 || Pairs == 2 || Pairs == 4);
    __nv_bfloat162 pair[Pairs];
};
using Bf16x8Pack = Bf16PairPack<4>;
static_assert(sizeof(Bf16x8Pack) == 16);

__device__ __forceinline__ float2 bf16x2_bits_to_float2(std::uint32_t bits) {
    return __bfloat1622float2(load_vec<__nv_bfloat162>(&bits));
}

__device__ __forceinline__ unsigned fp8_e4m3x2_to_bf16x2_bits(unsigned packed) {
#if (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)) && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned result;
    asm(BASALT_TURING_PTX("cvt.rn.bf16x2.e4m3x2 %0, %1;",
        "{ .reg .b32 t75_0; cvt.u32.u16 t75_0, %1; .reg .b32 t75_1; prmt.b32 t75_0, t75_0, 0, 0x4140;\n"
        ".reg .b32 t75_2; mov.b32 t75_2, 0x5C005C00; .reg .b32 t75_3, t75_4; and.b32 t75_3, t75_0, 0x007F007F;\n"
        "shl.b32 t75_3, t75_3, 7; and.b32 t75_4, t75_0, 0x00800080; shl.b32 t75_4, t75_4, 8;\n"
        "or.b32 t75_3, t75_3, t75_4; mul.rn.f16x2 t75_1, t75_3, t75_2; .reg .b16 t75_5, t75_6;\n"
        ".reg .f32 t75_7, t75_8; mov.b32 {t75_5, t75_6}, t75_1; cvt.f32.f16 t75_7, t75_5;\n"
        "cvt.f32.f16 t75_8, t75_6; prmt.b32 %0, t75_7, t75_8, 0x7632; }") : "=r"(result) : "h"(static_cast<std::uint16_t>(packed)));
    return result;
#else
    __nv_fp8x2_e4m3 fp8;
    fp8.__x = static_cast<std::uint16_t>(packed);
    const __half2 half_pair = static_cast<__half2>(fp8);
    union {
        __nv_bfloat162 pair;
        unsigned bits;
    } result;
    result.pair = __halves2bfloat162(__nv_bfloat16(__low2half(half_pair)), __nv_bfloat16(__high2half(half_pair)));
    return result.bits;
#endif
}

__device__ __forceinline__ float2 fp8_code2_to_float2(std::uint16_t storage) {
    __nv_fp8x2_e4m3 value;
    value.__x = storage;
    return static_cast<float2>(value);
}

// ---- programmatic dependent launch (ninfer src/core/pdl.cuh) -------------------------------------------------------

struct LaunchConfig {
    dim3 grid;
    dim3 block;
    std::size_t dynamic_smem_bytes = 0;
    cudaStream_t stream = nullptr;
};

// Launches a consumer kernel as a programmatic dependent of the immediately preceding producer kernel in the same
// stream. Every consumer control path that reads producer output must first call wait_for_dependencies().
template <class... KernelArgs, class... CallArgs>
[[nodiscard]] inline cudaError_t launch_dependent(const LaunchConfig& launch, void (*kernel)(KernelArgs...),
                                                  CallArgs&&... args) {
#if BASALT_CUDA_CC >= 90
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = launch.grid;
    config.blockDim = launch.block;
    config.dynamicSmemBytes = launch.dynamic_smem_bytes;
    config.stream = launch.stream;
    config.attrs = &attribute;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel, std::forward<CallArgs>(args)...);
#else
    kernel<<<launch.grid, launch.block, launch.dynamic_smem_bytes, launch.stream>>>(std::forward<CallArgs>(args)...);
    return cudaGetLastError();
#endif
}

// Every producer CTA must call this at least once or exit. This enables dependent scheduling but does not make
// producer writes visible to the consumer.
__device__ __forceinline__ void trigger_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Call on every consumer control path before its first access to producer-dependent data.
__device__ __forceinline__ void wait_for_dependencies() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

// ---- host launch helpers ------------------------------------------------------------------------------------------

// AlwaysDynamic is for kernels that declare extern shared storage at every size.
template <int Bytes, auto Kernel, bool AlwaysDynamic = false>
int prepare_shared() {
    static_assert(Bytes >= 0 && Bytes <= 99 * 1024);   // the layout's bound; the opt-in below fails on a card with less
    if constexpr (Bytes > 48 * 1024 || (AlwaysDynamic && Bytes > 0)) {
        // The attribute belongs to the device's module copy of the kernel: set it once per device.
        constexpr int kMaxDevices = 16;
        static std::atomic<bool> done[kMaxDevices];
        static std::mutex lock;
        int device = 0;
        FP8_TMA_CUDA_CHECK(cudaGetDevice(&device));
        if (device < 0 || device >= kMaxDevices || !done[device].load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> guard(lock);
            if (device >= 0 && device < kMaxDevices && done[device].load(std::memory_order_relaxed)) return Bytes;
            FP8_TMA_CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
            if (device >= 0 && device < kMaxDevices) done[device].store(true, std::memory_order_release);
        }
        return Bytes;
    } else {
        return AlwaysDynamic ? Bytes : 0;
    }
}

// Slice only when the selected kernel would exceed grid.y; this is not model chunking.
inline constexpr std::int32_t kCudaGridYLimit = 65'535;

template <class Launch>
void for_each_token_slice(std::int32_t tokens, std::int32_t columns_per_block, Launch&& launch) {
    const std::int64_t capacity = static_cast<std::int64_t>(columns_per_block) * kCudaGridYLimit;
    std::int32_t offset = 0;
    while (offset < tokens) {
        const std::int32_t count =
            static_cast<std::int32_t>(std::min<std::int64_t>(capacity, static_cast<std::int64_t>(tokens) - offset));
        launch(offset, count);
        offset += count;
    }
}

}  // namespace basalt::kernels::fp8_tma
