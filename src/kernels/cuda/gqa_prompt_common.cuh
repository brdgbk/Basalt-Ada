// src/kernels/cuda/gqa_prompt_common.cuh - what the prompt kernels of gqa_attn.cu share: the unsigned mma, the packing
// and copy helpers, the exponential and the warp and quad reductions.
#pragma once

#include "gqa_common.cuh"
#include "gqa_mma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include "basalt/kernels/turing_ptx.cuh"

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void mma16832_u8s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                              unsigned b1) {
    asm volatile(BASALT_TURING_PTX("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n",
        "{ .reg .b32 t75_0, t75_1, t75_2, t75_3;\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {t75_0, t75_1}, {%4}, {%8}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {t75_2, t75_3}, {%5}, {%8}, {%2, %3};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {t75_0, t75_1}, {%6}, {%9}, {t75_0, t75_1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {t75_2, t75_3}, {%7}, {%9}, {t75_2, t75_3};\n"
        "mov.b32 %0, t75_0; mov.b32 %1, t75_1; mov.b32 %2, t75_2; mov.b32 %3, t75_3; }")
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile(BASALT_TURING_PTX("cp.async.cg.shared.global [%0], [%1], 16, %2;\n",
        "{ .reg .b32 t75_0, t75_1, t75_2, t75_3; .reg .pred t75_4; setp.ne.s32 t75_4, %2, 0; mov.b32 t75_0, 0;\n"
        "mov.b32 t75_1, 0; mov.b32 t75_2, 0; mov.b32 t75_3, 0;\n"
        "@t75_4 ld.global.v4.b32 {t75_0, t75_1, t75_2, t75_3}, [%1];\n"
        "st.shared.v4.b32 [%0], {t75_0, t75_1, t75_2, t75_3}; }") ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp8(void* dst, const void* src, bool ok) {
    asm volatile(BASALT_TURING_PTX("cp.async.ca.shared.global [%0], [%1], 8, %2;\n",
        "{ .reg .b32 t75_0, t75_1; .reg .pred t75_2; setp.ne.s32 t75_2, %2, 0; mov.b32 t75_0, 0;\n"
        "mov.b32 t75_1, 0; @t75_2 ld.global.v2.b32 {t75_0, t75_1}, [%1]; st.shared.v2.b32 [%0], {t75_0, t75_1}; }") ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 8 : 0));
}
__device__ __forceinline__ float h2f(uint16_t u) { return __half2float(__ushort_as_half(u)); }
__device__ __forceinline__ float ex2(float x) {   // 2^x, -inf -> 0
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

}  // namespace
}  // namespace basalt::kernels
