// include/basalt/kernels/turing_ptx.cuh - inline PTX for Turing (sm_75), which lacks the sm_80 / sm_89 instructions.
//
// BASALT_TURING_PTX(ptx, turing) picks the template an asm statement compiles: `ptx` on sm_80 and newer (and on the
// host pass), `turing` on sm_75.  The Turing templates do the same work with sm_75 instructions:
//   cp.async             a synchronous load to registers and a store to shared memory (commit and wait vanish)
//   m16n8k16 / k32 int8  two or four m8n8k16
//   m16n8k16 f16         two m16n8k8
//   bf16 and tf32 mma    operands rounded to f16 (clamped to its range), then f16 m16n8k8
//   e4m3 mma and cvt     e4m3 widened to f16 with integer ops, then f16 m16n8k8
// It also supplies the sm_80 warp-reduction intrinsics as shuffles.
#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define BASALT_TURING 1
#define BASALT_TURING_PTX(ptx, turing) turing
#else
#define BASALT_TURING 0
#define BASALT_TURING_PTX(ptx, turing) ptx
#endif

#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__device__ __forceinline__ unsigned __reduce_add_sync(unsigned m, unsigned v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(m, v, o);
    return v;
}
__device__ __forceinline__ int __reduce_add_sync(unsigned m, int v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(m, v, o);
    return v;
}
__device__ __forceinline__ unsigned __reduce_max_sync(unsigned m, unsigned v) {
    for (int o = 16; o; o >>= 1) { const unsigned t = __shfl_xor_sync(m, v, o); v = t > v ? t : v; }
    return v;
}
__device__ __forceinline__ int __reduce_max_sync(unsigned m, int v) {
    for (int o = 16; o; o >>= 1) { const int t = __shfl_xor_sync(m, v, o); v = t > v ? t : v; }
    return v;
}
__device__ __forceinline__ unsigned __reduce_min_sync(unsigned m, unsigned v) {
    for (int o = 16; o; o >>= 1) { const unsigned t = __shfl_xor_sync(m, v, o); v = t < v ? t : v; }
    return v;
}
__device__ __forceinline__ int __reduce_min_sync(unsigned m, int v) {
    for (int o = 16; o; o >>= 1) { const int t = __shfl_xor_sync(m, v, o); v = t < v ? t : v; }
    return v;
}
__device__ __forceinline__ unsigned __reduce_or_sync(unsigned m, unsigned v) {
    for (int o = 16; o; o >>= 1) v |= __shfl_xor_sync(m, v, o);
    return v;
}
__device__ __forceinline__ unsigned __reduce_and_sync(unsigned m, unsigned v) {
    for (int o = 16; o; o >>= 1) v &= __shfl_xor_sync(m, v, o);
    return v;
}
__device__ __forceinline__ unsigned __reduce_xor_sync(unsigned m, unsigned v) {
    for (int o = 16; o; o >>= 1) v ^= __shfl_xor_sync(m, v, o);
    return v;
}
#endif

#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
// cp.async of N bytes (4, 8 or 16) to the shared address `dst`, done synchronously; the first `src_bytes` come from
// `src` and the rest are zero, as cp.async's src-size operand does.  A whole copy or none is a predicated load and one
// store, so the loads of several copies issue together; a partial copy goes byte by byte.
template <int N>
__device__ __forceinline__ void basalt_turing_cp(unsigned dst, const void* src, unsigned src_bytes = N) {
    static_assert(N == 4 || N == 8 || N == 16, "cp.async copies 4, 8 or 16 bytes");
    using V = std::conditional_t<N == 16, uint4, std::conditional_t<N == 8, uint2, uint32_t>>;
    V v{};
    if (src_bytes >= (unsigned) N) {
        v = *static_cast<const V*>(src);
    } else if (__builtin_expect(src_bytes != 0, 0)) {
        unsigned char b[N];
#pragma unroll
        for (int i = 0; i < N; ++i) b[i] = (unsigned) i < src_bytes ? static_cast<const unsigned char*>(src)[i] : 0;
        memcpy(&v, b, N);
    }
    *static_cast<V*>(__cvta_shared_to_generic(dst)) = v;
}
#endif
