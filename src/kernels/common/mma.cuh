#pragma once

#include "kernels/common/convert.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace seppia::kernels {

__device__ __forceinline__ uint32_t smem_addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// d[0..3] = 2x2 f32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}).
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#else
// sm_75: m16n8k16 = m16n8k8 over k[0,8) (a0,a1,b0) then k[8,16) (a2,a3,b1); fragment layouts coincide.
__device__ __forceinline__ void mma_m16n8k8_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b));
}

__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1) {
    mma_m16n8k8_f16(d, a[0], a[1], b0);
    mma_m16n8k8_f16(d, a[2], a[3], b1);
}
#endif

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    // sm_75 has no BF16 MMA: BF16 widens exactly to F16 inside [2^-14, 65504]; out-of-range saturates.
    const uint32_t h[4] = {bf16x2_to_f16x2_clamped(a[0]), bf16x2_to_f16x2_clamped(a[1]),
                           bf16x2_to_f16x2_clamped(a[2]), bf16x2_to_f16x2_clamped(a[3])};
    mma_m16n8k16_f16(d, h, bf16x2_to_f16x2_clamped(b0), bf16x2_to_f16x2_clamped(b1));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                                  const uint32_t (&b)[2]) {
    mma_m16n8k16_bf16(d, a, b[0], b[1]);
}

__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                                 const uint32_t (&b)[2]) {
    mma_m16n8k16_f16(d, a, b[0], b[1]);
}

__device__ __forceinline__ void mma_u4_f16(float (&d)[4], const uint4& a, uint32_t b0,
                                           uint32_t b1) {
    const uint32_t r[4] = {a.x, a.y, a.z, a.w};
    mma_m16n8k16_f16(d, r, b0, b1);
}

// d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a=4x4 s8, b=2x4 s8.
__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    // sm_75: 4x m8n8k16 over (rows g | g+8) x (k[0,16) | k[16,32)); fragment layouts coincide.
    asm volatile("{\n"
                 "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%4}, {%8}, {%0,%1};\n"
                 "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%6}, {%9}, {%0,%1};\n"
                 "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%2,%3}, {%5}, {%8}, {%2,%3};\n"
                 "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%2,%3}, {%7}, {%9}, {%2,%3};\n"
                 "}"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                const uint32_t (&b)[2]) {
    mma_m16n8k32_s8(d, a, b[0], b[1]);
}

// Lanes 0..15 supply row addresses for two 8x8 b16 matrices; every lane receives its MMA fragment pair.
__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(addr)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* smem_ptr) {
    ldmatrix_x2(r, smem_addr(smem_ptr));
}

// Lanes 0..31 supply row addresses for four 8x8 b16 matrices (matrix = lane/8, row = lane%8).
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    ldmatrix_x4(r, smem_addr(smem_ptr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
    ldmatrix_x4_trans(r, smem_addr(smem_ptr));
}

// Transposes an 8x8 b16 register tile across warp lanes (MMA accumulator layout -> B operand layout).
__device__ __forceinline__ uint32_t movmatrix_x1(uint32_t x) {
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async16(uint32_t smem_dst, const void* gmem_src, int src_bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, int src_bytes = 16) {
    cp_async16(smem_addr(smem_dst), gmem_src, src_bytes);
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void cp_async_ca16(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
}

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
}

__device__ __forceinline__ void cp_async4_z(void* smem_dst, const void* gmem_src, bool pred) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(pred ? 4 : 0)
                 : "memory");
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                 :: "r"(smem_addr(smem_dst)), "l"(gmem_src)
                 : "memory");
}

template <int k_groups>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(k_groups) : "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;" ::: "memory");
}
#else
// sm_75 has no cp.async: copies complete synchronously, so commit/wait are no-ops (callers __syncthreads after wait).
__device__ __forceinline__ void cp_async16(uint32_t smem_dst, const void* gmem_src, int src_bytes = 16) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (src_bytes >= 16) {
        v = __ldcg(static_cast<const uint4*>(gmem_src));
    } else if (src_bytes > 0) {
        const auto* s = static_cast<const uint8_t*>(gmem_src);
        uint32_t w[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < src_bytes) w[i / 4] |= static_cast<uint32_t>(s[i]) << (8 * (i % 4));
        }
        v = make_uint4(w[0], w[1], w[2], w[3]);
    }
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(smem_dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, int src_bytes = 16) {
    cp_async16(smem_addr(smem_dst), gmem_src, src_bytes);
}

__device__ __forceinline__ void cp_async_commit() {}

__device__ __forceinline__ void cp_async_ca16(void* smem_dst, const void* gmem_src) {
    *static_cast<uint4*>(smem_dst) = *static_cast<const uint4*>(gmem_src);
}

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
    *static_cast<uint32_t*>(smem_dst) = *static_cast<const uint32_t*>(gmem_src);
}

__device__ __forceinline__ void cp_async4_z(void* smem_dst, const void* gmem_src, bool pred) {
    *static_cast<uint32_t*>(smem_dst) = pred ? *static_cast<const uint32_t*>(gmem_src) : 0u;
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
    *static_cast<uint2*>(smem_dst) = *static_cast<const uint2*>(gmem_src);
}

template <int k_groups>
__device__ __forceinline__ void cp_async_wait() {}

__device__ __forceinline__ void cp_async_wait_all() {}
#endif

// XOR with (row & 7) spreads 8 consecutive rows across distinct 16-byte SMEM banks for conflict-free ldmatrix.
template <int k_chunks>
__device__ __forceinline__ int swizzle_chunk(int row, int chunk) {
    return row * (k_chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

}  // namespace seppia::kernels
