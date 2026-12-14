// DeepSeek-V4.1 official MXFP4 (E2M1 + UE8M0) routed experts + FP8 (32x32 UE8M0) shared expert for sm_103a (GB300).
// High-bandwidth K=128 LDG.E.128 K-permuted MMA layout:
//   Each lane t in 0..3 owns one full 32-element MXFP4 scale block (16B = single uint4 LDG.E.128!),
//   yielding 64B (two full 32B HBM3e sectors) fully coalesced per row across t=0..3, zero register spills,
//   zero weight repacking, 100% deterministic, and 100% CUDA-graph capturable.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#if defined(TF_NATIVE_FP_DECODE) && ((defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200) || \
    defined(__CUDA_ARCH_FEAT_SM103_ALL))
#define DSV41_FP_NATIVE 1
#else
#define DSV41_FP_NATIVE 0
#endif

namespace dsv41_mxfp4 {

constexpr int NTW = 2;              // 2 x n8 = 16 output cols per warp -> zero register spilling!
constexpr int WARPS = 4;            // 4 warps = 64 output cols per CTA (I=1152 [18 CTAs], D=5120 [80 CTAs])
constexpr int BN = WARPS * 8 * NTW; // 64

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void st_cg_f2(float* p, float v0, float v1) {
    asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(v0), "f"(v1) : "memory");
}

__device__ __forceinline__ float2 ld_cg_f2(const float* p) {
    float2 v;
    asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ int atomic_add_acq_rel_gpu(int* p, int v) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void st_release_i32(int* p, int v) {
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t mul2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
    return r;
}

__device__ __forceinline__ uint32_t e2m1x2_to_bf16x2(uint32_t b) {
#if DSV41_FP_NATIVE
    uint32_t r;
    asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.bf16x2.e2m1x2 %0, a; }" : "=r"(r) : "r"(b));
    return r;
#else
    const uint32_t v0 = (b & 0xFu) | ((b & 0xF0u) << 12);
    const uint32_t t = ((v0 & 0x00070007u) << 6) | ((v0 & 0x00080008u) << 12);
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7E807E80u), "r"(0x80008000u));
    return r;
#endif
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t h) {
#if DSV41_FP_NATIVE
    uint32_t r;
    asm("{ .reg .b16 a; cvt.u16.u32 a, %1; cvt.rn.bf16x2.e4m3x2 %0, a; }" : "=r"(r) : "r"(h));
    return r;
#else
    const uint32_t t = ((h & 0x7Fu) << 4) | ((h & 0x80u) << 8) | ((h & 0x7F00u) << 12) | ((h & 0x8000u) << 16);
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7B807B80u), "r"(0x80008000u));
    return r;
#endif
}

__device__ __forceinline__ uint32_t ue8m0_to_bf16x2(uint32_t s) {
    const uint32_t sb = s ? (s << 7) : 0x40u;
    return sb | (sb << 16);
}

__device__ __forceinline__ float ue8m0_to_f32(uint32_t s) {
    return __uint_as_float(s ? (s << 23) : 0x00400000u);
}

__device__ __forceinline__ uint32_t fma_bf16x2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ float dot32_e2m1_bf16x2(
    const uint4& x0, const uint4& x1, const uint4& x2, const uint4& x3,
    const uint32_t (&d)[16], float sc) {
    uint32_t s0 = 0, s1 = 0;
    s0 = fma_bf16x2(x0.x, d[0],  s0); s1 = fma_bf16x2(x0.y, d[1],  s1);
    s0 = fma_bf16x2(x0.z, d[2],  s0); s1 = fma_bf16x2(x0.w, d[3],  s1);
    s0 = fma_bf16x2(x1.x, d[4],  s0); s1 = fma_bf16x2(x1.y, d[5],  s1);
    s0 = fma_bf16x2(x1.z, d[6],  s0); s1 = fma_bf16x2(x1.w, d[7],  s1);
    s0 = fma_bf16x2(x2.x, d[8],  s0); s1 = fma_bf16x2(x2.y, d[9],  s1);
    s0 = fma_bf16x2(x2.z, d[10], s0); s1 = fma_bf16x2(x2.w, d[11], s1);
    s0 = fma_bf16x2(x3.x, d[12], s0); s1 = fma_bf16x2(x3.y, d[13], s1);
    s0 = fma_bf16x2(x3.z, d[14], s0); s1 = fma_bf16x2(x3.w, d[15], s1);
    const float f00 = __uint_as_float((s0 & 0xFFFFu) << 16);
    const float f01 = __uint_as_float(s0 & 0xFFFF0000u);
    const float f10 = __uint_as_float((s1 & 0xFFFFu) << 16);
    const float f11 = __uint_as_float(s1 & 0xFFFF0000u);
    return sc * ((f00 + f01) + (f10 + f11));
}

__device__ __forceinline__ void unpack_e2m1_32(const uint4& w, uint32_t (&d)[16]) {
    d[0]  = e2m1x2_to_bf16x2(w.x);       d[1]  = e2m1x2_to_bf16x2(w.x >> 8);
    d[2]  = e2m1x2_to_bf16x2(w.x >> 16); d[3]  = e2m1x2_to_bf16x2(w.x >> 24);
    d[4]  = e2m1x2_to_bf16x2(w.y);       d[5]  = e2m1x2_to_bf16x2(w.y >> 8);
    d[6]  = e2m1x2_to_bf16x2(w.y >> 16); d[7]  = e2m1x2_to_bf16x2(w.y >> 24);
    d[8]  = e2m1x2_to_bf16x2(w.z);       d[9]  = e2m1x2_to_bf16x2(w.z >> 8);
    d[10] = e2m1x2_to_bf16x2(w.z >> 16); d[11] = e2m1x2_to_bf16x2(w.z >> 24);
    d[12] = e2m1x2_to_bf16x2(w.w);       d[13] = e2m1x2_to_bf16x2(w.w >> 8);
    d[14] = e2m1x2_to_bf16x2(w.w >> 16); d[15] = e2m1x2_to_bf16x2(w.w >> 24);
}

__device__ __forceinline__ void mma_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float swiglu_f32(float g, float u, float limit) {
    if (limit > 0.f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return (g / (1.f + expf(-g))) * u;
}

// Feed one 16-byte MXFP4 group (32 elements = 8 mma k16 steps!) from a single uint4 + 1 scale byte
__device__ __forceinline__ void mma_mxfp4_32(float (&acc)[4],
                                             const uint4& xa0, const uint4& xa1, const uint4& xa2, const uint4& xa3,
                                             const uint4& xb0, const uint4& xb1, const uint4& xb2, const uint4& xb3,
                                             const uint4& raw, uint32_t scale) {
    mma_m16n8k16(acc, xa0.x, xb0.x, xa0.y, xb0.y,
                 mul2(e2m1x2_to_bf16x2(raw.x), scale), mul2(e2m1x2_to_bf16x2(raw.x >> 8), scale));
    mma_m16n8k16(acc, xa0.z, xb0.z, xa0.w, xb0.w,
                 mul2(e2m1x2_to_bf16x2(raw.x >> 16), scale), mul2(e2m1x2_to_bf16x2(raw.x >> 24), scale));
    mma_m16n8k16(acc, xa1.x, xb1.x, xa1.y, xb1.y,
                 mul2(e2m1x2_to_bf16x2(raw.y), scale), mul2(e2m1x2_to_bf16x2(raw.y >> 8), scale));
    mma_m16n8k16(acc, xa1.z, xb1.z, xa1.w, xb1.w,
                 mul2(e2m1x2_to_bf16x2(raw.y >> 16), scale), mul2(e2m1x2_to_bf16x2(raw.y >> 24), scale));
    mma_m16n8k16(acc, xa2.x, xb2.x, xa2.y, xb2.y,
                 mul2(e2m1x2_to_bf16x2(raw.z), scale), mul2(e2m1x2_to_bf16x2(raw.z >> 8), scale));
    mma_m16n8k16(acc, xa2.z, xb2.z, xa2.w, xb2.w,
                 mul2(e2m1x2_to_bf16x2(raw.z >> 16), scale), mul2(e2m1x2_to_bf16x2(raw.z >> 24), scale));
    mma_m16n8k16(acc, xa3.x, xb3.x, xa3.y, xb3.y,
                 mul2(e2m1x2_to_bf16x2(raw.w), scale), mul2(e2m1x2_to_bf16x2(raw.w >> 8), scale));
    mma_m16n8k16(acc, xa3.z, xb3.z, xa3.w, xb3.w,
                 mul2(e2m1x2_to_bf16x2(raw.w >> 16), scale), mul2(e2m1x2_to_bf16x2(raw.w >> 24), scale));
}

// V16 scaled-F2FP variant of mma_mxfp4_32 taking raw UE8M0 byte s_u8 (bit-identical on sm_103a for s_u8 in 0..254).
__device__ __forceinline__ void mma_mxfp4_32_u8(float (&acc)[4],
                                                const uint4& xa0, const uint4& xa1, const uint4& xa2, const uint4& xa3,
                                                const uint4& xb0, const uint4& xb1, const uint4& xb2, const uint4& xb3,
                                                const uint4& raw, uint32_t s_u8) {
#if DSV41_FP_NATIVE && (defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
    const uint32_t s16 = s_u8 * 0x0101u;
    uint32_t b0, b1, b2, b3;
    asm("{ .reg .b8 a0, a1, a2, a3; .reg .b16 sc, sh; mov.b32 {sc, sh}, %4; mov.b32 {a0, a1, a2, a3}, %5; "
        "cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %0, a0, sc; cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %1, a1, sc; "
        "cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %2, a2, sc; cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %3, a3, sc; }"
        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(s16), "r"(raw.x));
    mma_m16n8k16(acc, xa0.x, xb0.x, xa0.y, xb0.y, b0, b1);
    mma_m16n8k16(acc, xa0.z, xb0.z, xa0.w, xb0.w, b2, b3);
    asm("{ .reg .b8 a0, a1, a2, a3; .reg .b16 sc, sh; mov.b32 {sc, sh}, %4; mov.b32 {a0, a1, a2, a3}, %5; "
        "cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %0, a0, sc; cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %1, a1, sc; "
        "cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %2, a2, sc; cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %3, a3, sc; }"
        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(s16), "r"(raw.y));
    mma_m16n8k16(acc, xa1.x, xb1.x, xa1.y, xb1.y, b0, b1);
    mma_m16n8k16(acc, xa1.z, xb1.z, xa1.w, xb1.w, b2, b3);
    asm("{ .reg .b8 a0, a1, a2, a3; .reg .b16 sc, sh; mov.b32 {sc, sh}, %4; mov.b32 {a0, a1, a2, a3}, %5; "
        "cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %0, a0, sc; cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %1, a1, sc; "
        "cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %2, a2, sc; cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %3, a3, sc; }"
        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(s16), "r"(raw.z));
    mma_m16n8k16(acc, xa2.x, xb2.x, xa2.y, xb2.y, b0, b1);
    mma_m16n8k16(acc, xa2.z, xb2.z, xa2.w, xb2.w, b2, b3);
    asm("{ .reg .b8 a0, a1, a2, a3; .reg .b16 sc, sh; mov.b32 {sc, sh}, %4; mov.b32 {a0, a1, a2, a3}, %5; "
        "cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %0, a0, sc; cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %1, a1, sc; "
        "cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %2, a2, sc; cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %3, a3, sc; }"
        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(s16), "r"(raw.w));
    mma_m16n8k16(acc, xa3.x, xb3.x, xa3.y, xb3.y, b0, b1);
    mma_m16n8k16(acc, xa3.z, xb3.z, xa3.w, xb3.w, b2, b3);
#else
    mma_mxfp4_32(acc, xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, raw, ue8m0_to_bf16x2(s_u8));
#endif
}

__device__ __forceinline__ void mma_fp8_16(float (&acc)[4], const uint4& xa0, const uint4& xa1,
                                           const uint4& xb0, const uint4& xb1, const uint4& raw, uint32_t scale) {
    mma_m16n8k16(acc, xa0.x, xb0.x, xa0.y, xb0.y,
                 mul2(e4m3x2_to_bf16x2(raw.x), scale), mul2(e4m3x2_to_bf16x2(raw.x >> 16), scale));
    mma_m16n8k16(acc, xa0.z, xb0.z, xa0.w, xb0.w,
                 mul2(e4m3x2_to_bf16x2(raw.y), scale), mul2(e4m3x2_to_bf16x2(raw.y >> 16), scale));
    mma_m16n8k16(acc, xa1.x, xb1.x, xa1.y, xb1.y,
                 mul2(e4m3x2_to_bf16x2(raw.z), scale), mul2(e4m3x2_to_bf16x2(raw.z >> 16), scale));
    mma_m16n8k16(acc, xa1.z, xb1.z, xa1.w, xb1.w,
                 mul2(e4m3x2_to_bf16x2(raw.w), scale), mul2(e4m3x2_to_bf16x2(raw.w >> 16), scale));
}

}  // namespace dsv41_mxfp4

__device__ __forceinline__ uint4 ld_stream_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ld_stream_u8(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// --------------------------------------------------------------------------------------------------------------------
// 1. Grouping: builds deterministic routed-expert work list (ignoring slot == top_k, i.e., expert == E_routed).
// --------------------------------------------------------------------------------------------------------------------

// Fully parallel single-CTA grouping for decode windows (R <= 128, E_routed <= 512, P <= 1024).
// Runs in ~2 us (vs 12-36 us serial)! Deterministic ascending expert IDs and ascending pair order!
extern "C" __global__ void __launch_bounds__(512)
tf_dsv41_mxfp4_group_decode(const int* __restrict__ pick, int R, int slots, int top_k, int E_routed,
                            int* __restrict__ active_ids, int* __restrict__ active_count,
                            int* __restrict__ member_off, int* __restrict__ member_cnt, int* __restrict__ members) {
    __shared__ int cnt[512];
    __shared__ int off[512];
    __shared__ int w_sum_c[16];
    __shared__ int w_sum_u[16];
    __shared__ int p_exp[1024];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    cnt[tid] = 0;
    __syncthreads();
    dsv41_mxfp4::pdl_wait();

    const int P = R * top_k;
    for (int p = tid; p < P; p += 512) {
        const int r = p / top_k;
        const int s = p - r * top_k;
        const int e = pick[r * slots + s];
        p_exp[p] = e;
        if (e >= 0 && e < E_routed) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();

    // Parallel inclusive scan over cnt[0..511] (for offsets) and (cnt[e] > 0) (for unique index u)
    int c = (tid < E_routed) ? cnt[tid] : 0;
    int u = (c > 0) ? 1 : 0;
    int sc = c, su = u;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int nc = __shfl_up_sync(0xffffffffu, sc, d);
        const int nu = __shfl_up_sync(0xffffffffu, su, d);
        if (lane >= d) { sc += nc; su += nu; }
    }
    if (lane == 31) { w_sum_c[warp] = sc; w_sum_u[warp] = su; }
    __syncthreads();
    if (warp == 0) {
        int wc = (lane < 16) ? w_sum_c[lane] : 0;
        int wu = (lane < 16) ? w_sum_u[lane] : 0;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const int nwc = __shfl_up_sync(0xffffffffu, wc, d);
            const int nwu = __shfl_up_sync(0xffffffffu, wu, d);
            if (lane >= d) { wc += nwc; wu += nwu; }
        }
        if (lane < 16) { w_sum_c[lane] = wc; w_sum_u[lane] = wu; }
    }
    __syncthreads();
    const int base_c = (warp > 0) ? w_sum_c[warp - 1] : 0;
    const int base_u = (warp > 0) ? w_sum_u[warp - 1] : 0;
    const int ex_c = base_c + sc - c;
    const int ex_u = base_u + su - u;
    off[tid] = ex_c;
    if (tid == 511) active_count[0] = base_u + su;
    if (u) {
        active_ids[ex_u] = tid;
        member_off[ex_u] = ex_c;
        member_cnt[ex_u] = c;
    }
    __syncthreads();

    // Parallel deterministic placement (supports P <= 1024, e.g. R=128 x top_k=6 = 768):
    // p_exp[0..P-1] is already populated in shared memory from the histogram pass above.
    for (int p = tid; p < P; p += 512) {
        const int e = p_exp[p];
        if (e >= 0 && e < E_routed) {
            int rank = 0;
            for (int q = 0; q < p; ++q) rank += (p_exp[q] == e);
            members[off[e] + rank] = p;
        }
    }
    dsv41_mxfp4::pdl_launch();
}

// Split-memory decode grouping (P <= 512, E_routed <= 512): partitions active experts into
// Grace NVLink-C2C host experts FIRST (u = 0..n_host-1) and HBM3e experts AFTER (u = n_host..total-1),
// storing remapped slot = expert_slot[e] in active_ids[u]. Launching Host CTAs first in the unified
// split kernel enables 100% HBM3e + NVLink-C2C hardware overlap on GB300 while keeping 100% bit-exactness.
namespace dsv41_hot {
// TF_DS_HOT_SWAP state of one layer (u32, HBM): [0] decode rounds, [1] plan (1: the last decode's combine exchanged
// experts g [2] (slot [4], Grace) and h [3] (slot [5], HBM); the next grouping flips their slots), [24..32) u64
// rounds, experts used, of them in Grace, swaps, [32..32+E) the per-expert use EMA (+1024 a round used, -1/64).
constexpr int kEma = 32;
// A pending exchange is complete once its combine finished: flip the two experts' slots before anything groups.
__device__ __forceinline__ void flip(uint32_t* hot, uint16_t* expert_slot) {
    if (hot[1] != 0u) {
        expert_slot[hot[2]] = (uint16_t)hot[5];
        expert_slot[hot[3]] = (uint16_t)hot[4];
        hot[1] = 0u;
        reinterpret_cast<unsigned long long*>(hot + 24)[3] += 1ull;
    }
}
}  // namespace dsv41_hot

// mode (HOT only): 0 flips a pending exchange only (prompt chunks), 1 also updates the EMA and plans, 2 counts only.
template <bool HOT>
__device__ __forceinline__ void group_decode_split_body(const int* __restrict__ pick, int R, int slots, int top_k, int E_routed,
                                  uint16_t* expert_slot, int hbm_e,
                                  int* __restrict__ active_ids, int* __restrict__ active_count,
                                  int* __restrict__ member_off, int* __restrict__ member_cnt, int* __restrict__ members,
                                  uint32_t* hot, unsigned long long* stats, int layer, int period, int mode) {
    __shared__ int cnt[512];
    __shared__ int off[512];
    __shared__ int w_sum_c[16];
    __shared__ int w_sum_uh[16];
    __shared__ int w_sum_ud[16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    cnt[tid] = 0;
    __syncthreads();
    dsv41_mxfp4::pdl_wait();
    if constexpr (HOT) {
        if (tid == 0) dsv41_hot::flip(hot, expert_slot);
    }

    const int P = R * top_k;
    for (int p = tid; p < P; p += 512) {
        const int r = p / top_k;
        const int s = p - r * top_k;
        const int e = pick[r * slots + s];
        if (e >= 0 && e < E_routed) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();

    const int c = (tid < E_routed) ? cnt[tid] : 0;
    const int slot = (tid < E_routed) ? (expert_slot ? (int)expert_slot[tid] : tid) : 0;
    const int uh = (c > 0 && slot >= hbm_e) ? 1 : 0;
    const int ud = (c > 0 && slot < hbm_e) ? 1 : 0;
    int sc = c, suh = uh, sud = ud;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int nc = __shfl_up_sync(0xffffffffu, sc, d);
        const int nuh = __shfl_up_sync(0xffffffffu, suh, d);
        const int nud = __shfl_up_sync(0xffffffffu, sud, d);
        if (lane >= d) { sc += nc; suh += nuh; sud += nud; }
    }
    if (lane == 31) { w_sum_c[warp] = sc; w_sum_uh[warp] = suh; w_sum_ud[warp] = sud; }
    __syncthreads();
    if (warp == 0) {
        int wc = (lane < 16) ? w_sum_c[lane] : 0;
        int wuh = (lane < 16) ? w_sum_uh[lane] : 0;
        int wud = (lane < 16) ? w_sum_ud[lane] : 0;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const int nwc = __shfl_up_sync(0xffffffffu, wc, d);
            const int nwuh = __shfl_up_sync(0xffffffffu, wuh, d);
            const int nwud = __shfl_up_sync(0xffffffffu, wud, d);
            if (lane >= d) { wc += nwc; wuh += nwuh; wud += nwud; }
        }
        if (lane < 16) { w_sum_c[lane] = wc; w_sum_uh[lane] = wuh; w_sum_ud[lane] = wud; }
    }
    __syncthreads();
    const int base_c = (warp > 0) ? w_sum_c[warp - 1] : 0;
    const int base_uh = (warp > 0) ? w_sum_uh[warp - 1] : 0;
    const int base_ud = (warp > 0) ? w_sum_ud[warp - 1] : 0;
    const int ex_c = base_c + sc - c;
    const int ex_uh = base_uh + suh - uh;
    const int ex_ud = base_ud + sud - ud;
    const int total_uh = w_sum_uh[15];
    off[tid] = ex_c;
    if (tid == 511) active_count[0] = total_uh + w_sum_ud[15];
    if (uh || ud) {
        const int u_idx = uh ? ex_uh : (total_uh + ex_ud);
        active_ids[u_idx] = slot;
        member_off[u_idx] = ex_c;
        member_cnt[u_idx] = c;
    }
    __syncthreads();

    __shared__ int p_exp[1024];
    for (int p = tid; p < P; p += 512) {
        const int r = p / top_k;
        const int s = p - r * top_k;
        p_exp[p] = pick[r * slots + s];
    }
    __syncthreads();
    for (int p = tid; p < P; p += 512) {
        const int e = p_exp[p];
        if (e >= 0 && e < E_routed) {
            int rank = 0;
            for (int q = 0; q < p; ++q) rank += (p_exp[q] == e);
            members[off[e] + rank] = p;
        }
    }
    if constexpr (HOT) {
        if (mode != 0) {
            // use EMA, counters, and (mode 1, every `period` rounds, staggered by layer) one exchange for this round's
            // combine: the hottest Grace expert g for the coldest HBM expert h when ema[g] >= 2 ema[h] + 2048
            __shared__ unsigned long long k_hi[16], k_lo[16];
            const uint32_t t = hot[0];
            uint32_t* ema = hot + dsv41_hot::kEma;
            unsigned long long hi = 0ull, lo = ~0ull;
            if (tid < E_routed) {
                const uint32_t v = ema[tid] - (ema[tid] >> 6) + (c > 0 ? 1024u : 0u);
                ema[tid] = v;
                if (slot >= hbm_e) hi = ((unsigned long long)v << 32) | (unsigned long long)(0xFFFF - tid);
                else lo = ((unsigned long long)v << 32) | (unsigned long long)tid;
            }
            const int n_used = __syncthreads_count(c > 0);
            const int n_grace = __syncthreads_count(c > 0 && slot >= hbm_e);
            const bool plan = mode == 1 && period > 0 && ((t + (uint32_t)layer) % (uint32_t)period) == 0u;
            if (plan) {
                for (int o = 16; o > 0; o >>= 1) {
                    hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, o));
                    lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, o));
                }
                if (lane == 0) { k_hi[warp] = hi; k_lo[warp] = lo; }
                __syncthreads();
            }
            if (tid == 0) {
                unsigned long long* acc = reinterpret_cast<unsigned long long*>(hot + 24);
                acc[0] += 1ull;
                acc[1] += (unsigned long long)n_used;
                acc[2] += (unsigned long long)n_grace;
                hot[0] = t + 1u;
                if (plan) {
                    unsigned long long bh = 0ull, bl = ~0ull;
                    for (int w = 0; w < 16; ++w) { bh = max(bh, k_hi[w]); bl = min(bl, k_lo[w]); }
                    if (bh != 0ull && bl != ~0ull) {
                        const uint32_t vg = (uint32_t)(bh >> 32), vh = (uint32_t)(bl >> 32);
                        const int g = 0xFFFF - (int)(bh & 0xFFFFu), h = (int)(bl & 0xFFFFu);
                        if (vg >= 2u * vh + 2048u) {
                            hot[2] = (uint32_t)g; hot[3] = (uint32_t)h;
                            hot[4] = expert_slot[g]; hot[5] = expert_slot[h];
                            hot[1] = 1u;
                        }
                    }
                }
                if (stats) for (int k = 0; k < 4; ++k) stats[k] = acc[k];  // posted writes to the Grace-mapped mirror
            }
        }
    }
    dsv41_mxfp4::pdl_launch();
}

extern "C" __global__ void __launch_bounds__(512)
tf_dsv41_mxfp4_group_decode_split(const int* __restrict__ pick, int R, int slots, int top_k, int E_routed,
                                  const uint16_t* __restrict__ expert_slot, int hbm_e,
                                  int* __restrict__ active_ids, int* __restrict__ active_count,
                                  int* __restrict__ member_off, int* __restrict__ member_cnt, int* __restrict__ members) {
    group_decode_split_body<false>(pick, R, slots, top_k, E_routed, const_cast<uint16_t*>(expert_slot), hbm_e, active_ids,
                                   active_count, member_off, member_cnt, members, nullptr, nullptr, 0, 0, 0);
}

// TF_DS_HOT_SWAP: group_decode_split that first flips a completed exchange, then keeps the layer's use EMA and plans
// the next exchange (see dsv41_hot). Same grouping, same Grid / Block.
extern "C" __global__ void __launch_bounds__(512)
tf_dsv41_mxfp4_group_decode_split_hot(const int* __restrict__ pick, int R, int slots, int top_k, int E_routed,
                                      uint16_t* expert_slot, int hbm_e,
                                      int* __restrict__ active_ids, int* __restrict__ active_count,
                                      int* __restrict__ member_off, int* __restrict__ member_cnt, int* __restrict__ members,
                                      uint32_t* hot, unsigned long long* stats, int layer, int period, int mode) {
    group_decode_split_body<true>(pick, R, slots, top_k, E_routed, expert_slot, hbm_e, active_ids, active_count,
                                  member_off, member_cnt, members, hot, stats, layer, period, mode);
}

extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_mxfp4_group_count(const int* __restrict__ pick, int R, int slots, int top_k, int* __restrict__ counts) {
    const int e = blockIdx.x;
    const int P = R * top_k;
    int c = 0;
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int r = p / top_k;
        const int s = p - r * top_k;
        if (pick[r * slots + s] == e) c += 1;
    }
    for (int off = 16; off > 0; off >>= 1) c += __shfl_down_sync(0xffffffffu, c, off);
    __shared__ int sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = c;
    __syncthreads();
    if (threadIdx.x == 0) {
        int tot = 0;
        for (int i = 0; i < 8; ++i) tot += sm[i];
        counts[e] = tot;
    }
}

extern "C" __global__ void __launch_bounds__(32)
tf_dsv41_mxfp4_group_prefix(const int* __restrict__ counts, int E_routed, int* __restrict__ active_ids,
                            int* __restrict__ active_count, int* __restrict__ member_off, int* __restrict__ member_cnt,
                            int* __restrict__ expert_off) {
    if (threadIdx.x != 0) return;
    int u = 0, cur = 0;
    for (int e = 0; e < E_routed; ++e) {
        const int c = counts[e];
        expert_off[e] = cur;
        if (c > 0) {
            active_ids[u] = e;
            member_off[u] = cur;
            member_cnt[u] = c;
            cur += c;
            u += 1;
        }
    }
    active_count[0] = u;
}

__device__ __forceinline__ void group_prefix_split_one(const int* __restrict__ counts, int E_routed,
                                                       const uint16_t* __restrict__ expert_slot, int hbm_e,
                                                       int* __restrict__ active_ids, int* __restrict__ active_count,
                                                       int* __restrict__ member_off, int* __restrict__ member_cnt,
                                                       int* __restrict__ expert_off) {
    int cur = 0;
    int u_host = 0;
    for (int e = 0; e < E_routed; ++e) {
        const int c = counts[e];
        expert_off[e] = cur;
        cur += c;
        if (c > 0) {
            const int slot = expert_slot ? (int)expert_slot[e] : e;
            if (slot >= hbm_e) u_host += 1;
        }
    }
    int ih = 0;
    int id = u_host;
    for (int e = 0; e < E_routed; ++e) {
        const int c = counts[e];
        if (c > 0) {
            const int slot = expert_slot ? (int)expert_slot[e] : e;
            const int u_idx = (slot >= hbm_e) ? ih++ : id++;
            active_ids[u_idx] = slot;
            member_off[u_idx] = expert_off[e];
            member_cnt[u_idx] = c;
        }
    }
    active_count[0] = id;
}

extern "C" __global__ void __launch_bounds__(32)
tf_dsv41_mxfp4_group_prefix_split(const int* __restrict__ counts, int E_routed,
                                  const uint16_t* __restrict__ expert_slot, int hbm_e,
                                  int* __restrict__ active_ids, int* __restrict__ active_count,
                                  int* __restrict__ member_off, int* __restrict__ member_cnt,
                                  int* __restrict__ expert_off) {
    if (threadIdx.x != 0) return;
    group_prefix_split_one(counts, E_routed, expert_slot, hbm_e, active_ids, active_count, member_off, member_cnt,
                           expert_off);
}

// TF_DS_HOT_SWAP: group_prefix_split after flipping a completed exchange (a prompt chunk between decode rounds).
extern "C" __global__ void __launch_bounds__(32)
tf_dsv41_mxfp4_group_prefix_split_hot(const int* __restrict__ counts, int E_routed, uint16_t* expert_slot, int hbm_e,
                                      int* __restrict__ active_ids, int* __restrict__ active_count,
                                      int* __restrict__ member_off, int* __restrict__ member_cnt,
                                      int* __restrict__ expert_off, uint32_t* hot) {
    if (threadIdx.x != 0) return;
    dsv41_hot::flip(hot, expert_slot);
    group_prefix_split_one(counts, E_routed, expert_slot, hbm_e, active_ids, active_count, member_off, member_cnt,
                           expert_off);
}

extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_mxfp4_group_place(const int* __restrict__ pick, int R, int slots, int top_k,
                           const int* __restrict__ counts, const int* __restrict__ expert_off,
                           int* __restrict__ members) {
    const int e = blockIdx.x;
    if (counts[e] == 0) return;
    const int P = R * top_k;
    __shared__ int s_cnt[8];
    __shared__ int s_base;
    if (threadIdx.x == 0) s_base = expert_off[e];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int p0 = 0; p0 < P; p0 += 256) {
        const int p = p0 + threadIdx.x;
        int match = 0;
        if (p < P) {
            const int r = p / top_k;
            const int s = p - r * top_k;
            match = (pick[r * slots + s] == e) ? 1 : 0;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, match);
        const int w_off = __popc(mask & ((1u << lane) - 1u));
        if (lane == 31) s_cnt[warp] = w_off + match;
        __syncthreads();
        if (threadIdx.x == 0) {
            int sum = 0;
            for (int w = 0; w < 8; ++w) {
                const int v = s_cnt[w];
                s_cnt[w] = sum;
                sum += v;
            }
            const int old = s_base;
            s_base = old + sum;
            for (int w = 0; w < 8; ++w) s_cnt[w] += old;
        }
        __syncthreads();
        if (match) members[s_cnt[warp] + w_off] = p;
        __syncthreads();
    }
}

namespace dsv41_mxfp4 {

// --------------------------------------------------------------------------------------------------------------------
// 2. Routed MXFP4 Gate + Up + SwiGLU (K=128 LDG.E.128, BN=64, RT=1 or 2 -> zero spills!).
// --------------------------------------------------------------------------------------------------------------------
template <int RT>
__device__ __forceinline__ void routed_gate_up_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,
    const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,
    int D, int I, int P, int SK, float limit, int min_cnt,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members,
    float* __restrict__ z_gu, int* __restrict__ cnt_gu,
    __nv_bfloat16* __restrict__ xd) {
    const int u = blockIdx.x;
    pdl_wait();
    if (u >= active_count[0]) return;
    const int nb = blockIdx.y;
    const int sk = blockIdx.z;

    const int e = active_ids[u];
    const int first = member_off[u];
    const int cnt = member_cnt[u];
    if (cnt < min_cnt) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;

    const int col_base = nb * BN + warp * 16;
    const int KG = D >> 5;
    const int KG4 = D >> 7;
    const int c0 = (KG4 * sk) / SK;
    const int c1 = (KG4 * (sk + 1)) / SK;

    // 128 K-elements = 64 bytes = 4 uint4; thread t owns uint4 at offset t and scale at offset t
    const uint4* wc1[NTW];
    const uint8_t* ws1[NTW];
    const uint4* wc3[NTW];
    const uint8_t* ws3[NTW];
    const size_t e_row_base = (size_t)e * I + col_base + gq;
#pragma unroll
    for (int j = 0; j < NTW; ++j) {
        const size_t row = e_row_base + 8 * j;
        wc1[j] = reinterpret_cast<const uint4*>(w1_codes + row * (size_t)(D >> 1)) + t;
        ws1[j] = w1_scales + row * (size_t)KG + t;
        wc3[j] = reinterpret_cast<const uint4*>(w3_codes + row * (size_t)(D >> 1)) + t;
        ws3[j] = w3_scales + row * (size_t)KG + t;
    }

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const size_t stride_mat = (size_t)P * I;
    const size_t stride_sk = 2 * stride_mat;

    for (int r0 = 0; r0 < cnt; r0 += 16 * RT) {
        bool v[RT][2];
        int pr[RT][2];
        const uint4* xr[RT][2];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int idx = r0 + 16 * r + gq + 8 * h;
                v[r][h] = (idx < cnt);
                pr[r][h] = v[r][h] ? members[first + idx] : 0;
                const int tok_row = pr[r][h] / top_k;
                xr[r][h] = reinterpret_cast<const uint4*>(X + (size_t)tok_row * x_stride) + 4 * t;
            }
        }

        float acc1[RT][NTW][4];
        float acc3[RT][NTW][4];
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
                acc1[r][j][0] = acc1[r][j][1] = acc1[r][j][2] = acc1[r][j][3] = 0.f;
                acc3[r][j][0] = acc3[r][j][1] = acc3[r][j][2] = acc3[r][j][3] = 0.f;
            }

        for (int c = c0; c < c1; ++c) {
            uint4 w1_cur[NTW], w3_cur[NTW];
            uint32_t s1_cur[NTW], s3_cur[NTW];
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
                w1_cur[j] = ld_stream_u4(wc1[j] + 4 * c);
                s1_cur[j] = ue8m0_to_bf16x2(ld_stream_u8(ws1[j] + 4 * c));
                w3_cur[j] = ld_stream_u4(wc3[j] + 4 * c);
                s3_cur[j] = ue8m0_to_bf16x2(ld_stream_u8(ws3[j] + 4 * c));
            }
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                const uint4 xa0 = v[r][0] ? *(xr[r][0] + 16 * c)     : zero4;
                const uint4 xb0 = v[r][1] ? *(xr[r][1] + 16 * c)     : zero4;
                const uint4 xa1 = v[r][0] ? *(xr[r][0] + 16 * c + 1) : zero4;
                const uint4 xb1 = v[r][1] ? *(xr[r][1] + 16 * c + 1) : zero4;
                const uint4 xa2 = v[r][0] ? *(xr[r][0] + 16 * c + 2) : zero4;
                const uint4 xb2 = v[r][1] ? *(xr[r][1] + 16 * c + 2) : zero4;
                const uint4 xa3 = v[r][0] ? *(xr[r][0] + 16 * c + 3) : zero4;
                const uint4 xb3 = v[r][1] ? *(xr[r][1] + 16 * c + 3) : zero4;
#pragma unroll
                for (int j = 0; j < NTW; ++j) {
                    mma_mxfp4_32(acc1[r][j], xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w1_cur[j], s1_cur[j]);
                    mma_mxfp4_32(acc3[r][j], xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w3_cur[j], s3_cur[j]);
                }
            }
        }

        if (SK == 1) {
#pragma unroll
            for (int r = 0; r < RT; ++r) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (!v[r][h]) continue;
                    const size_t row_off = (size_t)pr[r][h] * I;
#pragma unroll
                    for (int j = 0; j < NTW; ++j) {
                        const int col = col_base + 8 * j + 2 * t;
                        const float o0 = swiglu_f32(acc1[r][j][2 * h], acc3[r][j][2 * h], limit);
                        const float o1 = swiglu_f32(acc1[r][j][2 * h + 1], acc3[r][j][2 * h + 1], limit);
                        *reinterpret_cast<__nv_bfloat162*>(xd + row_off + col) = __floats2bfloat162_rn(o0, o1);
                    }
                }
            }
        } else {
            float* z1 = z_gu + (size_t)sk * stride_sk;
            float* z3 = z1 + stride_mat;
#pragma unroll
            for (int r = 0; r < RT; ++r) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (!v[r][h]) continue;
                    const size_t row_off = (size_t)pr[r][h] * I;
#pragma unroll
                    for (int j = 0; j < NTW; ++j) {
                        const int col = col_base + 8 * j + 2 * t;
                        st_cg_f2(z1 + row_off + col, acc1[r][j][2 * h], acc1[r][j][2 * h + 1]);
                        st_cg_f2(z3 + row_off + col, acc3[r][j][2 * h], acc3[r][j][2 * h + 1]);
                    }
                }
            }
        }
    }

    if (SK > 1) {
        __shared__ int is_last;
        int* cptr = cnt_gu + u * gridDim.y + nb;
        fence_acq_rel_gpu();
        __syncthreads();
        if (tid == 0) {
            const int prev = atomic_add_acq_rel_gpu(cptr, 1);
            is_last = (prev == SK - 1) ? 1 : 0;
        }
        __syncthreads();
        if (!is_last) return;
        fence_acq_rel_gpu();

        // 128 threads -> 32 pairs x 4 rows in parallel!
        const int pair_idx = tid & 31;
        const int row_q = tid >> 5;
        const int col = nb * BN + 2 * pair_idx;
        for (int i = row_q; i < cnt; i += 4) {
            const int p = members[first + i];
            const size_t row_off = (size_t)p * I + col;
            float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
            for (int s = 0; s < SK; ++s) {
                const float* zp1 = z_gu + (size_t)s * stride_sk + row_off;
                const float2 vg = ld_cg_f2(zp1);
                const float2 vu = ld_cg_f2(zp1 + stride_mat);
                g0 += vg.x;
                g1 += vg.y;
                u0 += vu.x;
                u1 += vu.y;
            }
            const float o0 = swiglu_f32(g0, u0, limit);
            const float o1 = swiglu_f32(g1, u1, limit);
            *reinterpret_cast<__nv_bfloat162*>(xd + row_off) = __floats2bfloat162_rn(o0, o1);
        }
        __syncthreads();
        if (tid == 0) st_release_i32(cptr, 0);
    }
    pdl_launch();
}

// --------------------------------------------------------------------------------------------------------------------
// 3. Routed MXFP4 Down (w2): xd [P, I] bf16 -> y [P, D] fp32. (K=128 LDG.E.128, BN=64 -> 80 CTAs per expert!)
// --------------------------------------------------------------------------------------------------------------------
template <int RT>
__device__ __forceinline__ void routed_down_body(
    const __nv_bfloat16* __restrict__ xd,
    const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,
    int I, int D, int min_cnt,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members,
    float* __restrict__ y) {
    const int u = blockIdx.x;
    pdl_wait();
    if (u >= active_count[0]) return;
    const int nb = blockIdx.y;

    const int e = active_ids[u];
    const int first = member_off[u];
    const int cnt = member_cnt[u];
    if (cnt < min_cnt) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;

    const int col_base = nb * BN + warp * 16;
    const int KG = I >> 5;
    const int KG4 = I >> 7;

    const uint4* wc2[NTW];
    const uint8_t* ws2[NTW];
    const size_t e_row_base = (size_t)e * D + col_base + gq;
#pragma unroll
    for (int j = 0; j < NTW; ++j) {
        const size_t row = e_row_base + 8 * j;
        wc2[j] = reinterpret_cast<const uint4*>(w2_codes + row * (size_t)(I >> 1)) + t;
        ws2[j] = w2_scales + row * (size_t)KG + t;
    }

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int r0 = 0; r0 < cnt; r0 += 16 * RT) {
        bool v[RT][2];
        int pr[RT][2];
        const uint4* xr[RT][2];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int idx = r0 + 16 * r + gq + 8 * h;
                v[r][h] = (idx < cnt);
                pr[r][h] = v[r][h] ? members[first + idx] : 0;
                xr[r][h] = reinterpret_cast<const uint4*>(xd + (size_t)pr[r][h] * I) + 4 * t;
            }
        }

        float acc[RT][NTW][4];
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
                acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;

        uint4 w2_cur[NTW];
        uint32_t s2_cur[NTW];
        if (0 < KG4) {
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
                w2_cur[j] = ld_stream_u4(wc2[j]);
                s2_cur[j] = ue8m0_to_bf16x2(ld_stream_u8(ws2[j]));
            }
        }
        for (int c = 0; c < KG4; ++c) {
            uint4 w2_nxt[NTW];
            uint32_t s2_nxt[NTW];
            if (c + 1 < KG4) {
#pragma unroll
                for (int j = 0; j < NTW; ++j) {
                    w2_nxt[j] = ld_stream_u4(wc2[j] + 4 * (c + 1));
                    s2_nxt[j] = ue8m0_to_bf16x2(ld_stream_u8(ws2[j] + 4 * (c + 1)));
                }
            }
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                const uint4 xa0 = v[r][0] ? *(xr[r][0] + 16 * c)     : zero4;
                const uint4 xb0 = v[r][1] ? *(xr[r][1] + 16 * c)     : zero4;
                const uint4 xa1 = v[r][0] ? *(xr[r][0] + 16 * c + 1) : zero4;
                const uint4 xb1 = v[r][1] ? *(xr[r][1] + 16 * c + 1) : zero4;
                const uint4 xa2 = v[r][0] ? *(xr[r][0] + 16 * c + 2) : zero4;
                const uint4 xb2 = v[r][1] ? *(xr[r][1] + 16 * c + 2) : zero4;
                const uint4 xa3 = v[r][0] ? *(xr[r][0] + 16 * c + 3) : zero4;
                const uint4 xb3 = v[r][1] ? *(xr[r][1] + 16 * c + 3) : zero4;
#pragma unroll
                for (int j = 0; j < NTW; ++j) {
                    mma_mxfp4_32(acc[r][j], xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w2_cur[j], s2_cur[j]);
                }
            }
            if (c + 1 < KG4) {
#pragma unroll
                for (int j = 0; j < NTW; ++j) { w2_cur[j] = w2_nxt[j]; s2_cur[j] = s2_nxt[j]; }
            }
        }

#pragma unroll
        for (int r = 0; r < RT; ++r) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (!v[r][h]) continue;
                const size_t row_off = (size_t)pr[r][h] * D;
#pragma unroll
                for (int j = 0; j < NTW; ++j) {
                    const int col = col_base + 8 * j + 2 * t;
                    *reinterpret_cast<float2*>(y + row_off + col) =
                        make_float2(acc[r][j][2 * h], acc[r][j][2 * h + 1]);
                }
            }
        }
    }
    pdl_launch();
}

// --------------------------------------------------------------------------------------------------------------------
// 4. Shared FP8 Expert: fused gate+up+SwiGLU (K=128 LDG.E.128, BN=64, Split-K) -> xd_sh [R, I] bf16.
// --------------------------------------------------------------------------------------------------------------------
template <int RT>
__device__ __forceinline__ void shared_fp8_gu_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int R,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3,
    int D, int I, int SK, float limit,
    float* __restrict__ z_sh, int* __restrict__ cnt_sh,
    __nv_bfloat16* __restrict__ xd_sh) {
    const int nb = blockIdx.x;
    const int sk = blockIdx.y;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;

    const int col_base = nb * BN + warp * 16;
    const int KG = D >> 5;
    const int KG4 = D >> 7;
    const int c0 = (KG4 * sk) / SK;
    const int c1 = (KG4 * (sk + 1)) / SK;

    const uint8_t* s1_row = s1 + (size_t)(col_base >> 5) * KG + t;
    const uint8_t* s3_row = s3 + (size_t)(col_base >> 5) * KG + t;
    const uint4* w1_v[NTW];
    const uint4* w3_v[NTW];
#pragma unroll
    for (int j = 0; j < NTW; ++j) {
        const size_t n_idx = (size_t)col_base + 8 * j + gq;
        w1_v[j] = reinterpret_cast<const uint4*>(w1 + n_idx * D) + 2 * t;
        w3_v[j] = reinterpret_cast<const uint4*>(w3 + n_idx * D) + 2 * t;
    }

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const size_t stride_mat = (size_t)R * I;
    const size_t stride_sk = 2 * stride_mat;
    pdl_wait();

    for (int m0 = 0; m0 < R; m0 += 16 * RT) {
        bool v[RT][2];
        const uint4* xr[RT][2];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + 16 * r + gq + 8 * h;
                v[r][h] = (row < R);
                xr[r][h] = reinterpret_cast<const uint4*>(X + (size_t)(v[r][h] ? row : 0) * x_stride) + 4 * t;
            }
        }

        float acc1[RT][NTW][4];
        float acc3[RT][NTW][4];
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
                acc1[r][j][0] = acc1[r][j][1] = acc1[r][j][2] = acc1[r][j][3] = 0.f;
                acc3[r][j][0] = acc3[r][j][1] = acc3[r][j][2] = acc3[r][j][3] = 0.f;
            }

        for (int c = c0; c < c1; ++c) {
            const uint32_t sc1 = ue8m0_to_bf16x2(ld_stream_u8(s1_row + 4 * c));
            const uint32_t sc3 = ue8m0_to_bf16x2(ld_stream_u8(s3_row + 4 * c));
            uint4 b10[NTW], b11[NTW], b30[NTW], b31[NTW];
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
                b10[j] = ld_stream_u4(w1_v[j] + 8 * c);
                b11[j] = ld_stream_u4(w1_v[j] + 8 * c + 1);
                b30[j] = ld_stream_u4(w3_v[j] + 8 * c);
                b31[j] = ld_stream_u4(w3_v[j] + 8 * c + 1);
            }
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                const uint4 xa0 = v[r][0] ? *(xr[r][0] + 16 * c)     : zero4;
                const uint4 xb0 = v[r][1] ? *(xr[r][1] + 16 * c)     : zero4;
                const uint4 xa1 = v[r][0] ? *(xr[r][0] + 16 * c + 1) : zero4;
                const uint4 xb1 = v[r][1] ? *(xr[r][1] + 16 * c + 1) : zero4;
#pragma unroll
                for (int j = 0; j < NTW; ++j) {
                    mma_fp8_16(acc1[r][j], xa0, xa1, xb0, xb1, b10[j], sc1);
                    mma_fp8_16(acc3[r][j], xa0, xa1, xb0, xb1, b30[j], sc3);
                }
                const uint4 xa2 = v[r][0] ? *(xr[r][0] + 16 * c + 2) : zero4;
                const uint4 xb2 = v[r][1] ? *(xr[r][1] + 16 * c + 2) : zero4;
                const uint4 xa3 = v[r][0] ? *(xr[r][0] + 16 * c + 3) : zero4;
                const uint4 xb3 = v[r][1] ? *(xr[r][1] + 16 * c + 3) : zero4;
#pragma unroll
                for (int j = 0; j < NTW; ++j) {
                    mma_fp8_16(acc1[r][j], xa2, xa3, xb2, xb3, b11[j], sc1);
                    mma_fp8_16(acc3[r][j], xa2, xa3, xb2, xb3, b31[j], sc3);
                }
            }
        }

        if (SK == 1) {
#pragma unroll
            for (int r = 0; r < RT; ++r) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (!v[r][h]) continue;
                    const size_t row_off = (size_t)(m0 + 16 * r + gq + 8 * h) * I;
#pragma unroll
                    for (int j = 0; j < NTW; ++j) {
                        const int col = col_base + 8 * j + 2 * t;
                        const float o0 = swiglu_f32(acc1[r][j][2 * h], acc3[r][j][2 * h], limit);
                        const float o1 = swiglu_f32(acc1[r][j][2 * h + 1], acc3[r][j][2 * h + 1], limit);
                        *reinterpret_cast<__nv_bfloat162*>(xd_sh + row_off + col) = __floats2bfloat162_rn(o0, o1);
                    }
                }
            }
        } else {
            float* z1 = z_sh + (size_t)sk * stride_sk;
            float* z3 = z1 + stride_mat;
#pragma unroll
            for (int r = 0; r < RT; ++r) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    if (!v[r][h]) continue;
                    const size_t row_off = (size_t)(m0 + 16 * r + gq + 8 * h) * I;
#pragma unroll
                    for (int j = 0; j < NTW; ++j) {
                        const int col = col_base + 8 * j + 2 * t;
                        st_cg_f2(z1 + row_off + col, acc1[r][j][2 * h], acc1[r][j][2 * h + 1]);
                        st_cg_f2(z3 + row_off + col, acc3[r][j][2 * h], acc3[r][j][2 * h + 1]);
                    }
                }
            }
        }
    }

    if (SK > 1) {
        __shared__ int is_last;
        int* cptr = cnt_sh + nb;
        fence_acq_rel_gpu();
        __syncthreads();
        if (tid == 0) {
            const int prev = atomic_add_acq_rel_gpu(cptr, 1);
            is_last = (prev == SK - 1) ? 1 : 0;
        }
        __syncthreads();
        if (!is_last) return;
        fence_acq_rel_gpu();

        const int pair_idx = tid & 31;
        const int row_q = tid >> 5;
        const int col = nb * BN + 2 * pair_idx;
        for (int row = row_q; row < R; row += 4) {
            const size_t row_off = (size_t)row * I + col;
            float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
            for (int s = 0; s < SK; ++s) {
                const float* zp1 = z_sh + (size_t)s * stride_sk + row_off;
                const float2 vg = ld_cg_f2(zp1);
                const float2 vu = ld_cg_f2(zp1 + stride_mat);
                g0 += vg.x;
                g1 += vg.y;
                u0 += vu.x;
                u1 += vu.y;
            }
            const float o0 = swiglu_f32(g0, u0, limit);
            const float o1 = swiglu_f32(g1, u1, limit);
            *reinterpret_cast<__nv_bfloat162*>(xd_sh + row_off) = __floats2bfloat162_rn(o0, o1);
        }
        __syncthreads();
        if (tid == 0) st_release_i32(cptr, 0);
    }
    pdl_launch();
}

// Lean BN=32 (4 warps x 8 cols = 1 FP8 scale block, 128 threads/CTA) shared FP8 gate+up+SwiGLU.
// Scales w1 & w3 ONCE per K-block (eliminating RTx redundant dequants) and halves register pressure vs NTW=2!
template <int RT, bool HALF_M>
__device__ __forceinline__ void shared_fp8_gu_bn32_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int R,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3,
    int D, int I, int SK, float limit,
    float* __restrict__ z_sh, int* __restrict__ cnt_sh,
    __nv_bfloat16* __restrict__ xd_sh) {
    const int nb = blockIdx.x;
    const int sk = blockIdx.y;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;

    const int cta_col = nb * 32;
    const int col_base = cta_col + warp * 8;
    const int KG = D >> 5;
    const int KG4 = D >> 7;
    const int c0 = (KG4 * sk) / SK;
    const int c1 = (KG4 * (sk + 1)) / SK;

    const uint8_t* s1_row = s1 + (size_t)(cta_col >> 5) * KG + t;
    const uint8_t* s3_row = s3 + (size_t)(cta_col >> 5) * KG + t;
    const size_t n_idx = (size_t)col_base + gq;
    const uint4* w1_v = reinterpret_cast<const uint4*>(w1 + n_idx * D) + 2 * t;
    const uint4* w3_v = reinterpret_cast<const uint4*>(w3 + n_idx * D) + 2 * t;

    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const size_t stride_mat = (size_t)R * I;
    const size_t stride_sk = 2 * stride_mat;
    const int m_step = HALF_M ? 8 : (16 * RT);
    pdl_wait();

    for (int m0 = 0; m0 < R; m0 += m_step) {
        bool va[RT], vb[RT];
        const uint4* xra[RT];
        const uint4* xrb[RT];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const int ra = m0 + (HALF_M ? 0 : 16 * r) + gq;
            va[r] = (ra < R);
            xra[r] = reinterpret_cast<const uint4*>(X + (size_t)(va[r] ? ra : 0) * x_stride) + 4 * t;
            if constexpr (!HALF_M) {
                const int rb = m0 + 16 * r + gq + 8;
                vb[r] = (rb < R);
                xrb[r] = reinterpret_cast<const uint4*>(X + (size_t)(vb[r] ? rb : 0) * x_stride) + 4 * t;
            } else {
                vb[r] = false;
                xrb[r] = nullptr;
            }
        }

        float acc1[RT][4];
        float acc3[RT][4];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            acc1[r][0] = acc1[r][1] = acc1[r][2] = acc1[r][3] = 0.f;
            acc3[r][0] = acc3[r][1] = acc3[r][2] = acc3[r][3] = 0.f;
        }

        if (c0 < c1) {
            uint4 w1_0 = ld_stream_u4(w1_v + 8 * c0);
            uint4 w1_1 = ld_stream_u4(w1_v + 8 * c0 + 1);
            uint4 w3_0 = ld_stream_u4(w3_v + 8 * c0);
            uint4 w3_1 = ld_stream_u4(w3_v + 8 * c0 + 1);
            uint32_t sc1 = ue8m0_to_bf16x2(ld_stream_u8(s1_row + 4 * c0));
            uint32_t sc3 = ue8m0_to_bf16x2(ld_stream_u8(s3_row + 4 * c0));
            for (int c = c0; c < c1; ++c) {
                uint4 w1_0n, w1_1n, w3_0n, w3_1n;
                uint32_t sc1n = 0, sc3n = 0;
                if (c + 1 < c1) {
                    w1_0n = ld_stream_u4(w1_v + 8 * (c + 1));
                    w1_1n = ld_stream_u4(w1_v + 8 * (c + 1) + 1);
                    w3_0n = ld_stream_u4(w3_v + 8 * (c + 1));
                    w3_1n = ld_stream_u4(w3_v + 8 * (c + 1) + 1);
                    sc1n = ue8m0_to_bf16x2(ld_stream_u8(s1_row + 4 * (c + 1)));
                    sc3n = ue8m0_to_bf16x2(ld_stream_u8(s3_row + 4 * (c + 1)));
                }
                const uint32_t g00 = mul2(e4m3x2_to_bf16x2(w1_0.x), sc1), g01 = mul2(e4m3x2_to_bf16x2(w1_0.x >> 16), sc1);
                const uint32_t g02 = mul2(e4m3x2_to_bf16x2(w1_0.y), sc1), g03 = mul2(e4m3x2_to_bf16x2(w1_0.y >> 16), sc1);
                const uint32_t g04 = mul2(e4m3x2_to_bf16x2(w1_0.z), sc1), g05 = mul2(e4m3x2_to_bf16x2(w1_0.z >> 16), sc1);
                const uint32_t g06 = mul2(e4m3x2_to_bf16x2(w1_0.w), sc1), g07 = mul2(e4m3x2_to_bf16x2(w1_0.w >> 16), sc1);
                const uint32_t u00 = mul2(e4m3x2_to_bf16x2(w3_0.x), sc3), u01 = mul2(e4m3x2_to_bf16x2(w3_0.x >> 16), sc3);
                const uint32_t u02 = mul2(e4m3x2_to_bf16x2(w3_0.y), sc3), u03 = mul2(e4m3x2_to_bf16x2(w3_0.y >> 16), sc3);
                const uint32_t u04 = mul2(e4m3x2_to_bf16x2(w3_0.z), sc3), u05 = mul2(e4m3x2_to_bf16x2(w3_0.z >> 16), sc3);
                const uint32_t u06 = mul2(e4m3x2_to_bf16x2(w3_0.w), sc3), u07 = mul2(e4m3x2_to_bf16x2(w3_0.w >> 16), sc3);
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const uint4 xa0 = va[r] ? __ldg(xra[r] + 16 * c)     : zero4;
                    const uint4 xa1 = va[r] ? __ldg(xra[r] + 16 * c + 1) : zero4;
                    if constexpr (HALF_M) {
                        mma_m16n8k16(acc1[r], xa0.x, 0u, xa0.y, 0u, g00, g01);
                        mma_m16n8k16(acc1[r], xa0.z, 0u, xa0.w, 0u, g02, g03);
                        mma_m16n8k16(acc1[r], xa1.x, 0u, xa1.y, 0u, g04, g05);
                        mma_m16n8k16(acc1[r], xa1.z, 0u, xa1.w, 0u, g06, g07);
                        mma_m16n8k16(acc3[r], xa0.x, 0u, xa0.y, 0u, u00, u01);
                        mma_m16n8k16(acc3[r], xa0.z, 0u, xa0.w, 0u, u02, u03);
                        mma_m16n8k16(acc3[r], xa1.x, 0u, xa1.y, 0u, u04, u05);
                        mma_m16n8k16(acc3[r], xa1.z, 0u, xa1.w, 0u, u06, u07);
                    } else {
                        const uint4 xb0 = vb[r] ? __ldg(xrb[r] + 16 * c)     : zero4;
                        const uint4 xb1 = vb[r] ? __ldg(xrb[r] + 16 * c + 1) : zero4;
                        mma_m16n8k16(acc1[r], xa0.x, xb0.x, xa0.y, xb0.y, g00, g01);
                        mma_m16n8k16(acc1[r], xa0.z, xb0.z, xa0.w, xb0.w, g02, g03);
                        mma_m16n8k16(acc1[r], xa1.x, xb1.x, xa1.y, xb1.y, g04, g05);
                        mma_m16n8k16(acc1[r], xa1.z, xb1.z, xa1.w, xb1.w, g06, g07);
                        mma_m16n8k16(acc3[r], xa0.x, xb0.x, xa0.y, xb0.y, u00, u01);
                        mma_m16n8k16(acc3[r], xa0.z, xb0.z, xa0.w, xb0.w, u02, u03);
                        mma_m16n8k16(acc3[r], xa1.x, xb1.x, xa1.y, xb1.y, u04, u05);
                        mma_m16n8k16(acc3[r], xa1.z, xb1.z, xa1.w, xb1.w, u06, u07);
                    }
                }
                const uint32_t g10 = mul2(e4m3x2_to_bf16x2(w1_1.x), sc1), g11 = mul2(e4m3x2_to_bf16x2(w1_1.x >> 16), sc1);
                const uint32_t g12 = mul2(e4m3x2_to_bf16x2(w1_1.y), sc1), g13 = mul2(e4m3x2_to_bf16x2(w1_1.y >> 16), sc1);
                const uint32_t g14 = mul2(e4m3x2_to_bf16x2(w1_1.z), sc1), g15 = mul2(e4m3x2_to_bf16x2(w1_1.z >> 16), sc1);
                const uint32_t g16 = mul2(e4m3x2_to_bf16x2(w1_1.w), sc1), g17 = mul2(e4m3x2_to_bf16x2(w1_1.w >> 16), sc1);
                const uint32_t u10 = mul2(e4m3x2_to_bf16x2(w3_1.x), sc3), u11 = mul2(e4m3x2_to_bf16x2(w3_1.x >> 16), sc3);
                const uint32_t u12 = mul2(e4m3x2_to_bf16x2(w3_1.y), sc3), u13 = mul2(e4m3x2_to_bf16x2(w3_1.y >> 16), sc3);
                const uint32_t u14 = mul2(e4m3x2_to_bf16x2(w3_1.z), sc3), u15 = mul2(e4m3x2_to_bf16x2(w3_1.z >> 16), sc3);
                const uint32_t u16 = mul2(e4m3x2_to_bf16x2(w3_1.w), sc3), u17 = mul2(e4m3x2_to_bf16x2(w3_1.w >> 16), sc3);
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const uint4 xa2 = va[r] ? __ldg(xra[r] + 16 * c + 2) : zero4;
                    const uint4 xa3 = va[r] ? __ldg(xra[r] + 16 * c + 3) : zero4;
                    if constexpr (HALF_M) {
                        mma_m16n8k16(acc1[r], xa2.x, 0u, xa2.y, 0u, g10, g11);
                        mma_m16n8k16(acc1[r], xa2.z, 0u, xa2.w, 0u, g12, g13);
                        mma_m16n8k16(acc1[r], xa3.x, 0u, xa3.y, 0u, g14, g15);
                        mma_m16n8k16(acc1[r], xa3.z, 0u, xa3.w, 0u, g16, g17);
                        mma_m16n8k16(acc3[r], xa2.x, 0u, xa2.y, 0u, u10, u11);
                        mma_m16n8k16(acc3[r], xa2.z, 0u, xa2.w, 0u, u12, u13);
                        mma_m16n8k16(acc3[r], xa3.x, 0u, xa3.y, 0u, u14, u15);
                        mma_m16n8k16(acc3[r], xa3.z, 0u, xa3.w, 0u, u16, u17);
                    } else {
                        const uint4 xb2 = vb[r] ? __ldg(xrb[r] + 16 * c + 2) : zero4;
                        const uint4 xb3 = vb[r] ? __ldg(xrb[r] + 16 * c + 3) : zero4;
                        mma_m16n8k16(acc1[r], xa2.x, xb2.x, xa2.y, xb2.y, g10, g11);
                        mma_m16n8k16(acc1[r], xa2.z, xb2.z, xa2.w, xb2.w, g12, g13);
                        mma_m16n8k16(acc1[r], xa3.x, xb3.x, xa3.y, xb3.y, g14, g15);
                        mma_m16n8k16(acc1[r], xa3.z, xb3.z, xa3.w, xb3.w, g16, g17);
                        mma_m16n8k16(acc3[r], xa2.x, xb2.x, xa2.y, xb2.y, u10, u11);
                        mma_m16n8k16(acc3[r], xa2.z, xb2.z, xa2.w, xb2.w, u12, u13);
                        mma_m16n8k16(acc3[r], xa3.x, xb3.x, xa3.y, xb3.y, u14, u15);
                        mma_m16n8k16(acc3[r], xa3.z, xb3.z, xa3.w, xb3.w, u16, u17);
                    }
                }
                w1_0 = w1_0n; w1_1 = w1_1n; w3_0 = w3_0n; w3_1 = w3_1n; sc1 = sc1n; sc3 = sc3n;
            }
        }

        const int col = col_base + 2 * t;
        if (SK == 1) {
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                if (va[r]) {
                    const size_t ro = (size_t)(m0 + (HALF_M ? 0 : 16 * r) + gq) * I + col;
                    *reinterpret_cast<__nv_bfloat162*>(xd_sh + ro) = __floats2bfloat162_rn(
                        swiglu_f32(acc1[r][0], acc3[r][0], limit), swiglu_f32(acc1[r][1], acc3[r][1], limit));
                }
                if constexpr (!HALF_M) {
                    if (vb[r]) {
                        const size_t ro = (size_t)(m0 + 16 * r + gq + 8) * I + col;
                        *reinterpret_cast<__nv_bfloat162*>(xd_sh + ro) = __floats2bfloat162_rn(
                            swiglu_f32(acc1[r][2], acc3[r][2], limit), swiglu_f32(acc1[r][3], acc3[r][3], limit));
                    }
                }
            }
        } else {
            float* z1 = z_sh + (size_t)sk * stride_sk;
            float* z3 = z1 + stride_mat;
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                if (va[r]) {
                    const size_t ro = (size_t)(m0 + (HALF_M ? 0 : 16 * r) + gq) * I + col;
                    st_cg_f2(z1 + ro, acc1[r][0], acc1[r][1]);
                    st_cg_f2(z3 + ro, acc3[r][0], acc3[r][1]);
                }
                if constexpr (!HALF_M) {
                    if (vb[r]) {
                        const size_t ro = (size_t)(m0 + 16 * r + gq + 8) * I + col;
                        st_cg_f2(z1 + ro, acc1[r][2], acc1[r][3]);
                        st_cg_f2(z3 + ro, acc3[r][2], acc3[r][3]);
                    }
                }
            }
        }
    }

    if (SK > 1) {
        __shared__ int is_last;
        int* cptr = cnt_sh + nb;
        fence_acq_rel_gpu();
        __syncthreads();
        if (tid == 0) {
            const int prev = atomic_add_acq_rel_gpu(cptr, 1);
            is_last = (prev == SK - 1) ? 1 : 0;
        }
        __syncthreads();
        if (!is_last) return;
        fence_acq_rel_gpu();

        const int pair_idx = tid & 15;
        const int row_q = tid >> 4;
        const int col = nb * 32 + 2 * pair_idx;
        for (int row = row_q; row < R; row += 8) {
            const size_t row_off = (size_t)row * I + col;
            float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
            for (int s = 0; s < SK; ++s) {
                const float* zp1 = z_sh + (size_t)s * stride_sk + row_off;
                const float2 vg = ld_cg_f2(zp1);
                const float2 vu = ld_cg_f2(zp1 + stride_mat);
                g0 += vg.x;
                g1 += vg.y;
                u0 += vu.x;
                u1 += vu.y;
            }
            const float o0 = swiglu_f32(g0, u0, limit);
            const float o1 = swiglu_f32(g1, u1, limit);
            *reinterpret_cast<__nv_bfloat162*>(xd_sh + row_off) = __floats2bfloat162_rn(o0, o1);
        }
        __syncthreads();
        if (tid == 0) st_release_i32(cptr, 0);
    }
    pdl_launch();
}

}  // namespace dsv41_mxfp4

#define DEF_GU(NAME, RT)                                                                                              \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                           \
        const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,                                                 \
        const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,                                  \
        const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,                                  \
        int D, int I, int P, int SK, float limit, int min_cnt,                                                        \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members,                                                                              \
        float* __restrict__ z_gu, int* __restrict__ cnt_gu,                                                           \
        __nv_bfloat16* __restrict__ xd) {                                                                             \
        dsv41_mxfp4::routed_gate_up_body<RT>(X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales, D, I, P,   \
                                             SK, limit, min_cnt, active_ids, active_count, member_off, member_cnt,    \
                                             members, z_gu, cnt_gu, xd);                                              \
    }

DEF_GU(tf_dsv41_mxfp4_gu_r1, 1)
DEF_GU(tf_dsv41_mxfp4_gu_r2, 2)

#define DEF_DN(NAME, RT)                                                                                              \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                           \
        const __nv_bfloat16* __restrict__ xd,                                                                         \
        const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,                                  \
        int I, int D, int min_cnt,                                                                                    \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members,                                                                              \
        float* __restrict__ y) {                                                                                      \
        dsv41_mxfp4::routed_down_body<RT>(xd, w2_codes, w2_scales, I, D, min_cnt, active_ids, active_count,           \
                                          member_off, member_cnt, members, y);                                        \
    }

DEF_DN(tf_dsv41_mxfp4_dn_r1, 1)
DEF_DN(tf_dsv41_mxfp4_dn_r2, 2)

// Dedicated ~72-reg (gu) and ~42-reg (dn) BN=32 HALF_M (no xb!) 100% FP32 MMA kernels for decode (R <= 64).
// 4 warps x 8 cols = 32 cols/CTA -> 2x more CTAs/SM, 2x higher occupancy, double-buffered weight prefetch,
// and bit-for-bit identical FP32 MMA arithmetic across R=1 (D0), R=4..6 (D1), and R=32..64 (C16)!
extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_mxfp4_gu_m8(
    const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,
    const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,
    int D, int I, float limit,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members,
    __nv_bfloat16* __restrict__ xd) {
    const int u = blockIdx.x;
    dsv41_mxfp4::pdl_wait();
    if (u >= active_count[0]) return;
    const int cnt = member_cnt[u];
    if (cnt <= 0) return;

    const int e = active_ids[u];
    const int first = member_off[u];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;
    const int col_base = blockIdx.y * 32 + warp * 8;
    const int KG = D >> 5;
    const int KG4 = D >> 7;
    const size_t row = (size_t)e * I + col_base + gq;
    const uint4* wc1 = reinterpret_cast<const uint4*>(w1_codes + row * (size_t)(D >> 1)) + t;
    const uint8_t* ws1 = w1_scales + row * (size_t)KG + t;
    const uint4* wc3 = reinterpret_cast<const uint4*>(w3_codes + row * (size_t)(D >> 1)) + t;
    const uint8_t* ws3 = w3_scales + row * (size_t)KG + t;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int r0 = 0; r0 < cnt; r0 += 8) {
        const bool v0 = (r0 + gq < cnt);
        const int pr0 = v0 ? members[first + r0 + gq] : 0;
        const uint4* xr0 = reinterpret_cast<const uint4*>(X + (size_t)(pr0 / top_k) * x_stride) + 4 * t;
        float a1[4] = {0.f, 0.f, 0.f, 0.f};
        float a3[4] = {0.f, 0.f, 0.f, 0.f};

        uint4 w1 = ld_stream_u4(wc1);
        uint32_t s1 = dsv41_mxfp4::ue8m0_to_bf16x2(ld_stream_u8(ws1));
        uint4 w3 = ld_stream_u4(wc3);
        uint32_t s3 = dsv41_mxfp4::ue8m0_to_bf16x2(ld_stream_u8(ws3));
        for (int c = 0; c < KG4; ++c) {
            uint4 w1n, w3n;
            uint32_t s1n = 0, s3n = 0;
            if (c + 1 < KG4) {
                w1n = ld_stream_u4(wc1 + 4 * (c + 1));
                s1n = dsv41_mxfp4::ue8m0_to_bf16x2(ld_stream_u8(ws1 + 4 * (c + 1)));
                w3n = ld_stream_u4(wc3 + 4 * (c + 1));
                s3n = dsv41_mxfp4::ue8m0_to_bf16x2(ld_stream_u8(ws3 + 4 * (c + 1)));
            }
            const uint4 x0 = v0 ? __ldg(xr0 + 16 * c)     : zero4;
            const uint4 x1 = v0 ? __ldg(xr0 + 16 * c + 1) : zero4;
            const uint4 x2 = v0 ? __ldg(xr0 + 16 * c + 2) : zero4;
            const uint4 x3 = v0 ? __ldg(xr0 + 16 * c + 3) : zero4;
            dsv41_mxfp4::mma_mxfp4_32(a1, x0, x1, x2, x3, zero4, zero4, zero4, zero4, w1, s1);
            dsv41_mxfp4::mma_mxfp4_32(a3, x0, x1, x2, x3, zero4, zero4, zero4, zero4, w3, s3);
            w1 = w1n; s1 = s1n; w3 = w3n; s3 = s3n;
        }
        if (v0) {
            const float o0 = dsv41_mxfp4::swiglu_f32(a1[0], a3[0], limit);
            const float o1 = dsv41_mxfp4::swiglu_f32(a1[1], a3[1], limit);
            *reinterpret_cast<__nv_bfloat162*>(xd + (size_t)pr0 * I + col_base + 2 * t) =
                __floats2bfloat162_rn(o0, o1);
        }
    }
    dsv41_mxfp4::pdl_launch();
}

extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_mxfp4_dn_m8(
    const __nv_bfloat16* __restrict__ xd,
    const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,
    int I, int D,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members,
    float* __restrict__ y) {
    const int u = blockIdx.x;
    dsv41_mxfp4::pdl_wait();
    if (u >= active_count[0]) return;
    const int cnt = member_cnt[u];
    if (cnt <= 0) return;

    const int e = active_ids[u];
    const int first = member_off[u];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;
    const int col_base = blockIdx.y * 32 + warp * 8;
    const int KG = I >> 5;
    const int KG4 = I >> 7;
    const size_t row = (size_t)e * D + col_base + gq;
    const uint4* wc2 = reinterpret_cast<const uint4*>(w2_codes + row * (size_t)(I >> 1)) + t;
    const uint8_t* ws2 = w2_scales + row * (size_t)KG + t;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int r0 = 0; r0 < cnt; r0 += 8) {
        const bool v0 = (r0 + gq < cnt);
        const int pr0 = v0 ? members[first + r0 + gq] : 0;
        const uint4* xr0 = reinterpret_cast<const uint4*>(xd + (size_t)pr0 * I) + 4 * t;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};

        uint4 w2 = ld_stream_u4(wc2);
        uint32_t s2 = dsv41_mxfp4::ue8m0_to_bf16x2(ld_stream_u8(ws2));
        for (int c = 0; c < KG4; ++c) {
            uint4 w2n;
            uint32_t s2n = 0;
            if (c + 1 < KG4) {
                w2n = ld_stream_u4(wc2 + 4 * (c + 1));
                s2n = dsv41_mxfp4::ue8m0_to_bf16x2(ld_stream_u8(ws2 + 4 * (c + 1)));
            }
            const uint4 x0 = v0 ? __ldg(xr0 + 16 * c)     : zero4;
            const uint4 x1 = v0 ? __ldg(xr0 + 16 * c + 1) : zero4;
            const uint4 x2 = v0 ? __ldg(xr0 + 16 * c + 2) : zero4;
            const uint4 x3 = v0 ? __ldg(xr0 + 16 * c + 3) : zero4;
            dsv41_mxfp4::mma_mxfp4_32(acc, x0, x1, x2, x3, zero4, zero4, zero4, zero4, w2, s2);
            w2 = w2n; s2 = s2n;
        }
        if (v0) *reinterpret_cast<float2*>(y + (size_t)pr0 * D + col_base + 2 * t) = make_float2(acc[0], acc[1]);
    }
    dsv41_mxfp4::pdl_launch();
}

// 4x32 = 128 cols/CTA HALF_M FP32 MMA down-projection (0 spills, 4x fewer X reads, bit-exact with dn_m8!).
// Grid: (maxu, D/128), Block: 128. Cuts R=16..64 routed down latency by 30-35% vs dn_m16 on GB300.
extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_mxfp4_dn_m8_n4(
    const __nv_bfloat16* __restrict__ xd,
    const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,
    int I, int D,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members,
    float* __restrict__ y) {
    const int u = blockIdx.x;
    dsv41_mxfp4::pdl_wait();
    if (u >= active_count[0]) return;
    const int cnt = member_cnt[u];
    if (cnt <= 0) return;

    const int e = active_ids[u];
    const int first = member_off[u];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;
    const int KG = I >> 5;
    const int KG4 = I >> 7;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int col0 = blockIdx.y * 128 + warp * 8;
    const size_t base_row = (size_t)e * D + col0 + gq;
    const size_t stride_c = 32ULL * (size_t)(I >> 1);
    const size_t stride_s = 32ULL * (size_t)KG;
    const uint8_t* wc_base = w2_codes + base_row * (size_t)(I >> 1);
    const uint8_t* ws_base = w2_scales + base_row * (size_t)KG;

    for (int r0 = 0; r0 < cnt; r0 += 8) {
        const bool v0 = (r0 + gq < cnt);
        const int pr0 = v0 ? members[first + r0 + gq] : 0;
        const uint4* xr0 = reinterpret_cast<const uint4*>(xd + (size_t)pr0 * I) + 4 * t;
        float acc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

        for (int c = 0; c < KG4; ++c) {
            const uint4 x0 = v0 ? __ldg(xr0 + 16 * c)     : zero4;
            const uint4 x1 = v0 ? __ldg(xr0 + 16 * c + 1) : zero4;
            const uint4 x2 = v0 ? __ldg(xr0 + 16 * c + 2) : zero4;
            const uint4 x3 = v0 ? __ldg(xr0 + 16 * c + 3) : zero4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint4* wc = reinterpret_cast<const uint4*>(wc_base + j * stride_c) + t;
                const uint8_t* ws = ws_base + j * stride_s + t;
                const uint4 w2 = ld_stream_u4(wc + 4 * c);
                const uint32_t s2 = dsv41_mxfp4::ue8m0_to_bf16x2(ld_stream_u8(ws + 4 * c));
                dsv41_mxfp4::mma_mxfp4_32(acc[j], x0, x1, x2, x3, zero4, zero4, zero4, zero4, w2, s2);
            }
        }
        if (v0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                *reinterpret_cast<float2*>(y + (size_t)pr0 * D + col0 + j * 32 + 2 * t) =
                    make_float2(acc[j][0], acc[j][1]);
            }
        }
    }
    dsv41_mxfp4::pdl_launch();
}

extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_mxfp4_gu_m16(
    const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,
    const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,
    int D, int I, float limit,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members,
    __nv_bfloat16* __restrict__ xd) {
    const int u = blockIdx.x;
    dsv41_mxfp4::pdl_wait();
    if (u >= active_count[0]) return;
    const int cnt = member_cnt[u];
    if (cnt <= 0) return;

    const int e = active_ids[u];
    const int first = member_off[u];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;
    const int col_base = blockIdx.y * 32 + warp * 8;
    const int KG = D >> 5;
    const int KG4 = D >> 7;
    const size_t row = (size_t)e * I + col_base + gq;
    const uint4* wc1 = reinterpret_cast<const uint4*>(w1_codes + row * (size_t)(D >> 1)) + t;
    const uint8_t* ws1 = w1_scales + row * (size_t)KG + t;
    const uint4* wc3 = reinterpret_cast<const uint4*>(w3_codes + row * (size_t)(D >> 1)) + t;
    const uint8_t* ws3 = w3_scales + row * (size_t)KG + t;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int r0 = 0; r0 < cnt; r0 += 16) {
        const bool v0 = (r0 + gq < cnt);
        const bool v1 = (r0 + gq + 8 < cnt);
        const int pr0 = v0 ? members[first + r0 + gq] : 0;
        const int pr1 = v1 ? members[first + r0 + gq + 8] : 0;
        const uint4* xr0 = reinterpret_cast<const uint4*>(X + (size_t)(pr0 / top_k) * x_stride) + 4 * t;
        const uint4* xr1 = reinterpret_cast<const uint4*>(X + (size_t)(pr1 / top_k) * x_stride) + 4 * t;
        float a1[4] = {0.f, 0.f, 0.f, 0.f};
        float a3[4] = {0.f, 0.f, 0.f, 0.f};

        uint4 w1 = ld_stream_u4(wc1);
        uint32_t s1 = dsv41_mxfp4::ue8m0_to_bf16x2(ld_stream_u8(ws1));
        uint4 w3 = ld_stream_u4(wc3);
        uint32_t s3 = dsv41_mxfp4::ue8m0_to_bf16x2(ld_stream_u8(ws3));
        for (int c = 0; c < KG4; ++c) {
            uint4 w1n, w3n;
            uint32_t s1n = 0, s3n = 0;
            if (c + 1 < KG4) {
                w1n = ld_stream_u4(wc1 + 4 * (c + 1));
                s1n = dsv41_mxfp4::ue8m0_to_bf16x2(ld_stream_u8(ws1 + 4 * (c + 1)));
                w3n = ld_stream_u4(wc3 + 4 * (c + 1));
                s3n = dsv41_mxfp4::ue8m0_to_bf16x2(ld_stream_u8(ws3 + 4 * (c + 1)));
            }
            const uint4 xa0 = v0 ? __ldg(xr0 + 16 * c)     : zero4;
            const uint4 xa1 = v0 ? __ldg(xr0 + 16 * c + 1) : zero4;
            const uint4 xa2 = v0 ? __ldg(xr0 + 16 * c + 2) : zero4;
            const uint4 xa3 = v0 ? __ldg(xr0 + 16 * c + 3) : zero4;
            const uint4 xb0 = v1 ? __ldg(xr1 + 16 * c)     : zero4;
            const uint4 xb1 = v1 ? __ldg(xr1 + 16 * c + 1) : zero4;
            const uint4 xb2 = v1 ? __ldg(xr1 + 16 * c + 2) : zero4;
            const uint4 xb3 = v1 ? __ldg(xr1 + 16 * c + 3) : zero4;
            dsv41_mxfp4::mma_mxfp4_32(a1, xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w1, s1);
            dsv41_mxfp4::mma_mxfp4_32(a3, xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w3, s3);
            w1 = w1n; s1 = s1n; w3 = w3n; s3 = s3n;
        }
        if (v0) {
            *reinterpret_cast<__nv_bfloat162*>(xd + (size_t)pr0 * I + col_base + 2 * t) = __floats2bfloat162_rn(
                dsv41_mxfp4::swiglu_f32(a1[0], a3[0], limit), dsv41_mxfp4::swiglu_f32(a1[1], a3[1], limit));
        }
        if (v1) {
            *reinterpret_cast<__nv_bfloat162*>(xd + (size_t)pr1 * I + col_base + 2 * t) = __floats2bfloat162_rn(
                dsv41_mxfp4::swiglu_f32(a1[2], a3[2], limit), dsv41_mxfp4::swiglu_f32(a1[3], a3[3], limit));
        }
    }
    dsv41_mxfp4::pdl_launch();
}

extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_mxfp4_dn_m16(
    const __nv_bfloat16* __restrict__ xd,
    const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,
    int I, int D,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members,
    float* __restrict__ y) {
    const int u = blockIdx.x;
    dsv41_mxfp4::pdl_wait();
    if (u >= active_count[0]) return;
    const int cnt = member_cnt[u];
    if (cnt <= 0) return;

    const int e = active_ids[u];
    const int first = member_off[u];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;
    const int col_base = blockIdx.y * 32 + warp * 8;
    const int KG = I >> 5;
    const int KG4 = I >> 7;
    const size_t row = (size_t)e * D + col_base + gq;
    const uint4* wc2 = reinterpret_cast<const uint4*>(w2_codes + row * (size_t)(I >> 1)) + t;
    const uint8_t* ws2 = w2_scales + row * (size_t)KG + t;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int r0 = 0; r0 < cnt; r0 += 16) {
        const bool v0 = (r0 + gq < cnt);
        const bool v1 = (r0 + gq + 8 < cnt);
        const int pr0 = v0 ? members[first + r0 + gq] : 0;
        const int pr1 = v1 ? members[first + r0 + gq + 8] : 0;
        const uint4* xr0 = reinterpret_cast<const uint4*>(xd + (size_t)pr0 * I) + 4 * t;
        const uint4* xr1 = reinterpret_cast<const uint4*>(xd + (size_t)pr1 * I) + 4 * t;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};

        uint4 w2 = ld_stream_u4(wc2);
        uint32_t s2 = dsv41_mxfp4::ue8m0_to_bf16x2(ld_stream_u8(ws2));
        for (int c = 0; c < KG4; ++c) {
            uint4 w2n;
            uint32_t s2n = 0;
            if (c + 1 < KG4) {
                w2n = ld_stream_u4(wc2 + 4 * (c + 1));
                s2n = dsv41_mxfp4::ue8m0_to_bf16x2(ld_stream_u8(ws2 + 4 * (c + 1)));
            }
            const uint4 xa0 = v0 ? __ldg(xr0 + 16 * c)     : zero4;
            const uint4 xa1 = v0 ? __ldg(xr0 + 16 * c + 1) : zero4;
            const uint4 xa2 = v0 ? __ldg(xr0 + 16 * c + 2) : zero4;
            const uint4 xa3 = v0 ? __ldg(xr0 + 16 * c + 3) : zero4;
            const uint4 xb0 = v1 ? __ldg(xr1 + 16 * c)     : zero4;
            const uint4 xb1 = v1 ? __ldg(xr1 + 16 * c + 1) : zero4;
            const uint4 xb2 = v1 ? __ldg(xr1 + 16 * c + 2) : zero4;
            const uint4 xb3 = v1 ? __ldg(xr1 + 16 * c + 3) : zero4;
            dsv41_mxfp4::mma_mxfp4_32(acc, xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w2, s2);
            w2 = w2n; s2 = s2n;
        }
        if (v0) *reinterpret_cast<float2*>(y + (size_t)pr0 * D + col_base + 2 * t) = make_float2(acc[0], acc[1]);
        if (v1) *reinterpret_cast<float2*>(y + (size_t)pr1 * D + col_base + 2 * t) = make_float2(acc[2], acc[3]);
    }
    dsv41_mxfp4::pdl_launch();
}

namespace dsv41_mxfp4 {

// Unified split HBM3e + Grace NVLink-C2C routed Gate+Up+SwiGLU (BN=32, NW=4, 128 threads/CTA).
// active_ids[u] stores remapped slot: slot < hbm_e -> HBM3e direct ld_stream; slot >= hbm_e -> Grace NVLink-C2C
// 512B-coalesced SMEM-staged __ldg (~375 GB/s C2C). Host experts are grouped first (u = 0..n_host-1) so Host
// and HBM CTAs overlap 100% on the same SMs with bit-for-bit identical FP32 MMA accumulation order.
template <bool M16, int RT>
__device__ __forceinline__ void routed_gate_up_split_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,
    const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,
    const uint8_t* __restrict__ host_w1_codes, const uint8_t* __restrict__ host_w1_scales,
    const uint8_t* __restrict__ host_w3_codes, const uint8_t* __restrict__ host_w3_scales,
    int hbm_e, int D, int I, float limit,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members,
    __nv_bfloat16* __restrict__ xd) {
    __shared__ uint4 sm_w[4][8][32];
    alignas(16) __shared__ uint8_t sm_s[4][8 * 160];

    pdl_wait();
    const int nact = active_count[0];
    int u, yt;
    if constexpr (RT >= 2) {
        int n_host = 0;
        while (n_host < nact && active_ids[n_host] >= hbm_e) ++n_host;
        const int n_hbm = nact - n_host;
        const long ny = (long)gridDim.y;
        const long NG = (long)n_host * ny;
        const long NH = (long)n_hbm * ny;
        const long N_tot = NG + NH;
        const long L = (long)blockIdx.y * gridDim.x + blockIdx.x;
        if (L >= N_tot) return;
        const long g0 = (L * NG) / N_tot, g1 = ((L + 1) * NG) / N_tot;
        if (g1 != g0) {
            u = (int)(g0 / ny);
            yt = (int)(g0 % ny);
        } else {
            const long h = L - g0;
            u = n_host + (int)(h / ny);
            yt = (int)(h % ny);
        }
    } else {
        u = blockIdx.x;
        yt = blockIdx.y;
        if (u >= nact) return;
    }
    const int cnt = member_cnt[u];
    if (cnt <= 0) return;

    const int slot = active_ids[u];
    const bool on_host = (slot >= hbm_e);
    const int e_loc = on_host ? (slot - hbm_e) : slot;
    const int first = member_off[u];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;
    const int col_base = yt * 32 + warp * 8;
    const int KG = D >> 5;
    const int KG4 = D >> 7;
    const int u4_per_row = D >> 5;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int m_step = M16 ? (16 * RT) : 8;

    for (int r0 = 0; r0 < cnt; r0 += m_step) {
        bool v0[RT], v1[RT];
        int pr0[RT], pr1[RT];
        const uint4* xr0[RT];
        const uint4* xr1[RT];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const int i0 = r0 + (M16 ? 16 * r : 0) + gq;
            v0[r] = (i0 < cnt);
            pr0[r] = v0[r] ? members[first + i0] : 0;
            xr0[r] = reinterpret_cast<const uint4*>(X + (size_t)(pr0[r] / top_k) * x_stride) + 4 * t;
            if constexpr (M16) {
                const int i1 = r0 + 16 * r + gq + 8;
                v1[r] = (i1 < cnt);
                pr1[r] = v1[r] ? members[first + i1] : 0;
                xr1[r] = reinterpret_cast<const uint4*>(X + (size_t)(pr1[r] / top_k) * x_stride) + 4 * t;
            } else {
                v1[r] = false;
                pr1[r] = 0;
                xr1[r] = nullptr;
            }
        }

        float a1[RT][4];
        float a3[RT][4];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            a1[r][0] = a1[r][1] = a1[r][2] = a1[r][3] = 0.f;
            a3[r][0] = a3[r][1] = a3[r][2] = a3[r][3] = 0.f;
        }

        if (!on_host || KG > 160) {
            const size_t row = (size_t)e_loc * I + col_base + gq;
            const uint8_t* w1c_p = on_host ? host_w1_codes : w1_codes;
            const uint8_t* w1s_p = on_host ? host_w1_scales : w1_scales;
            const uint8_t* w3c_p = on_host ? host_w3_codes : w3_codes;
            const uint8_t* w3s_p = on_host ? host_w3_scales : w3_scales;
            const uint4* wc1 = reinterpret_cast<const uint4*>(w1c_p + row * (size_t)(D >> 1)) + t;
            const uint8_t* ws1 = w1s_p + row * (size_t)KG + t;
            const uint4* wc3 = reinterpret_cast<const uint4*>(w3c_p + row * (size_t)(D >> 1)) + t;
            const uint8_t* ws3 = w3s_p + row * (size_t)KG + t;
            uint4 w1 = on_host ? __ldg(wc1) : ld_stream_u4(wc1);
            uint32_t s1 = on_host ? __ldg(ws1) : ld_stream_u8(ws1);
            uint4 w3 = on_host ? __ldg(wc3) : ld_stream_u4(wc3);
            uint32_t s3 = on_host ? __ldg(ws3) : ld_stream_u8(ws3);
            for (int c = 0; c < KG4; ++c) {
                uint4 w1n, w3n;
                uint32_t s1n = 0, s3n = 0;
                if (c + 1 < KG4) {
                    w1n = on_host ? __ldg(wc1 + 4 * (c + 1)) : ld_stream_u4(wc1 + 4 * (c + 1));
                    s1n = on_host ? __ldg(ws1 + 4 * (c + 1)) : ld_stream_u8(ws1 + 4 * (c + 1));
                    w3n = on_host ? __ldg(wc3 + 4 * (c + 1)) : ld_stream_u4(wc3 + 4 * (c + 1));
                    s3n = on_host ? __ldg(ws3 + 4 * (c + 1)) : ld_stream_u8(ws3 + 4 * (c + 1));
                }
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const uint4 xa0 = v0[r] ? __ldg(xr0[r] + 16 * c)     : zero4;
                    const uint4 xa1 = v0[r] ? __ldg(xr0[r] + 16 * c + 1) : zero4;
                    const uint4 xa2 = v0[r] ? __ldg(xr0[r] + 16 * c + 2) : zero4;
                    const uint4 xa3 = v0[r] ? __ldg(xr0[r] + 16 * c + 3) : zero4;
                    if constexpr (M16) {
                        const uint4 xb0 = v1[r] ? __ldg(xr1[r] + 16 * c)     : zero4;
                        const uint4 xb1 = v1[r] ? __ldg(xr1[r] + 16 * c + 1) : zero4;
                        const uint4 xb2 = v1[r] ? __ldg(xr1[r] + 16 * c + 2) : zero4;
                        const uint4 xb3 = v1[r] ? __ldg(xr1[r] + 16 * c + 3) : zero4;
                        mma_mxfp4_32_u8(a1[r], xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w1, s1);
                        mma_mxfp4_32_u8(a3[r], xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w3, s3);
                    } else {
                        mma_mxfp4_32_u8(a1[r], xa0, xa1, xa2, xa3, zero4, zero4, zero4, zero4, w1, s1);
                        mma_mxfp4_32_u8(a3[r], xa0, xa1, xa2, xa3, zero4, zero4, zero4, zero4, w3, s3);
                    }
                }
                w1 = w1n; s1 = s1n; w3 = w3n; s3 = s3n;
            }
        } else {
            const size_t base_row = (size_t)e_loc * I + col_base;
            const int s_bytes = 8 * KG;
            // Pass 1: w1 (512B-coalesced warp bursts over Grace NVLink-C2C)
            {
                const uint4* w1_base = reinterpret_cast<const uint4*>(host_w1_codes + base_row * (size_t)(D >> 1));
                const uint8_t* s1_b = host_w1_scales + base_row * (size_t)KG;
                if ((s_bytes & 15) == 0) {
                    const uint4* s1_u4 = reinterpret_cast<const uint4*>(s1_b);
                    uint4* sm_s_u4 = reinterpret_cast<uint4*>(&sm_s[warp][0]);
                    for (int i = lane; i < (s_bytes >> 4); i += 32) sm_s_u4[i] = __ldg(s1_u4 + i);
                } else {
                    for (int i = lane; i < s_bytes; i += 32) sm_s[warp][i] = __ldg(s1_b + i);
                }
                __syncwarp();
                for (int c0 = 0; c0 < KG4; c0 += 8) {
                    const int dc_max = (KG4 - c0 < 8) ? (KG4 - c0) : 8;
                    const int n_u4 = dc_max * 4;
                    const int u4_off = c0 * 4;
#pragma unroll
                    for (int row_i = 0; row_i < 8; ++row_i) {
                        if (lane < n_u4) sm_w[warp][row_i][lane] = __ldg(w1_base + (size_t)row_i * u4_per_row + u4_off + lane);
                    }
                    __syncwarp();
                    for (int dc = 0; dc < dc_max; ++dc) {
                        const int c = c0 + dc;
                        const uint4 w1 = sm_w[warp][gq][dc * 4 + t];
                        const uint32_t s1 = sm_s[warp][gq * KG + c * 4 + t];
#pragma unroll
                        for (int r = 0; r < RT; ++r) {
                            const uint4 xa0 = v0[r] ? __ldg(xr0[r] + 16 * c)     : zero4;
                            const uint4 xa1 = v0[r] ? __ldg(xr0[r] + 16 * c + 1) : zero4;
                            const uint4 xa2 = v0[r] ? __ldg(xr0[r] + 16 * c + 2) : zero4;
                            const uint4 xa3 = v0[r] ? __ldg(xr0[r] + 16 * c + 3) : zero4;
                            if constexpr (M16) {
                                const uint4 xb0 = v1[r] ? __ldg(xr1[r] + 16 * c)     : zero4;
                                const uint4 xb1 = v1[r] ? __ldg(xr1[r] + 16 * c + 1) : zero4;
                                const uint4 xb2 = v1[r] ? __ldg(xr1[r] + 16 * c + 2) : zero4;
                                const uint4 xb3 = v1[r] ? __ldg(xr1[r] + 16 * c + 3) : zero4;
                                mma_mxfp4_32_u8(a1[r], xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w1, s1);
                            } else {
                                mma_mxfp4_32_u8(a1[r], xa0, xa1, xa2, xa3, zero4, zero4, zero4, zero4, w1, s1);
                            }
                        }
                    }
                    __syncwarp();
                }
            }
            // Pass 2: w3
            {
                const uint4* w3_base = reinterpret_cast<const uint4*>(host_w3_codes + base_row * (size_t)(D >> 1));
                const uint8_t* s3_b = host_w3_scales + base_row * (size_t)KG;
                if ((s_bytes & 15) == 0) {
                    const uint4* s3_u4 = reinterpret_cast<const uint4*>(s3_b);
                    uint4* sm_s_u4 = reinterpret_cast<uint4*>(&sm_s[warp][0]);
                    for (int i = lane; i < (s_bytes >> 4); i += 32) sm_s_u4[i] = __ldg(s3_u4 + i);
                } else {
                    for (int i = lane; i < s_bytes; i += 32) sm_s[warp][i] = __ldg(s3_b + i);
                }
                __syncwarp();
                for (int c0 = 0; c0 < KG4; c0 += 8) {
                    const int dc_max = (KG4 - c0 < 8) ? (KG4 - c0) : 8;
                    const int n_u4 = dc_max * 4;
                    const int u4_off = c0 * 4;
#pragma unroll
                    for (int row_i = 0; row_i < 8; ++row_i) {
                        if (lane < n_u4) sm_w[warp][row_i][lane] = __ldg(w3_base + (size_t)row_i * u4_per_row + u4_off + lane);
                    }
                    __syncwarp();
                    for (int dc = 0; dc < dc_max; ++dc) {
                        const int c = c0 + dc;
                        const uint4 w3 = sm_w[warp][gq][dc * 4 + t];
                        const uint32_t s3 = sm_s[warp][gq * KG + c * 4 + t];
#pragma unroll
                        for (int r = 0; r < RT; ++r) {
                            const uint4 xa0 = v0[r] ? __ldg(xr0[r] + 16 * c)     : zero4;
                            const uint4 xa1 = v0[r] ? __ldg(xr0[r] + 16 * c + 1) : zero4;
                            const uint4 xa2 = v0[r] ? __ldg(xr0[r] + 16 * c + 2) : zero4;
                            const uint4 xa3 = v0[r] ? __ldg(xr0[r] + 16 * c + 3) : zero4;
                            if constexpr (M16) {
                                const uint4 xb0 = v1[r] ? __ldg(xr1[r] + 16 * c)     : zero4;
                                const uint4 xb1 = v1[r] ? __ldg(xr1[r] + 16 * c + 1) : zero4;
                                const uint4 xb2 = v1[r] ? __ldg(xr1[r] + 16 * c + 2) : zero4;
                                const uint4 xb3 = v1[r] ? __ldg(xr1[r] + 16 * c + 3) : zero4;
                                mma_mxfp4_32_u8(a3[r], xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w3, s3);
                            } else {
                                mma_mxfp4_32_u8(a3[r], xa0, xa1, xa2, xa3, zero4, zero4, zero4, zero4, w3, s3);
                            }
                        }
                    }
                    __syncwarp();
                }
            }
        }

#pragma unroll
        for (int r = 0; r < RT; ++r) {
            if (v0[r]) {
                *reinterpret_cast<__nv_bfloat162*>(xd + (size_t)pr0[r] * I + col_base + 2 * t) = __floats2bfloat162_rn(
                    swiglu_f32(a1[r][0], a3[r][0], limit), swiglu_f32(a1[r][1], a3[r][1], limit));
            }
            if constexpr (M16) {
                if (v1[r]) {
                    *reinterpret_cast<__nv_bfloat162*>(xd + (size_t)pr1[r] * I + col_base + 2 * t) = __floats2bfloat162_rn(
                        swiglu_f32(a1[r][2], a3[r][2], limit), swiglu_f32(a1[r][3], a3[r][3], limit));
                }
            }
        }
    }
    pdl_launch();
}

// Unified split HBM3e + Grace NVLink-C2C routed Down (w2, BN=32, NW=4, 128 threads/CTA).
// For Grace NVLink-C2C experts (I <= 2304), loads all 8 rows of w2 (<= 9216B) and scales (<= 576B) ONCE
// in contiguous 512B bursts into SMEM (~385 GB/s C2C), then reuses SMEM across all r0 token tiles!
template <bool M16, int RT>
__device__ __forceinline__ void routed_down_split_body(
    const __nv_bfloat16* __restrict__ xd,
    const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,
    const uint8_t* __restrict__ host_w2_codes, const uint8_t* __restrict__ host_w2_scales,
    int hbm_e, int I, int D,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members,
    float* __restrict__ y) {
    __shared__ uint4 sm_w[4][576];
    alignas(16) __shared__ uint8_t sm_s[4][8 * 72];

    pdl_wait();
    const int nact = active_count[0];
    int u, yt;
    if constexpr (RT >= 2) {
        int n_host = 0;
        while (n_host < nact && active_ids[n_host] >= hbm_e) ++n_host;
        const int n_hbm = nact - n_host;
        const long ny = (long)gridDim.y;
        const long NG = (long)n_host * ny;
        const long NH = (long)n_hbm * ny;
        const long N_tot = NG + NH;
        const long L = (long)blockIdx.y * gridDim.x + blockIdx.x;
        if (L >= N_tot) return;
        const long g0 = (L * NG) / N_tot, g1 = ((L + 1) * NG) / N_tot;
        if (g1 != g0) {
            u = (int)(g0 / ny);
            yt = (int)(g0 % ny);
        } else {
            const long h = L - g0;
            u = n_host + (int)(h / ny);
            yt = (int)(h % ny);
        }
    } else {
        u = blockIdx.x;
        yt = blockIdx.y;
        if (u >= nact) return;
    }
    const int cnt = member_cnt[u];
    if (cnt <= 0) return;

    const int slot = active_ids[u];
    const bool on_host = (slot >= hbm_e);
    const int e_loc = on_host ? (slot - hbm_e) : slot;
    const int first = member_off[u];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;
    const int col_base = yt * 32 + warp * 8;
    const int KG = I >> 5;
    const int KG4 = I >> 7;
    const int u4_per_row = I >> 5;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int m_step = M16 ? (16 * RT) : 8;
    const bool use_smem = on_host && (KG <= 72);

    if (use_smem) {
        const size_t base_row = (size_t)e_loc * D + col_base;
        const uint4* w2_flat = reinterpret_cast<const uint4*>(host_w2_codes + base_row * (size_t)(I >> 1));
        const int n_u4 = 8 * u4_per_row;
#pragma unroll 4
        for (int i = lane; i < n_u4; i += 32) sm_w[warp][i] = __ldg(w2_flat + i);
        const uint8_t* s2_b = host_w2_scales + base_row * (size_t)KG;
        const int s_bytes = 8 * KG;
        if ((s_bytes & 15) == 0) {
            const uint4* s2_u4 = reinterpret_cast<const uint4*>(s2_b);
            uint4* sm_s_u4 = reinterpret_cast<uint4*>(&sm_s[warp][0]);
            for (int i = lane; i < (s_bytes >> 4); i += 32) sm_s_u4[i] = __ldg(s2_u4 + i);
        } else {
            for (int i = lane; i < s_bytes; i += 32) sm_s[warp][i] = __ldg(s2_b + i);
        }
        __syncwarp();
    }

    for (int r0 = 0; r0 < cnt; r0 += m_step) {
        bool v0[RT], v1[RT];
        int pr0[RT], pr1[RT];
        const uint4* xr0[RT];
        const uint4* xr1[RT];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const int i0 = r0 + (M16 ? 16 * r : 0) + gq;
            v0[r] = (i0 < cnt);
            pr0[r] = v0[r] ? members[first + i0] : 0;
            xr0[r] = reinterpret_cast<const uint4*>(xd + (size_t)pr0[r] * I) + 4 * t;
            if constexpr (M16) {
                const int i1 = r0 + 16 * r + gq + 8;
                v1[r] = (i1 < cnt);
                pr1[r] = v1[r] ? members[first + i1] : 0;
                xr1[r] = reinterpret_cast<const uint4*>(xd + (size_t)pr1[r] * I) + 4 * t;
            } else {
                v1[r] = false;
                pr1[r] = 0;
                xr1[r] = nullptr;
            }
        }

        float acc[RT][4];
#pragma unroll
        for (int r = 0; r < RT; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;

        if (use_smem) {
            const uint4* my_row = &sm_w[warp][gq * u4_per_row];
            const uint8_t* my_s = &sm_s[warp][gq * KG];
            for (int c = 0; c < KG4; ++c) {
                const uint4 w2 = my_row[c * 4 + t];
                const uint32_t s2 = my_s[c * 4 + t];
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const uint4 xa0 = v0[r] ? __ldg(xr0[r] + 16 * c)     : zero4;
                    const uint4 xa1 = v0[r] ? __ldg(xr0[r] + 16 * c + 1) : zero4;
                    const uint4 xa2 = v0[r] ? __ldg(xr0[r] + 16 * c + 2) : zero4;
                    const uint4 xa3 = v0[r] ? __ldg(xr0[r] + 16 * c + 3) : zero4;
                    if constexpr (M16) {
                        const uint4 xb0 = v1[r] ? __ldg(xr1[r] + 16 * c)     : zero4;
                        const uint4 xb1 = v1[r] ? __ldg(xr1[r] + 16 * c + 1) : zero4;
                        const uint4 xb2 = v1[r] ? __ldg(xr1[r] + 16 * c + 2) : zero4;
                        const uint4 xb3 = v1[r] ? __ldg(xr1[r] + 16 * c + 3) : zero4;
                        mma_mxfp4_32_u8(acc[r], xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w2, s2);
                    } else {
                        mma_mxfp4_32_u8(acc[r], xa0, xa1, xa2, xa3, zero4, zero4, zero4, zero4, w2, s2);
                    }
                }
            }
        } else {
            const size_t row = (size_t)e_loc * D + col_base + gq;
            const uint8_t* w2c_p = on_host ? host_w2_codes : w2_codes;
            const uint8_t* w2s_p = on_host ? host_w2_scales : w2_scales;
            const uint4* wc2 = reinterpret_cast<const uint4*>(w2c_p + row * (size_t)(I >> 1)) + t;
            const uint8_t* ws2 = w2s_p + row * (size_t)KG + t;
            uint4 w2 = on_host ? __ldg(wc2) : ld_stream_u4(wc2);
            uint32_t s2 = on_host ? __ldg(ws2) : ld_stream_u8(ws2);
            for (int c = 0; c < KG4; ++c) {
                uint4 w2n;
                uint32_t s2n = 0;
                if (c + 1 < KG4) {
                    w2n = on_host ? __ldg(wc2 + 4 * (c + 1)) : ld_stream_u4(wc2 + 4 * (c + 1));
                    s2n = on_host ? __ldg(ws2 + 4 * (c + 1)) : ld_stream_u8(ws2 + 4 * (c + 1));
                }
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const uint4 xa0 = v0[r] ? __ldg(xr0[r] + 16 * c)     : zero4;
                    const uint4 xa1 = v0[r] ? __ldg(xr0[r] + 16 * c + 1) : zero4;
                    const uint4 xa2 = v0[r] ? __ldg(xr0[r] + 16 * c + 2) : zero4;
                    const uint4 xa3 = v0[r] ? __ldg(xr0[r] + 16 * c + 3) : zero4;
                    if constexpr (M16) {
                        const uint4 xb0 = v1[r] ? __ldg(xr1[r] + 16 * c)     : zero4;
                        const uint4 xb1 = v1[r] ? __ldg(xr1[r] + 16 * c + 1) : zero4;
                        const uint4 xb2 = v1[r] ? __ldg(xr1[r] + 16 * c + 2) : zero4;
                        const uint4 xb3 = v1[r] ? __ldg(xr1[r] + 16 * c + 3) : zero4;
                        mma_mxfp4_32_u8(acc[r], xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w2, s2);
                    } else {
                        mma_mxfp4_32_u8(acc[r], xa0, xa1, xa2, xa3, zero4, zero4, zero4, zero4, w2, s2);
                    }
                }
                w2 = w2n; s2 = s2n;
            }
        }

#pragma unroll
        for (int r = 0; r < RT; ++r) {
            if (v0[r]) *reinterpret_cast<float2*>(y + (size_t)pr0[r] * D + col_base + 2 * t) = make_float2(acc[r][0], acc[r][1]);
            if constexpr (M16) {
                if (v1[r]) *reinterpret_cast<float2*>(y + (size_t)pr1[r] * D + col_base + 2 * t) = make_float2(acc[r][2], acc[r][3]);
            }
        }
    }
    pdl_launch();
}

}  // namespace dsv41_mxfp4

#define DEF_GU_SPLIT(NAME, M16, RT)                                                                                   \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                           \
        const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,                                                 \
        const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,                                  \
        const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,                                  \
        const uint8_t* __restrict__ host_w1_codes, const uint8_t* __restrict__ host_w1_scales,                        \
        const uint8_t* __restrict__ host_w3_codes, const uint8_t* __restrict__ host_w3_scales,                        \
        int hbm_e, int D, int I, float limit,                                                                         \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members,                                                                              \
        __nv_bfloat16* __restrict__ xd) {                                                                             \
        dsv41_mxfp4::routed_gate_up_split_body<M16, RT>(                                                              \
            X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales,                                             \
            host_w1_codes, host_w1_scales, host_w3_codes, host_w3_scales,                                             \
            hbm_e, D, I, limit, active_ids, active_count, member_off, member_cnt, members, xd);                       \
    }

DEF_GU_SPLIT(tf_dsv41_mxfp4_gu_m8_split, false, 1)
DEF_GU_SPLIT(tf_dsv41_mxfp4_gu_m16_split, true, 1)
DEF_GU_SPLIT(tf_dsv41_mxfp4_gu_r2_split, true, 4)

#define DEF_DN_SPLIT(NAME, M16, RT)                                                                                   \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                           \
        const __nv_bfloat16* __restrict__ xd,                                                                         \
        const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,                                  \
        const uint8_t* __restrict__ host_w2_codes, const uint8_t* __restrict__ host_w2_scales,                        \
        int hbm_e, int I, int D,                                                                                      \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members,                                                                              \
        float* __restrict__ y) {                                                                                      \
        dsv41_mxfp4::routed_down_split_body<M16, RT>(                                                                 \
            xd, w2_codes, w2_scales, host_w2_codes, host_w2_scales,                                                   \
            hbm_e, I, D, active_ids, active_count, member_off, member_cnt, members, y);                               \
    }

DEF_DN_SPLIT(tf_dsv41_mxfp4_dn_m8_split, false, 1)
DEF_DN_SPLIT(tf_dsv41_mxfp4_dn_m16_split, true, 1)
DEF_DN_SPLIT(tf_dsv41_mxfp4_dn_r2_split, true, 4)

#define DEF_SH_GU(NAME, RT, HALF_M)                                                                                   \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                           \
        const __nv_bfloat16* __restrict__ X, int x_stride, int R,                                                     \
        const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,                                               \
        const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3,                                               \
        int D, int I, int SK, float limit,                                                                            \
        float* __restrict__ z_sh, int* __restrict__ cnt_sh,                                                           \
        __nv_bfloat16* __restrict__ xd_sh) {                                                                          \
        dsv41_mxfp4::shared_fp8_gu_bn32_body<RT, HALF_M>(X, x_stride, R, w1, s1, w3, s3, D, I, SK, limit, z_sh,       \
                                                         cnt_sh, xd_sh);                                              \
    }

DEF_SH_GU(tf_dsv41_shared_fp8_gu_m8, 1, true)
DEF_SH_GU(tf_dsv41_shared_fp8_gu_r1, 1, false)
DEF_SH_GU(tf_dsv41_shared_fp8_gu_r2, 2, false)
DEF_SH_GU(tf_dsv41_shared_fp8_gu_r4, 4, false)

extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_mxfp4_combine(const float* __restrict__ y_routed, const float* __restrict__ y_shared,
                       const float* __restrict__ wts, float* __restrict__ out,
                       int R, int D, int slots, int top_k) {
    const int D4 = D >> 2;
    const size_t total = (size_t)R * D4;
    dsv41_mxfp4::pdl_wait();
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int r = (int)(idx / D4);
        const int c4 = (int)(idx - (size_t)r * D4);
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        const float* wr = wts + (size_t)r * slots;
        const float4* yr_base = reinterpret_cast<const float4*>(y_routed + ((size_t)r * top_k) * D) + c4;
        for (int s = 0; s < top_k; ++s) {
            const float w = wr[s];
            const float4 v = yr_base[(size_t)s * D4];
            acc.x += w * v.x;
            acc.y += w * v.y;
            acc.z += w * v.z;
            acc.w += w * v.w;
        }
        const float wsh = wr[top_k];
        const float4 vsh = reinterpret_cast<const float4*>(y_shared)[(size_t)r * D4 + c4];
        acc.x += wsh * vsh.x;
        acc.y += wsh * vsh.y;
        acc.z += wsh * vsh.z;
        acc.w += wsh * vsh.w;
        reinterpret_cast<float4*>(out)[idx] = acc;
    }
    dsv41_mxfp4::pdl_launch();
}

// TF_DS_HOT_SWAP: the combine (blocks [0, cblocks)) plus `gridDim.x - cblocks` copy blocks that, when this round's
// grouping planned an exchange (hot[1]), swap the two experts' codes and scales in place between HBM slot hot[5] and
// Grace slot hot[4]. Every routed kernel of this layer and round has finished by now (stream order), and the next
// grouping flips their slots, so no kernel ever reads a half-moved expert. Block: 256.
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_mxfp4_combine_hot(const float* __restrict__ y_routed, const float* __restrict__ y_shared,
                           const float* __restrict__ wts, float* __restrict__ out, int R, int D, int slots, int top_k,
                           int cblocks, const uint32_t* __restrict__ hot, int hbm_e, int I,
                           uint8_t* w1c, uint8_t* w1s, uint8_t* w3c, uint8_t* w3s, uint8_t* w2c, uint8_t* w2s,
                           uint8_t* hw1c, uint8_t* hw1s, uint8_t* hw3c, uint8_t* hw3s, uint8_t* hw2c, uint8_t* hw2s) {
    if ((int)blockIdx.x < cblocks) {
        const int D4 = D >> 2;
        const size_t total = (size_t)R * D4;
        dsv41_mxfp4::pdl_wait();
        for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)cblocks * blockDim.x) {
            const int r = (int)(idx / D4);
            const int c4 = (int)(idx - (size_t)r * D4);
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            const float* wr = wts + (size_t)r * slots;
            const float4* yr_base = reinterpret_cast<const float4*>(y_routed + ((size_t)r * top_k) * D) + c4;
            for (int s = 0; s < top_k; ++s) {
                const float w = wr[s];
                const float4 v = yr_base[(size_t)s * D4];
                acc.x += w * v.x;
                acc.y += w * v.y;
                acc.z += w * v.z;
                acc.w += w * v.w;
            }
            const float wsh = wr[top_k];
            const float4 vsh = reinterpret_cast<const float4*>(y_shared)[(size_t)r * D4 + c4];
            acc.x += wsh * vsh.x;
            acc.y += wsh * vsh.y;
            acc.z += wsh * vsh.z;
            acc.w += wsh * vsh.w;
            reinterpret_cast<float4*>(out)[idx] = acc;
        }
    } else {
        dsv41_mxfp4::pdl_wait();
        if (hot[1] != 0u) {
            const size_t sg = (size_t)hot[4] - (size_t)hbm_e, sh = hot[5];
            const size_t n1c = (size_t)I * D / 32, n1s = (size_t)I * D / 512, n2c = n1c, n2s = n1s;  // uint4s an expert
            uint4* hb[6] = {reinterpret_cast<uint4*>(w1c) + sh * n1c, reinterpret_cast<uint4*>(w1s) + sh * n1s,
                            reinterpret_cast<uint4*>(w3c) + sh * n1c, reinterpret_cast<uint4*>(w3s) + sh * n1s,
                            reinterpret_cast<uint4*>(w2c) + sh * n2c, reinterpret_cast<uint4*>(w2s) + sh * n2s};
            uint4* gb[6] = {reinterpret_cast<uint4*>(hw1c) + sg * n1c, reinterpret_cast<uint4*>(hw1s) + sg * n1s,
                            reinterpret_cast<uint4*>(hw3c) + sg * n1c, reinterpret_cast<uint4*>(hw3s) + sg * n1s,
                            reinterpret_cast<uint4*>(hw2c) + sg * n2c, reinterpret_cast<uint4*>(hw2s) + sg * n2s};
            const size_t nn[6] = {n1c, n1s, n1c, n1s, n2c, n2s};
            const size_t stride = (size_t)(gridDim.x - cblocks) * blockDim.x;
#pragma unroll 1
            for (int r = 0; r < 6; ++r) {
                for (size_t i = (size_t)(blockIdx.x - cblocks) * blockDim.x + threadIdx.x; i < nn[r]; i += stride) {
                    const uint4 a = __ldcg(hb[r] + i);
                    const uint4 b = __ldcg(gb[r] + i);
                    __stcg(hb[r] + i, b);
                    __stcg(gb[r] + i, a);
                }
            }
        }
    }
    dsv41_mxfp4::pdl_launch();
}

extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_swiglu_bf16(const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ u,
                     __nv_bfloat16* __restrict__ out, size_t count, float limit) {
    dsv41_mxfp4::pdl_wait();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (size_t)gridDim.x * blockDim.x) {
        const float gv = __bfloat162float(g[i]);
        const float uv = __bfloat162float(u[i]);
        out[i] = __float2bfloat16_rn(dsv41_mxfp4::swiglu_f32(gv, uv, limit));
    }
    dsv41_mxfp4::pdl_launch();
}

// --------------------------------------------------------------------------------------------------------------------
// Swap-AB MXFP4 decode kernels (R <= 128): the dequantized weights are the MMA A operand (16 output columns x k16) and
// the tokens are the B operand (k16 x 8 tokens). Every k-slot carries the same product as mma_mxfp4_32 (lane t <-> MXFP4
// group t, step j <-> group elements 4j..4j+3) and each output keeps one sequential FP32 accumulation chain over K, so
// every output element is bit-identical to gu_m8 / gu_m16 / dn_m8 / dn_m16 / r1 / r2 for any R (row-invariant).
// Half the HMMAs per weight byte (no padded M rows), zero A-fragment register shuffles, one dequantized A fragment
// reused across TT token tiles (hot experts load each weight once per 8*TT tokens), and a per-lane ST-stage cp.async
// weight ring (each lane copies and reads only its own 16B code chunks and 4B scale words: no barriers).
// --------------------------------------------------------------------------------------------------------------------
namespace dsv41_mxfp4 {

constexpr int SC_ST = 4;  // cp.async weight ring depth (K chunks of 128 in flight per lane)

__device__ __forceinline__ void cpa16(void* smem, const void* g) {
    const uint32_t sa = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(sa), "l"(g) : "memory");
}
__device__ __forceinline__ void cpa4(void* smem, const void* g) {
    const uint32_t sa = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(sa), "l"(g) : "memory");
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

// Word i (0..3, a compile-time constant after unrolling) of a uint4.
__device__ __forceinline__ uint32_t u4_word(const uint4& v, int i) {
    return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

template <bool GU>
struct ScSmem {
    static constexpr int NM = GU ? 2 : 1;
    uint4 w[SC_ST][NM][2][32];
    uint32_t s[SC_ST][NM][2][32];
};

// One warp: output columns [col0, col0 + 16) of the HBM expert `e` for all `cnt` members. GU: gate (wa) + up (wb) +
// SwiGLU into xd [P, N] bf16 (K = D, N = I, X rows by pair / top_k); !GU: down into y [P, N] fp32 (K = I, N = D).
template <bool GU, int TT>
__device__ __forceinline__ void sc_warp(
    const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
    const uint8_t* __restrict__ wa_codes, const uint8_t* __restrict__ wa_scales,
    const uint8_t* __restrict__ wb_codes, const uint8_t* __restrict__ wb_scales,
    int K, int N, float limit, int e, int cnt, int first, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ xd, float* __restrict__ y, int col0, ScSmem<GU>& sm) {
    constexpr int NM = ScSmem<GU>::NM;
    constexpr int ST = SC_ST;
    const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
    const int KG = K >> 5, KG4 = K >> 7;
    const size_t rlo = (size_t)e * N + col0 + gq;
    const uint4* wc[NM][2];
    const uint32_t* ws[NM][2];
#pragma unroll
    for (int m = 0; m < NM; ++m) {
        const uint8_t* cb = (m == 0) ? wa_codes : wb_codes;
        const uint8_t* sb = (m == 0) ? wa_scales : wb_scales;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            wc[m][h] = reinterpret_cast<const uint4*>(cb + (rlo + 8 * h) * (size_t)(K >> 1)) + t;
            ws[m][h] = reinterpret_cast<const uint32_t*>(sb + (rlo + 8 * h) * (size_t)KG);
        }
    }
    auto issue = [&](int c) {
        if (c < KG4) {
            const int st = c % ST;
#pragma unroll
            for (int m = 0; m < NM; ++m)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    cpa16(&sm.w[st][m][h][lane], wc[m][h] + 4 * c);
                    cpa4(&sm.s[st][m][h][lane], ws[m][h] + c);
                }
        }
        cpa_commit();
    };
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int r0 = 0; r0 < cnt; r0 += 8 * TT) {
        const int nt = min(TT, (cnt - r0 + 7) >> 3);
        bool v[TT];
        const uint4* xr[TT];
#pragma unroll
        for (int b = 0; b < TT; ++b) {
            const int i = r0 + 8 * b + gq;
            v[b] = (b < nt) && (i < cnt);
            const int pr = v[b] ? members[first + i] : 0;
            xr[b] = GU ? reinterpret_cast<const uint4*>(X + (size_t)(pr / top_k) * x_stride) + 4 * t
                       : reinterpret_cast<const uint4*>(X + (size_t)pr * K) + 4 * t;
        }
        float acc[NM][TT][4];
#pragma unroll
        for (int m = 0; m < NM; ++m)
#pragma unroll
            for (int b = 0; b < TT; ++b) acc[m][b][0] = acc[m][b][1] = acc[m][b][2] = acc[m][b][3] = 0.f;
#pragma unroll
        for (int q = 0; q < ST - 1; ++q) issue(q);
        uint4 px[TT][4];
#pragma unroll
        for (int b = 0; b < TT; ++b)
#pragma unroll
            for (int k = 0; k < 4; ++k) px[b][k] = v[b] ? __ldg(xr[b] + k) : zero4;
        for (int c = 0; c < KG4; ++c) {
            issue(c + ST - 1);
            cpa_wait<ST - 1>();
            const int st = c % ST;
            uint4 cw[NM][2];
            uint32_t cs[NM][2];
#pragma unroll
            for (int m = 0; m < NM; ++m)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    cw[m][h] = sm.w[st][m][h][lane];
                    cs[m][h] = ue8m0_to_bf16x2((sm.s[st][m][h][lane] >> (8 * t)) & 0xFFu);
                }
            uint4 xa[TT][4];
#pragma unroll
            for (int b = 0; b < TT; ++b)
#pragma unroll
                for (int k = 0; k < 4; ++k) xa[b][k] = px[b][k];
            if (c + 1 < KG4) {
#pragma unroll
                for (int b = 0; b < TT; ++b)
#pragma unroll
                    for (int k = 0; k < 4; ++k) px[b][k] = v[b] ? __ldg(xr[b] + 16 * (c + 1) + k) : zero4;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t A[NM][4];
#pragma unroll
                for (int m = 0; m < NM; ++m) {
                    const uint32_t wl = u4_word(cw[m][0], j >> 1) >> ((j & 1) * 16);
                    const uint32_t wh = u4_word(cw[m][1], j >> 1) >> ((j & 1) * 16);
                    A[m][0] = mul2(e2m1x2_to_bf16x2(wl), cs[m][0]);
                    A[m][1] = mul2(e2m1x2_to_bf16x2(wh), cs[m][1]);
                    A[m][2] = mul2(e2m1x2_to_bf16x2(wl >> 8), cs[m][0]);
                    A[m][3] = mul2(e2m1x2_to_bf16x2(wh >> 8), cs[m][1]);
                }
#pragma unroll
                for (int b = 0; b < TT; ++b) {
                    if (b < nt) {
                        const uint32_t b0 = u4_word(xa[b][j >> 1], (j & 1) * 2);
                        const uint32_t b1 = u4_word(xa[b][j >> 1], (j & 1) * 2 + 1);
#pragma unroll
                        for (int m = 0; m < NM; ++m) mma_m16n8k16(acc[m][b], A[m][0], A[m][1], A[m][2], A[m][3], b0, b1);
                    }
                }
            }
        }
        cpa_wait<0>();
        // acc[m][b]: [0] (col gq, token 2t), [1] (col gq, token 2t+1), [2] (col gq+8, token 2t), [3] (col gq+8, token 2t+1)
#pragma unroll
        for (int b = 0; b < TT; ++b) {
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                const int i = r0 + 8 * b + 2 * t + s2;
                if (b < nt && i < cnt) {
                    const int pr = members[first + i];
                    if constexpr (GU) {
                        xd[(size_t)pr * N + col0 + gq] = __float2bfloat16_rn(swiglu_f32(acc[0][b][s2], acc[NM - 1][b][s2], limit));
                        xd[(size_t)pr * N + col0 + gq + 8] = __float2bfloat16_rn(swiglu_f32(acc[0][b][2 + s2], acc[NM - 1][b][2 + s2], limit));
                    } else {
                        y[(size_t)pr * N + col0 + gq] = acc[0][b][s2];
                        y[(size_t)pr * N + col0 + gq + 8] = acc[0][b][2 + s2];
                    }
                }
            }
        }
    }
}

// Grace NVLink-C2C host expert gate+up+SwiGLU for one 32-column CTA tile (4 warps x 8 cols): the 512B-coalesced SMEM
// staging path of routed_gate_up_split_body (identical arithmetic), with caller-provided SMEM. Column tile `ytile`
// (32 columns): blockIdx.y when negative.
template <bool M16>
__device__ __forceinline__ void host_gate_up_tile(
    const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
    const uint8_t* __restrict__ host_w1_codes, const uint8_t* __restrict__ host_w1_scales,
    const uint8_t* __restrict__ host_w3_codes, const uint8_t* __restrict__ host_w3_scales,
    int D, int I, float limit, int e_loc, int cnt, int first, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ xd, uint4 (*sm_w)[8][32], uint8_t (*sm_s)[8 * 160], int ytile = -1) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;
    const int col_base = (ytile < 0 ? (int)blockIdx.y : ytile) * 32 + warp * 8;
    const int KG = D >> 5;
    const int KG4 = D >> 7;
    const int u4_per_row = D >> 5;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int m_step = M16 ? 16 : 8;
    for (int r0 = 0; r0 < cnt; r0 += m_step) {
        const int i0 = r0 + gq;
        const bool v0 = (i0 < cnt);
        const int pr0 = v0 ? members[first + i0] : 0;
        const uint4* xr0 = reinterpret_cast<const uint4*>(X + (size_t)(pr0 / top_k) * x_stride) + 4 * t;
        bool v1 = false;
        int pr1 = 0;
        const uint4* xr1 = xr0;
        if constexpr (M16) {
            const int i1 = r0 + gq + 8;
            v1 = (i1 < cnt);
            pr1 = v1 ? members[first + i1] : 0;
            xr1 = reinterpret_cast<const uint4*>(X + (size_t)(pr1 / top_k) * x_stride) + 4 * t;
        }
        float a1[4] = {0.f, 0.f, 0.f, 0.f};
        float a3[4] = {0.f, 0.f, 0.f, 0.f};
        if (KG > 160) {
            const size_t row = (size_t)e_loc * I + col_base + gq;
            const uint4* wc1 = reinterpret_cast<const uint4*>(host_w1_codes + row * (size_t)(D >> 1)) + t;
            const uint8_t* ws1 = host_w1_scales + row * (size_t)KG + t;
            const uint4* wc3 = reinterpret_cast<const uint4*>(host_w3_codes + row * (size_t)(D >> 1)) + t;
            const uint8_t* ws3 = host_w3_scales + row * (size_t)KG + t;
            for (int c = 0; c < KG4; ++c) {
                const uint4 w1 = __ldg(wc1 + 4 * c);
                const uint32_t s1 = ue8m0_to_bf16x2(__ldg(ws1 + 4 * c));
                const uint4 w3 = __ldg(wc3 + 4 * c);
                const uint32_t s3 = ue8m0_to_bf16x2(__ldg(ws3 + 4 * c));
                const uint4 xa0 = v0 ? __ldg(xr0 + 16 * c) : zero4, xa1 = v0 ? __ldg(xr0 + 16 * c + 1) : zero4;
                const uint4 xa2 = v0 ? __ldg(xr0 + 16 * c + 2) : zero4, xa3 = v0 ? __ldg(xr0 + 16 * c + 3) : zero4;
                const uint4 xb0 = v1 ? __ldg(xr1 + 16 * c) : zero4, xb1 = v1 ? __ldg(xr1 + 16 * c + 1) : zero4;
                const uint4 xb2 = v1 ? __ldg(xr1 + 16 * c + 2) : zero4, xb3 = v1 ? __ldg(xr1 + 16 * c + 3) : zero4;
                mma_mxfp4_32(a1, xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w1, s1);
                mma_mxfp4_32(a3, xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w3, s3);
            }
        } else {
            const size_t base_row = (size_t)e_loc * I + col_base;
            const int s_bytes = 8 * KG;
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                const uint8_t* cb = pass ? host_w3_codes : host_w1_codes;
                const uint8_t* sb = pass ? host_w3_scales : host_w1_scales;
                const uint4* w_base = reinterpret_cast<const uint4*>(cb + base_row * (size_t)(D >> 1));
                const uint8_t* s_b = sb + base_row * (size_t)KG;
                if ((s_bytes & 15) == 0) {
                    const uint4* s_u4 = reinterpret_cast<const uint4*>(s_b);
                    uint4* sm_s_u4 = reinterpret_cast<uint4*>(&sm_s[warp][0]);
                    for (int i = lane; i < (s_bytes >> 4); i += 32) sm_s_u4[i] = __ldg(s_u4 + i);
                } else {
                    for (int i = lane; i < s_bytes; i += 32) sm_s[warp][i] = __ldg(s_b + i);
                }
                __syncwarp();
                for (int c0 = 0; c0 < KG4; c0 += 8) {
                    const int dc_max = (KG4 - c0 < 8) ? (KG4 - c0) : 8;
                    const int n_u4 = dc_max * 4;
                    const int u4_off = c0 * 4;
#pragma unroll
                    for (int row_i = 0; row_i < 8; ++row_i) {
                        if (lane < n_u4) sm_w[warp][row_i][lane] = __ldg(w_base + (size_t)row_i * u4_per_row + u4_off + lane);
                    }
                    __syncwarp();
                    for (int dc = 0; dc < dc_max; ++dc) {
                        const int c = c0 + dc;
                        const uint4 w = sm_w[warp][gq][dc * 4 + t];
                        const uint32_t s = ue8m0_to_bf16x2(sm_s[warp][gq * KG + c * 4 + t]);
                        const uint4 xa0 = v0 ? __ldg(xr0 + 16 * c) : zero4, xa1 = v0 ? __ldg(xr0 + 16 * c + 1) : zero4;
                        const uint4 xa2 = v0 ? __ldg(xr0 + 16 * c + 2) : zero4, xa3 = v0 ? __ldg(xr0 + 16 * c + 3) : zero4;
                        const uint4 xb0 = v1 ? __ldg(xr1 + 16 * c) : zero4, xb1 = v1 ? __ldg(xr1 + 16 * c + 1) : zero4;
                        const uint4 xb2 = v1 ? __ldg(xr1 + 16 * c + 2) : zero4, xb3 = v1 ? __ldg(xr1 + 16 * c + 3) : zero4;
                        if (pass == 0) mma_mxfp4_32(a1, xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w, s);
                        else mma_mxfp4_32(a3, xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w, s);
                    }
                    __syncwarp();
                }
            }
        }
        if (v0) {
            *reinterpret_cast<__nv_bfloat162*>(xd + (size_t)pr0 * I + col_base + 2 * t) =
                __floats2bfloat162_rn(swiglu_f32(a1[0], a3[0], limit), swiglu_f32(a1[1], a3[1], limit));
        }
        if (v1) {
            *reinterpret_cast<__nv_bfloat162*>(xd + (size_t)pr1 * I + col_base + 2 * t) =
                __floats2bfloat162_rn(swiglu_f32(a1[2], a3[2], limit), swiglu_f32(a1[3], a3[3], limit));
        }
    }
}

// Grace NVLink-C2C host expert down for one 32-column CTA tile (4 warps x 8 cols): routed_down_split_body's
// load-once SMEM path (identical arithmetic), with caller-provided SMEM. Column tile `ytile`: blockIdx.y when negative.
template <bool M16>
__device__ __forceinline__ void host_down_tile(
    const __nv_bfloat16* __restrict__ xd, const uint8_t* __restrict__ host_w2_codes,
    const uint8_t* __restrict__ host_w2_scales, int I, int D, int e_loc, int cnt, int first,
    const int* __restrict__ members, float* __restrict__ y, uint4 (*sm_w)[576], uint8_t (*sm_s)[8 * 72],
    int ytile = -1) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;
    const int col_base = (ytile < 0 ? (int)blockIdx.y : ytile) * 32 + warp * 8;
    const int KG = I >> 5;
    const int KG4 = I >> 7;
    const int u4_per_row = I >> 5;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const int m_step = M16 ? 16 : 8;
    const bool use_smem = (KG <= 72);
    if (use_smem) {
        const size_t base_row = (size_t)e_loc * D + col_base;
        const uint4* w2_flat = reinterpret_cast<const uint4*>(host_w2_codes + base_row * (size_t)(I >> 1));
        const int n_u4 = 8 * u4_per_row;
#pragma unroll 4
        for (int i = lane; i < n_u4; i += 32) sm_w[warp][i] = __ldg(w2_flat + i);
        const uint8_t* s2_b = host_w2_scales + base_row * (size_t)KG;
        const int s_bytes = 8 * KG;
        if ((s_bytes & 15) == 0) {
            const uint4* s2_u4 = reinterpret_cast<const uint4*>(s2_b);
            uint4* sm_s_u4 = reinterpret_cast<uint4*>(&sm_s[warp][0]);
            for (int i = lane; i < (s_bytes >> 4); i += 32) sm_s_u4[i] = __ldg(s2_u4 + i);
        } else {
            for (int i = lane; i < s_bytes; i += 32) sm_s[warp][i] = __ldg(s2_b + i);
        }
        __syncwarp();
    }
    for (int r0 = 0; r0 < cnt; r0 += m_step) {
        const int i0 = r0 + gq;
        const bool v0 = (i0 < cnt);
        const int pr0 = v0 ? members[first + i0] : 0;
        const uint4* xr0 = reinterpret_cast<const uint4*>(xd + (size_t)pr0 * I) + 4 * t;
        bool v1 = false;
        int pr1 = 0;
        const uint4* xr1 = xr0;
        if constexpr (M16) {
            const int i1 = r0 + gq + 8;
            v1 = (i1 < cnt);
            pr1 = v1 ? members[first + i1] : 0;
            xr1 = reinterpret_cast<const uint4*>(xd + (size_t)pr1 * I) + 4 * t;
        }
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        const size_t row = (size_t)e_loc * D + col_base + gq;
        const uint4* wc2 = reinterpret_cast<const uint4*>(host_w2_codes + row * (size_t)(I >> 1)) + t;
        const uint8_t* ws2 = host_w2_scales + row * (size_t)KG + t;
        const uint4* my_row = &sm_w[warp][gq * u4_per_row];
        const uint8_t* my_s = &sm_s[warp][gq * KG];
        for (int c = 0; c < KG4; ++c) {
            const uint4 w2 = use_smem ? my_row[c * 4 + t] : __ldg(wc2 + 4 * c);
            const uint32_t s2 = ue8m0_to_bf16x2(use_smem ? my_s[c * 4 + t] : __ldg(ws2 + 4 * c));
            const uint4 xa0 = v0 ? __ldg(xr0 + 16 * c) : zero4, xa1 = v0 ? __ldg(xr0 + 16 * c + 1) : zero4;
            const uint4 xa2 = v0 ? __ldg(xr0 + 16 * c + 2) : zero4, xa3 = v0 ? __ldg(xr0 + 16 * c + 3) : zero4;
            const uint4 xb0 = v1 ? __ldg(xr1 + 16 * c) : zero4, xb1 = v1 ? __ldg(xr1 + 16 * c + 1) : zero4;
            const uint4 xb2 = v1 ? __ldg(xr1 + 16 * c + 2) : zero4, xb3 = v1 ? __ldg(xr1 + 16 * c + 3) : zero4;
            mma_mxfp4_32(acc, xa0, xa1, xa2, xa3, xb0, xb1, xb2, xb3, w2, s2);
        }
        if (v0) *reinterpret_cast<float2*>(y + (size_t)pr0 * D + col_base + 2 * t) = make_float2(acc[0], acc[1]);
        if (v1) *reinterpret_cast<float2*>(y + (size_t)pr1 * D + col_base + 2 * t) = make_float2(acc[2], acc[3]);
    }
}

}  // namespace dsv41_mxfp4

// HBM-only swap-AB kernels. Grid: (maxu, N / (16 * WPC)), Block: 32 * WPC. Same arguments as gu_m8 / dn_m8.
#define DEF_GU_SC(NAME, TT, WPC)                                                                                      \
    extern "C" __global__ void __launch_bounds__(32 * WPC) NAME(                                                      \
        const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,                                                 \
        const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,                                  \
        const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,                                  \
        int D, int I, float limit,                                                                                    \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members, __nv_bfloat16* __restrict__ xd) {                                            \
        __shared__ dsv41_mxfp4::ScSmem<true> sm[WPC];                                                                 \
        const int u = blockIdx.x;                                                                                     \
        dsv41_mxfp4::pdl_wait();                                                                                      \
        if (u >= active_count[0]) return;                                                                             \
        const int cnt = member_cnt[u];                                                                                \
        if (cnt <= 0) return;                                                                                         \
        const int warp = threadIdx.x >> 5;                                                                            \
        dsv41_mxfp4::sc_warp<true, TT>(X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales, D, I, limit,     \
                                       active_ids[u], cnt, member_off[u], members, xd, nullptr,                       \
                                       (blockIdx.y * WPC + warp) * 16, sm[warp]);                                     \
        dsv41_mxfp4::pdl_launch();                                                                                    \
    }

#define DEF_DN_SC(NAME, TT, WPC)                                                                                      \
    extern "C" __global__ void __launch_bounds__(32 * WPC) NAME(                                                      \
        const __nv_bfloat16* __restrict__ xd,                                                                         \
        const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,                                  \
        int I, int D,                                                                                                 \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members, float* __restrict__ y) {                                                     \
        __shared__ dsv41_mxfp4::ScSmem<false> sm[WPC];                                                                \
        const int u = blockIdx.x;                                                                                     \
        dsv41_mxfp4::pdl_wait();                                                                                      \
        if (u >= active_count[0]) return;                                                                             \
        const int cnt = member_cnt[u];                                                                                \
        if (cnt <= 0) return;                                                                                         \
        const int warp = threadIdx.x >> 5;                                                                            \
        dsv41_mxfp4::sc_warp<false, TT>(xd, 0, 1, w2_codes, w2_scales, w2_codes, w2_scales, I, D, 0.f,               \
                                        active_ids[u], cnt, member_off[u], members, nullptr, y,                       \
                                        (blockIdx.y * WPC + warp) * 16, sm[warp]);                                    \
        dsv41_mxfp4::pdl_launch();                                                                                    \
    }

DEF_GU_SC(tf_dsv41_mxfp4_gu_sc1, 1, 1)
DEF_GU_SC(tf_dsv41_mxfp4_gu_sc2, 2, 4)
DEF_DN_SC(tf_dsv41_mxfp4_dn_sc1, 1, 1)
DEF_DN_SC(tf_dsv41_mxfp4_dn_sc2, 2, 4)

// Split HBM3e + Grace NVLink-C2C swap-AB kernels. Grid: (maxu, N / 32), Block: 128 (same as gu_m8_split / dn_m8_split).
// Host experts (grouped first) run the 512B-coalesced C2C staging tile on every 32-column CTA; HBM experts run four
// 16-column swap-AB warps on the first N / 64 column CTAs (the rest exit). SMEM is shared between the two paths.
#define DEF_GU_SC_SPLIT(NAME, TT, M16)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                           \
        const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,                                                 \
        const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,                                  \
        const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,                                  \
        const uint8_t* __restrict__ host_w1_codes, const uint8_t* __restrict__ host_w1_scales,                        \
        const uint8_t* __restrict__ host_w3_codes, const uint8_t* __restrict__ host_w3_scales,                        \
        int hbm_e, int D, int I, float limit,                                                                         \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members, __nv_bfloat16* __restrict__ xd) {                                            \
        constexpr size_t SC_B = 4 * sizeof(dsv41_mxfp4::ScSmem<true>);                                               \
        constexpr size_t HO_B = 4 * 8 * 32 * sizeof(uint4) + 4 * 8 * 160;                                             \
        __shared__ __align__(16) uint8_t smem[SC_B > HO_B ? SC_B : HO_B];                                             \
        const int u = blockIdx.x;                                                                                     \
        dsv41_mxfp4::pdl_wait();                                                                                      \
        if (u >= active_count[0]) return;                                                                             \
        const int cnt = member_cnt[u];                                                                                \
        if (cnt <= 0) return;                                                                                         \
        const int slot = active_ids[u];                                                                               \
        if (slot >= hbm_e) {                                                                                          \
            dsv41_mxfp4::host_gate_up_tile<M16>(                                                                      \
                X, x_stride, top_k, host_w1_codes, host_w1_scales, host_w3_codes, host_w3_scales, D, I, limit,        \
                slot - hbm_e, cnt, member_off[u], members, xd, reinterpret_cast<uint4(*)[8][32]>(smem),               \
                reinterpret_cast<uint8_t(*)[8 * 160]>(smem + 4 * 8 * 32 * sizeof(uint4)));                            \
        } else {                                                                                                      \
            if ((int)blockIdx.y >= (I >> 6)) return;                                                                  \
            const int warp = threadIdx.x >> 5;                                                                        \
            dsv41_mxfp4::sc_warp<true, TT>(X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales, D, I, limit, \
                                           slot, cnt, member_off[u], members, xd, nullptr, (blockIdx.y * 4 + warp) * 16, \
                                           reinterpret_cast<dsv41_mxfp4::ScSmem<true>*>(smem)[warp]);                 \
        }                                                                                                             \
        dsv41_mxfp4::pdl_launch();                                                                                    \
    }

#define DEF_DN_SC_SPLIT(NAME, TT, M16)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                           \
        const __nv_bfloat16* __restrict__ xd,                                                                         \
        const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,                                  \
        const uint8_t* __restrict__ host_w2_codes, const uint8_t* __restrict__ host_w2_scales,                        \
        int hbm_e, int I, int D,                                                                                      \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members, float* __restrict__ y) {                                                     \
        constexpr size_t SC_B = 4 * sizeof(dsv41_mxfp4::ScSmem<false>);                                              \
        constexpr size_t HO_B = 4 * 576 * sizeof(uint4) + 4 * 8 * 72;                                                 \
        __shared__ __align__(16) uint8_t smem[SC_B > HO_B ? SC_B : HO_B];                                             \
        const int u = blockIdx.x;                                                                                     \
        dsv41_mxfp4::pdl_wait();                                                                                      \
        if (u >= active_count[0]) return;                                                                             \
        const int cnt = member_cnt[u];                                                                                \
        if (cnt <= 0) return;                                                                                         \
        const int slot = active_ids[u];                                                                               \
        if (slot >= hbm_e) {                                                                                          \
            dsv41_mxfp4::host_down_tile<M16>(xd, host_w2_codes, host_w2_scales, I, D, slot - hbm_e, cnt,              \
                                             member_off[u], members, y, reinterpret_cast<uint4(*)[576]>(smem),        \
                                             reinterpret_cast<uint8_t(*)[8 * 72]>(smem + 4 * 576 * sizeof(uint4)));   \
        } else {                                                                                                      \
            if ((int)blockIdx.y >= (D >> 6)) return;                                                                  \
            const int warp = threadIdx.x >> 5;                                                                        \
            dsv41_mxfp4::sc_warp<false, TT>(xd, 0, 1, w2_codes, w2_scales, w2_codes, w2_scales, I, D, 0.f, slot, cnt, \
                                            member_off[u], members, nullptr, y, (blockIdx.y * 4 + warp) * 16,         \
                                            reinterpret_cast<dsv41_mxfp4::ScSmem<false>*>(smem)[warp]);               \
        }                                                                                                             \
        dsv41_mxfp4::pdl_launch();                                                                                    \
    }

DEF_GU_SC_SPLIT(tf_dsv41_mxfp4_gu_sc1_split, 1, false)
DEF_GU_SC_SPLIT(tf_dsv41_mxfp4_gu_sc2_split, 2, true)
DEF_DN_SC_SPLIT(tf_dsv41_mxfp4_dn_sc1_split, 1, false)
DEF_DN_SC_SPLIT(tf_dsv41_mxfp4_dn_sc2_split, 2, true)

// --------------------------------------------------------------------------------------------------------------------
// V12 token-tile swap-AB decode kernels (TF_DS_MXFP4_V12=0 keeps gu_sc1/2 / dn_sc1/2 and their split forms).
// GB300 measurements of the V10 swap-AB warp showed it is latency bound, not DRAM bound: hot-L2 runs match cold-L2
// runs, and removing all weight traffic only halves the time. Four changes, each keeping every output element's single
// sequential FP32 MMA chain over K (bit-identical to gu_sc1/2 / dn_sc1/2 / gu_m8/16 / dn_m8/16 for any R):
//  1. One work item per (expert, 8-token tile) instead of per expert. Zipfian hot experts (up to ~100 tokens at
//     R=128) no longer serialize 6+ weight passes in one CTA; their tiles run concurrently and share the weights
//     through L2. Tiles are mapped by a block-wide scan of member_cnt (no extra grouping outputs or launches).
//  2. The X tile is staged once per CTA through the cp.async ring (coalesced 256B token rows, read by all four warps
//     as MMA B fragments) instead of 4 x 16B synchronous loads per lane per warp with a one-chunk prefetch distance.
//  3. Scales arrive in 16B blocks (gate/up: 4 K chunks of one row per lane; down: a warp's whole 16-row block once)
//     instead of four (gate/up) or two (down) 4-byte L1-allocating copies per lane per chunk, which made the kernels
//     sensitive to the SMEM / L1 carveout and cost up to 20% of gate/up time.
//  4. One n8 token tile per pass and a 2-stage (gate/up) or 3-stage (down) ring: 72 / 56 registers and 26 KB SMEM.
//     Deeper rings, two token tiles and register caps all measured slower (occupancy against per-warp ILP).
// --------------------------------------------------------------------------------------------------------------------
namespace dsv41_mxfp4 {

constexpr int TK_W = 4;  // warps per CTA (4 x 16 = 64 output columns)
constexpr int TK_T = 8;  // tokens per work tile (one n8 MMA token tile)

__device__ __forceinline__ void cpa16z(void* smem, const void* g, bool v) {
    const uint32_t sa = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(g), "r"(v ? 16 : 0) : "memory");
}

// Scales. Gate/up (K = D, D % 512 == 0: 16B-aligned 160-byte scale rows) stage each row's scales 16B (4 K chunks) at
// a time: lane m * 16 + h * 8 + g copies row (m, h, g) into s4. Down (K = I <= TK_DN_KG * 32): a warp's 16 rows of
// I / 32 scale bytes are one contiguous 16B-aligned block, copied whole with the first chunk into sd.
constexpr int TK_DN_KG = 72;  // max down scale bytes per row (I <= 2304)
template <bool GU, int ST>
struct TkSmem {
    static constexpr int NM = GU ? 2 : 1;
    uint4 x[ST][4][32];                         // X tile in B-fragment order: [16B word k][lane] (lane = 4 * token + group)
    uint4 w[ST][TK_W][NM][2][32];               // per-warp lane-own code chunks (as ScSmem)
    uint4 s4[GU ? 2 : 1][TK_W][32];             // gate/up: per-warp 4-chunk scale blocks, one row per lane
    uint4 sd[GU ? 1 : TK_W][GU ? 1 : TK_DN_KG]; // down: per-warp 16 x KG scale bytes
};

// Work tile `x` -> (active index u, first token). Tiles: ceil(cnt_u / TK_T) per HBM expert, one per host expert
// (active_ids[u] >= hbm_e: the Grace C2C tile reads its weights once for all members). All threads must call it.
__device__ __forceinline__ bool tk_tile(const int* __restrict__ active_ids, const int* __restrict__ member_cnt,
                                        int nact, int hbm_e, int x, int& u_out, int& r0_out) {
    __shared__ int s_warp[TK_W];
    __shared__ int s_res[2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int per = (nact + 32 * TK_W - 1) / (32 * TK_W);
    const int ub = tid * per, ue = min(ub + per, nact);
    int loc = 0;
    for (int u = ub; u < ue; ++u) loc += (active_ids[u] >= hbm_e) ? 1 : (member_cnt[u] + TK_T - 1) / TK_T;
    int inc = loc;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) s_warp[warp] = inc;
    if (tid == 0) s_res[0] = -1;
    __syncthreads();
    int pos = inc - loc;
#pragma unroll
    for (int w = 0; w < TK_W; ++w) pos += (w < warp) ? s_warp[w] : 0;
    if (x >= pos && x < pos + loc) {
        for (int u = ub; u < ue; ++u) {
            const int n = (active_ids[u] >= hbm_e) ? 1 : (member_cnt[u] + TK_T - 1) / TK_T;
            if (x < pos + n) {
                s_res[0] = u;
                s_res[1] = (x - pos) * TK_T;
                break;
            }
            pos += n;
        }
    }
    __syncthreads();
    u_out = s_res[0];
    r0_out = s_res[1];
    return u_out >= 0;
}

// One CTA: output columns [col_cta, col_cta + 64) of HBM expert `e` for members [tok0, tok1) (tok1 - tok0 <= 8).
// GU: gate (wa) + up (wb) + SwiGLU into xd [P, N] bf16 (K = D, N = I, X rows by pair / top_k); !GU: down into
// y [P, N] fp32 (K = I, N = D). Per-chunk order: wait own copies, CTA barrier, refill the slot read one chunk ago.
// A gate/up scale block for chunks 4b..4b+3 is copied with chunk 4b (so every reader's wait covers it) into slot
// b % 2, which chunk 4b + 8 refills only after the barrier that follows chunk 4b + 3 (ST <= 5). The down scales are
// copied with chunk 0 and never refilled.
template <bool GU, int ST>
__device__ __forceinline__ void tk_cta(
    const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
    const uint8_t* __restrict__ wa_codes, const uint8_t* __restrict__ wa_scales,
    const uint8_t* __restrict__ wb_codes, const uint8_t* __restrict__ wb_scales,
    int K, int N, float limit, int e, int tok0, int tok1, int first, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ xd, float* __restrict__ y, int col_cta, TkSmem<GU, ST>& sm) {
    constexpr int NM = GU ? 2 : 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
    const int KG = K >> 5, KG4 = K >> 7;
    const int col0 = col_cta + warp * 16;
    const size_t rlo = (size_t)e * N + col0 + gq;
    const uint4* wc[NM][2];
#pragma unroll
    for (int m = 0; m < NM; ++m) {
        const uint8_t* cb = (m == 0) ? wa_codes : wb_codes;
#pragma unroll
        for (int h = 0; h < 2; ++h) wc[m][h] = reinterpret_cast<const uint4*>(cb + (rlo + 8 * h) * (size_t)(K >> 1)) + t;
    }
    // gate/up scale-block row of this lane: matrix lane / 16, half (lane / 8) % 2, row lane % 8
    const uint4* s4src = reinterpret_cast<const uint4*>(
        ((lane >> 4) ? wb_scales : wa_scales) + ((size_t)e * N + col0 + 8 * ((lane >> 3) & 1) + (lane & 7)) * (size_t)KG);
    // down scale block of this warp's 16 rows (KG uint4 = 16 * KG bytes)
    const uint4* sdsrc = reinterpret_cast<const uint4*>(wa_scales + ((size_t)e * N + col0) * (size_t)KG);
    // X copy: thread -> token row xr_r = tid / 16, 16B word q = tid % 16 of the chunk's 256B row segment; it lands
    // where lane 4 * xr_r + q / 4 reads word q % 4.
    const int xr_r = tid >> 4, q = tid & 15;
    const bool xv = tok0 + xr_r < tok1;
    const int xpr = xv ? members[first + tok0 + xr_r] : 0;
    const uint4* xs = (GU ? reinterpret_cast<const uint4*>(X + (size_t)(xpr / top_k) * x_stride)
                          : reinterpret_cast<const uint4*>(X + (size_t)xpr * K)) + q;
    auto issue = [&](int c) {
        if (c < KG4) {
            const int st = c % ST;
#pragma unroll
            for (int m = 0; m < NM; ++m)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    cpa16(&sm.w[st][warp][m][h][lane], wc[m][h] + 4 * c);
                }
            if constexpr (!GU) {
                if (c == 0)
                    for (int v = lane; v < KG; v += 32) cpa16(&sm.sd[warp][v], sdsrc + v);
            }
            if constexpr (GU) {
                if ((c & 3) == 0) cpa16(&sm.s4[(c >> 2) & 1][warp][lane], s4src + (c >> 2));
            }
            cpa16z(&sm.x[st][q & 3][4 * xr_r + (q >> 2)], xs + 16 * c, xv);
        }
        cpa_commit();
    };
    float acc[NM][4];
#pragma unroll
    for (int m = 0; m < NM; ++m) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f;
#pragma unroll
    for (int c = 0; c < ST - 1; ++c) issue(c);
    for (int c = 0; c < KG4; ++c) {
        cpa_wait<ST - 2>();
        __syncthreads();
        issue(c + ST - 1);
        const int st = c % ST;
        uint4 cw[NM][2];
        uint32_t cs[NM][2];
#pragma unroll
        for (int m = 0; m < NM; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                cw[m][h] = sm.w[st][warp][m][h][lane];
                const uint32_t sb = GU ? (reinterpret_cast<const uint32_t*>(&sm.s4[(c >> 2) & 1][warp][m * 16 + h * 8 + gq])[c & 3] >> (8 * t))
                                       : reinterpret_cast<const uint8_t*>(sm.sd[warp])[(h * 8 + gq) * KG + 4 * c + t];
                cs[m][h] = ue8m0_to_bf16x2(sb & 0xFFu);
            }
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const uint4 xa = sm.x[st][jj][lane];
#pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                const int j = 2 * jj + j2;
                uint32_t A[NM][4];
#pragma unroll
                for (int m = 0; m < NM; ++m) {
                    const uint32_t wl = u4_word(cw[m][0], j >> 1) >> ((j & 1) * 16);
                    const uint32_t wh = u4_word(cw[m][1], j >> 1) >> ((j & 1) * 16);
                    A[m][0] = mul2(e2m1x2_to_bf16x2(wl), cs[m][0]);
                    A[m][1] = mul2(e2m1x2_to_bf16x2(wh), cs[m][1]);
                    A[m][2] = mul2(e2m1x2_to_bf16x2(wl >> 8), cs[m][0]);
                    A[m][3] = mul2(e2m1x2_to_bf16x2(wh >> 8), cs[m][1]);
                }
                const uint32_t b0 = u4_word(xa, j2 * 2), b1 = u4_word(xa, j2 * 2 + 1);
#pragma unroll
                for (int m = 0; m < NM; ++m) mma_m16n8k16(acc[m], A[m][0], A[m][1], A[m][2], A[m][3], b0, b1);
            }
        }
    }
    cpa_wait<0>();
    // acc[m]: [0] (col gq, token 2t), [1] (col gq, token 2t+1), [2] (col gq+8, token 2t), [3] (col gq+8, token 2t+1)
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
        const int i = tok0 + 2 * t + s2;
        if (i < tok1) {
            const int pr = members[first + i];
            if constexpr (GU) {
                xd[(size_t)pr * N + col0 + gq] = __float2bfloat16_rn(swiglu_f32(acc[0][s2], acc[NM - 1][s2], limit));
                xd[(size_t)pr * N + col0 + gq + 8] = __float2bfloat16_rn(swiglu_f32(acc[0][2 + s2], acc[NM - 1][2 + s2], limit));
            } else {
                y[(size_t)pr * N + col0 + gq] = acc[0][s2];
                y[(size_t)pr * N + col0 + gq + 8] = acc[0][2 + s2];
            }
        }
    }
}

constexpr int TK_GU_ST = 2;
constexpr int TK_DN_ST = 3;

// --------------------------------------------------------------------------------------------------------------------
// V16 token-tile CTA (TF_DS_MXFP4_V16=0 keeps the V15 kernels). V12-V15's tk_cta is issue bound on GB300: 280 SASS
// instructions a K chunk a warp, of which 16 are HMMAs and 192 the E2M1 decode (per MMA: 4 byte shifts, 4
// e2m1x2 -> bf16x2 conversions and 4 bf16x2 scale multiplies). sm_103a's cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 (one
// F2FP with a byte-selected source and the UE8M0 scale as an operand) does all three in one instruction: 5 instead
// of 13 instructions an MMA, 156 a chunk. The scaled conversion of every E2M1 pair and UE8M0 scale 0..254 is
// bit-identical to fma.rn.bf16x2(cvt(e2m1x2), ue8m0_to_bf16x2(s), -0) (exhaustively checked on GB300; 255 is the MX
// NaN scale), and every output keeps tk_cta's single sequential FP32 MMA chain over K with the same A and B
// fragments, so V16 outputs are bit-identical to V12-V15 (and V10-V11) for any R. With the decode cut, gate/up runs
// within 7% of the same loop with no MMAs or decode at all (copy-structure bound: ~5.7 TB/s at I = 1152, R = 128),
// and down is bound by its short CTAs (I / 128 chunks), which tk_dn16 amortizes over several column tiles. GB300
// (Zipf 1.0, cold L2, gate/up + down vs V15): I = 1152 -10 to -17% at R = 9-128, I = 2304 -8 to -15%, Grace split
// (I = 2304, 70 Grace experts, C2C bound) -3 to -8%; the same decode in the low-R kernels: -1 to -14% at R <= 8.
// Measured and dropped: gate/up CTAs over 2 column tiles (+3 to +14% at R <= 37), down rings of 5, down over 8
// tiles, and the split kernels' HBM tiles over several tiles or uncapped (+5 to +20%: fewer, larger HBM units
// interleave worse with the Grace tiles; 124 / 144 registers).
// --------------------------------------------------------------------------------------------------------------------
#if DSV41_FP_NATIVE && (defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
#define DSV41_F2S 1
#else
#define DSV41_F2S 0
#endif

// Bytes 0..3 of the E2M1 word w as four bf16x2, each times the UE8M0 scale s (s16 = s * 0x101).
__device__ __forceinline__ void dq4_e2m1(uint32_t w, uint32_t s16, uint32_t (&r)[4]) {
#if DSV41_F2S
    asm("{ .reg .b8 a0, a1, a2, a3; .reg .b16 sc, sh;\n"
        "mov.b32 {sc, sh}, %4;\n"
        "mov.b32 {a0, a1, a2, a3}, %5;\n"
        "cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %0, a0, sc;\n"
        "cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %1, a1, sc;\n"
        "cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %2, a2, sc;\n"
        "cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 %3, a3, sc; }"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s16), "r"(w));
#else
    const uint32_t sc = ue8m0_to_bf16x2(s16 & 0xFFu);
    r[0] = mul2(e2m1x2_to_bf16x2(w), sc);
    r[1] = mul2(e2m1x2_to_bf16x2(w >> 8), sc);
    r[2] = mul2(e2m1x2_to_bf16x2(w >> 16), sc);
    r[3] = mul2(e2m1x2_to_bf16x2(w >> 24), sc);
#endif
}

// tk_cta with the scaled decode (one 64-column tile: same copies, ring and outputs as tk_cta). ST: ring depth (2..5).
template <bool GU, int ST>
__device__ __forceinline__ void tk_cta16(
    const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
    const uint8_t* __restrict__ wa_codes, const uint8_t* __restrict__ wa_scales,
    const uint8_t* __restrict__ wb_codes, const uint8_t* __restrict__ wb_scales,
    int K, int N, float limit, int e, int tok0, int tok1, int first, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ xd, float* __restrict__ y, int col_cta, TkSmem<GU, ST>& sm) {
    static_assert(ST >= 2 && ST <= 5, "ring depth");
    constexpr int NM = GU ? 2 : 1;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
    const int KG = K >> 5, KG4 = K >> 7;
    const int col0 = col_cta + warp * 16;
    const size_t rlo = (size_t)e * N + col0 + gq;
    const uint4* wc[NM][2];
#pragma unroll
    for (int m = 0; m < NM; ++m) {
        const uint8_t* cb = (m == 0) ? wa_codes : wb_codes;
#pragma unroll
        for (int h = 0; h < 2; ++h) wc[m][h] = reinterpret_cast<const uint4*>(cb + (rlo + 8 * h) * (size_t)(K >> 1)) + t;
    }
    const uint4* s4src = reinterpret_cast<const uint4*>(
        ((lane >> 4) ? wb_scales : wa_scales) + ((size_t)e * N + col0 + 8 * ((lane >> 3) & 1) + (lane & 7)) * (size_t)KG);
    const uint4* sdsrc = reinterpret_cast<const uint4*>(wa_scales + ((size_t)e * N + col0) * (size_t)KG);
    const int xr_r = tid >> 4, q = tid & 15;
    const bool xv = tok0 + xr_r < tok1;
    const int xpr = xv ? members[first + tok0 + xr_r] : 0;
    const uint4* xs = (GU ? reinterpret_cast<const uint4*>(X + (size_t)(xpr / top_k) * x_stride)
                          : reinterpret_cast<const uint4*>(X + (size_t)xpr * K)) + q;
    auto issue = [&](int c) {
        if (c < KG4) {
            const int st = c % ST;
#pragma unroll
            for (int m = 0; m < NM; ++m)
#pragma unroll
                for (int h = 0; h < 2; ++h) cpa16(&sm.w[st][warp][m][h][lane], wc[m][h] + 4 * c);
            if constexpr (!GU) {
                if (c == 0)
                    for (int v = lane; v < KG; v += 32) cpa16(&sm.sd[warp][v], sdsrc + v);
            }
            if constexpr (GU) {
                if ((c & 3) == 0) cpa16(&sm.s4[(c >> 2) & 1][warp][lane], s4src + (c >> 2));
            }
            cpa16z(&sm.x[st][q & 3][4 * xr_r + (q >> 2)], xs + 16 * c, xv);
        }
        cpa_commit();
    };
    float acc[NM][4];
#pragma unroll
    for (int m = 0; m < NM; ++m) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f;
#pragma unroll
    for (int c = 0; c < ST - 1; ++c) issue(c);
    for (int c = 0; c < KG4; ++c) {
        cpa_wait<ST - 2>();
        __syncthreads();
        issue(c + ST - 1);
        const int st = c % ST;
        uint4 cw[NM][2];
        uint32_t cs[NM][2];
#pragma unroll
        for (int m = 0; m < NM; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                cw[m][h] = sm.w[st][warp][m][h][lane];
                const uint32_t sb = GU ? (reinterpret_cast<const uint32_t*>(&sm.s4[(c >> 2) & 1][warp][m * 16 + h * 8 + gq])[c & 3] >> (8 * t))
                                       : reinterpret_cast<const uint8_t*>(sm.sd[warp])[(h * 8 + gq) * KG + 4 * c + t];
                cs[m][h] = (sb & 0xFFu) * 0x101u;
            }
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const uint4 xa = sm.x[st][jj][lane];
            uint32_t A[NM][2][4];
#pragma unroll
            for (int m = 0; m < NM; ++m)
#pragma unroll
                for (int h = 0; h < 2; ++h) dq4_e2m1(u4_word(cw[m][h], jj), cs[m][h], A[m][h]);
#pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                const uint32_t b0 = u4_word(xa, j2 * 2), b1 = u4_word(xa, j2 * 2 + 1);
#pragma unroll
                for (int m = 0; m < NM; ++m)
                    mma_m16n8k16(acc[m], A[m][0][2 * j2], A[m][1][2 * j2], A[m][0][2 * j2 + 1], A[m][1][2 * j2 + 1], b0, b1);
            }
        }
    }
    cpa_wait<0>();
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
        const int i = tok0 + 2 * t + s2;
        if (i < tok1) {
            const int pr = members[first + i];
            if constexpr (GU) {
                xd[(size_t)pr * N + col0 + gq] = __float2bfloat16_rn(swiglu_f32(acc[0][s2], acc[NM - 1][s2], limit));
                xd[(size_t)pr * N + col0 + gq + 8] = __float2bfloat16_rn(swiglu_f32(acc[0][2 + s2], acc[NM - 1][2 + s2], limit));
            } else {
                y[(size_t)pr * N + col0 + gq] = acc[0][s2];
                y[(size_t)pr * N + col0 + gq + 8] = acc[0][2 + s2];
            }
        }
    }
}

template <int ST>
struct Tk16DnSmem {
    uint4 x[ST][4][32];
    uint4 w[ST][TK_W][1][2][32];
    uint4 sd[2][TK_W][TK_DN_KG];
};

// Down tk_cta16 for nct consecutive 64-column tiles [col_cta, col_cta + 64 * nct) streamed through one cp.async ring
// (chunk g = tile * KG4 + c; each tile's MMA chains, copies and outputs are tk_cta's): one CTA prologue and pipeline
// fill per nct tiles instead of per tile (down CTAs are only I / 128 chunks long). The scale blocks alternate between
// two slots by tile (refilled with a tile's chunk 0, after every reader of the tile two back passed the barrier:
// needs KG4 >= ST - 1).
template <int ST>
__device__ __forceinline__ void tk_dn16(
    int nct, const __nv_bfloat16* __restrict__ xd, const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales, int K, int N, int e, int tok0, int tok1, int first,
    const int* __restrict__ members, float* __restrict__ y, int col_cta, Tk16DnSmem<ST>& sm) {
    static_assert(ST >= 2 && ST <= 5, "ring depth");
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
    const int KG = K >> 5, KG4 = K >> 7;
    const size_t rlo = (size_t)e * N + col_cta + warp * 16 + gq;
    const size_t tile_codes = (size_t)64 * (K >> 1) / 16;  // uint4 per 64-row column tile
    const size_t tile_scales = (size_t)64 * KG / 16;       // uint4 per 64-row scale block
    const uint4* wc[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) wc[h] = reinterpret_cast<const uint4*>(w2_codes + (rlo + 8 * h) * (size_t)(K >> 1)) + t;
    const uint4* sdsrc = reinterpret_cast<const uint4*>(w2_scales + ((size_t)e * N + col_cta + warp * 16) * (size_t)KG);
    const int xr_r = tid >> 4, q = tid & 15;
    const bool xv = tok0 + xr_r < tok1;
    const int xpr = xv ? members[first + tok0 + xr_r] : 0;
    const uint4* xs = reinterpret_cast<const uint4*>(xd + (size_t)xpr * K) + q;
    const int G = nct * KG4;
    int it = 0, ic = 0;  // tile and chunk of the next copy
    auto issue = [&](int g) {
        if (g < G) {
            const int st = g % ST;
            const size_t wo = (size_t)it * tile_codes + 4 * ic;
#pragma unroll
            for (int h = 0; h < 2; ++h) cpa16(&sm.w[st][warp][0][h][lane], wc[h] + wo);
            if (ic == 0)
                for (int v = lane; v < KG; v += 32) cpa16(&sm.sd[it & 1][warp][v], sdsrc + it * tile_scales + v);
            cpa16z(&sm.x[st][q & 3][4 * xr_r + (q >> 2)], xs + 16 * ic, xv);
            if (++ic == KG4) {
                ic = 0;
                ++it;
            }
        }
        cpa_commit();
    };
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int g = 0; g < ST - 1; ++g) issue(g);
    int tile = 0, c = 0;
    for (int g = 0; g < G; ++g) {
        cpa_wait<ST - 2>();
        __syncthreads();
        issue(g + ST - 1);
        const int st = g % ST;
        uint4 cw[2];
        uint32_t cs[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            cw[h] = sm.w[st][warp][0][h][lane];
            cs[h] = reinterpret_cast<const uint8_t*>(sm.sd[tile & 1][warp])[(h * 8 + gq) * KG + 4 * c + t] * 0x101u;
        }
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const uint4 xa = sm.x[st][jj][lane];
            uint32_t A[2][4];
#pragma unroll
            for (int h = 0; h < 2; ++h) dq4_e2m1(u4_word(cw[h], jj), cs[h], A[h]);
#pragma unroll
            for (int j2 = 0; j2 < 2; ++j2)
                mma_m16n8k16(acc, A[0][2 * j2], A[1][2 * j2], A[0][2 * j2 + 1], A[1][2 * j2 + 1], u4_word(xa, j2 * 2),
                             u4_word(xa, j2 * 2 + 1));
        }
        if (++c == KG4) {
            // tile done: acc [0] (col gq, token 2t), [1] (gq, 2t + 1), [2] (gq + 8, 2t), [3] (gq + 8, 2t + 1)
            const int col0 = col_cta + tile * 64 + warp * 16;
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                const int i = tok0 + 2 * t + s2;
                if (i < tok1) {
                    const int pr = members[first + i];
                    y[(size_t)pr * N + col0 + gq] = acc[s2];
                    y[(size_t)pr * N + col0 + gq + 8] = acc[2 + s2];
                }
            }
            acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
            c = 0;
            ++tile;
        }
    }
    cpa_wait<0>();
}

#ifndef TK16_GU_ST
#define TK16_GU_ST 3
#endif
#ifndef TK16_DN_ST
#define TK16_DN_ST 3
#endif
#ifndef TK16_GU_MINB
#define TK16_GU_MINB 1
#endif
#ifndef TK16_DN_MINB
#define TK16_DN_MINB 1
#endif
#ifndef TK16_SGU_MINB
#define TK16_SGU_MINB 5
#endif
#ifndef TK16_SDN_MINB
#define TK16_SDN_MINB 5
#endif
constexpr int TK16_GU = TK16_GU_ST;
constexpr int TK16_DN = TK16_DN_ST;

}  // namespace dsv41_mxfp4

// HBM-only token-tile kernels. Grid: (min(P, maxu + ceil(P / 8)), N / 64), Block: 128. Same arguments as gu_sc2.
extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_mxfp4_gu_tk(const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
                     const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,
                     const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,
                     int D, int I, float limit,
                     const int* __restrict__ active_ids, const int* __restrict__ active_count,
                     const int* __restrict__ member_off, const int* __restrict__ member_cnt,
                     const int* __restrict__ members, __nv_bfloat16* __restrict__ xd) {
    __shared__ dsv41_mxfp4::TkSmem<true, dsv41_mxfp4::TK_GU_ST> sm;
    dsv41_mxfp4::pdl_wait();
    int u, r0;
    if (!dsv41_mxfp4::tk_tile(active_ids, member_cnt, active_count[0], 0x7fffffff, blockIdx.x, u, r0)) return;
    dsv41_mxfp4::tk_cta<true, dsv41_mxfp4::TK_GU_ST>(X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales, D, I,
                                                    limit, active_ids[u], r0, min(member_cnt[u], r0 + dsv41_mxfp4::TK_T),
                                                    member_off[u], members, xd, nullptr, blockIdx.y * 64, sm);
    dsv41_mxfp4::pdl_launch();
}

extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_mxfp4_dn_tk(const __nv_bfloat16* __restrict__ xd,
                     const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,
                     int I, int D,
                     const int* __restrict__ active_ids, const int* __restrict__ active_count,
                     const int* __restrict__ member_off, const int* __restrict__ member_cnt,
                     const int* __restrict__ members, float* __restrict__ y) {
    __shared__ dsv41_mxfp4::TkSmem<false, dsv41_mxfp4::TK_DN_ST> sm;
    dsv41_mxfp4::pdl_wait();
    int u, r0;
    if (!dsv41_mxfp4::tk_tile(active_ids, member_cnt, active_count[0], 0x7fffffff, blockIdx.x, u, r0)) return;
    dsv41_mxfp4::tk_cta<false, dsv41_mxfp4::TK_DN_ST>(xd, 0, 1, w2_codes, w2_scales, w2_codes, w2_scales, I, D, 0.f,
                                                     active_ids[u], r0, min(member_cnt[u], r0 + dsv41_mxfp4::TK_T),
                                                     member_off[u], members, nullptr, y, blockIdx.y * 64, sm);
    dsv41_mxfp4::pdl_launch();
}

// Split HBM3e + Grace NVLink-C2C token-tile kernels. Grid: (min(P, maxu + ceil(P / 8)), N / 32), Block: 128 (same
// arguments as gu_sc2_split / dn_sc2_split). A host expert is one work item running the M16 C2C staging tile of
// gu_sc2_split on every 32-column CTA; HBM tiles run tk_cta on the first N / 64 column CTAs (the rest exit).
// V15 (TF_DS_MXFP4_V15=0 keeps the V14 grid mapping): the CTAs are mapped by their linear launch index, Grace units
// (host expert, 32 columns) spread uniformly among the HBM units (tile, 64 columns) -- see v15_place.
namespace dsv41_mxfp4 {

// V15 CTA placement. The Grace C2C tiles are bound by NVLink-C2C bandwidth (~345 of ~375 GB/s alone at R = 128,
// insensitive to cache hints and deeper prefetch) and run several times longer than an HBM tile, so where they sit
// in the launch order decides how much of the C2C time hides under the HBM work. The V14 grid (x: work tile, y:
// column tile) puts the host experts first in every column row, but the HBM tiles leave the upper half of the column
// rows (64-column CTAs on an N / 32 grid) empty: the last half of the launch is Grace-only, a C2C tail with the HBM
// work already done. Mapping the linear CTA index L over the NG Grace units and NH HBM units instead, with the Grace
// units spread uniformly over the first M positions (M = NG + NH: uniform interleave; M = NG: Grace first), keeps
// the C2C link busy from the first to the last wave. GB300 (I = 2304, 70 Grace experts, Zipf 1.0, cold L2): gate/up
// + down -13 to -18% at R = 16-128. Uniform beats Grace-first (+19 to +55% slower at R = 16-128: front-loaded Grace
// CTAs fill the SMs' CTA slots and starve the HBM tiles), 48-304 persistent Grace CTAs (+1 to +5% or worse) and
// front-weighted spreads; Grace-first wins only for the R <= 8 gate/up with one or two Grace experts (too few Grace
// CTAs to fill the link when spread). Measured and dropped: L2 evict-first / streaming / no-L1 Grace loads and a
// register prefetch of the next 512B group (Grace-only time within +-2%), down's Grace weights staged before
// griddepcontrol.wait with gate/up triggering its dependents early (+0.2%). Units are independent and every
// output keeps its CTA arithmetic, so outputs are bit-identical to V14 for any mapping. L >= NG + NH exits.
__device__ __forceinline__ bool v15_place(long L, long NG, long NH, bool grace_first, long& idx) {
    const long N = NG + NH;
    if (L >= N) {
        idx = -1;
        return false;
    }
    const long M = grace_first ? NG : N;
    if (L >= M) {
        idx = L - NG;
        return false;
    }
    const long g0 = (L * NG) / M, g1 = ((L + 1) * NG) / M;
    if (g1 != g0) {
        idx = g0;
        return true;
    }
    idx = L - g0;
    return false;
}

// V15: host experts (the first n_host active indices) and the token-tile total (one tile per host expert, ceil(cnt /
// TK_T) per HBM expert). All threads must call it.
__device__ __forceinline__ void v15_count(const int* __restrict__ active_ids, const int* __restrict__ member_cnt,
                                          int nact, int hbm_e, int& n_host, int& total) {
    __shared__ int s_t[TK_W], s_h[TK_W];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int tl = 0, h = 0;
    for (int u = tid; u < nact; u += 32 * TK_W) {
        const bool g = active_ids[u] >= hbm_e;
        tl += g ? 1 : (member_cnt[u] + TK_T - 1) / TK_T;
        h += g ? 1 : 0;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        tl += __shfl_xor_sync(0xffffffffu, tl, o);
        h += __shfl_xor_sync(0xffffffffu, h, o);
    }
    if (lane == 0) {
        s_t[warp] = tl;
        s_h[warp] = h;
    }
    __syncthreads();
    total = 0;
    n_host = 0;
#pragma unroll
    for (int w = 0; w < TK_W; ++w) {
        total += s_t[w];
        n_host += s_h[w];
    }
}

// Work of token-tile CTA (blockIdx.x, blockIdx.y) of a split kernel whose HBM tiles are NYH column tiles wide out
// of NYG = N / 32: V14 maps x to a tile (tk_tile) and y to the column tile; V15 maps the linear index (v15_place,
// uniform interleave). False: no work. All threads must call it.
template <bool V15>
__device__ __forceinline__ bool split_tile(const int* __restrict__ active_ids, const int* __restrict__ member_cnt,
                                           int nact, int hbm_e, int NYG, int NYH, int& u, int& r0, int& ytile) {
    if constexpr (!V15) {
        if (!tk_tile(active_ids, member_cnt, nact, hbm_e, blockIdx.x, u, r0)) return false;
        ytile = blockIdx.y;
        return active_ids[u] >= hbm_e || (int)blockIdx.y < NYH;
    } else {
        int n_host, total;
        v15_count(active_ids, member_cnt, nact, hbm_e, n_host, total);
        const long th = total - n_host;
        const long L = (long)blockIdx.y * gridDim.x + blockIdx.x;
        long idx;
        const bool g = v15_place(L, (long)n_host * NYG, th * NYH, false, idx);
        if (idx < 0) return false;
        int x;
        if (g) {
            x = (int)(idx % n_host);  // host tile x is host expert u = x (host experts first, one tile each)
            ytile = (int)(idx / n_host);
        } else {
            x = n_host + (int)(idx % th);
            ytile = (int)(idx / th);
        }
        return tk_tile(active_ids, member_cnt, nact, hbm_e, x, u, r0);
    }
}

template <bool V15>
__device__ __forceinline__ void gu_tk_split_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,
    const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,
    const uint8_t* __restrict__ host_w1_codes, const uint8_t* __restrict__ host_w1_scales,
    const uint8_t* __restrict__ host_w3_codes, const uint8_t* __restrict__ host_w3_scales,
    int hbm_e, int D, int I, float limit,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members, __nv_bfloat16* __restrict__ xd) {
    constexpr size_t TK_B = sizeof(TkSmem<true, TK_GU_ST>);
    constexpr size_t HO_B = 4 * 8 * 32 * sizeof(uint4) + 4 * 8 * 160;
    __shared__ __align__(16) uint8_t smem[TK_B > HO_B ? TK_B : HO_B];
    pdl_wait();
    int u, r0, yt;
    if (!split_tile<V15>(active_ids, member_cnt, active_count[0], hbm_e, I >> 5, I >> 6, u, r0, yt)) return;
    const int cnt = member_cnt[u];
    const int slot = active_ids[u];
    if (slot >= hbm_e) {
        host_gate_up_tile<true>(X, x_stride, top_k, host_w1_codes, host_w1_scales, host_w3_codes, host_w3_scales, D, I,
                                limit, slot - hbm_e, cnt, member_off[u], members, xd,
                                reinterpret_cast<uint4(*)[8][32]>(smem),
                                reinterpret_cast<uint8_t(*)[8 * 160]>(smem + 4 * 8 * 32 * sizeof(uint4)), yt);
    } else {
        tk_cta<true, TK_GU_ST>(X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales, D, I, limit, slot, r0,
                               min(cnt, r0 + TK_T), member_off[u], members, xd, nullptr, yt * 64,
                               *reinterpret_cast<TkSmem<true, TK_GU_ST>*>(smem));
    }
    pdl_launch();
}

template <bool V15>
__device__ __forceinline__ void dn_tk_split_body(
    const __nv_bfloat16* __restrict__ xd,
    const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,
    const uint8_t* __restrict__ host_w2_codes, const uint8_t* __restrict__ host_w2_scales,
    int hbm_e, int I, int D,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members, float* __restrict__ y) {
    constexpr size_t TK_B = sizeof(TkSmem<false, TK_DN_ST>);
    constexpr size_t HO_B = 4 * 576 * sizeof(uint4) + 4 * 8 * 72;
    __shared__ __align__(16) uint8_t smem[TK_B > HO_B ? TK_B : HO_B];
    pdl_wait();
    int u, r0, yt;
    if (!split_tile<V15>(active_ids, member_cnt, active_count[0], hbm_e, D >> 5, D >> 6, u, r0, yt)) return;
    const int cnt = member_cnt[u];
    const int slot = active_ids[u];
    if (slot >= hbm_e) {
        host_down_tile<true>(xd, host_w2_codes, host_w2_scales, I, D, slot - hbm_e, cnt, member_off[u], members, y,
                             reinterpret_cast<uint4(*)[576]>(smem),
                             reinterpret_cast<uint8_t(*)[8 * 72]>(smem + 4 * 576 * sizeof(uint4)), yt);
    } else {
        tk_cta<false, TK_DN_ST>(xd, 0, 1, w2_codes, w2_scales, w2_codes, w2_scales, I, D, 0.f, slot, r0,
                                min(cnt, r0 + TK_T), member_off[u], members, nullptr, y, yt * 64,
                                *reinterpret_cast<TkSmem<false, TK_DN_ST>*>(smem));
    }
    pdl_launch();
}

}  // namespace dsv41_mxfp4

#define DEF_GU_TK_SPLIT(NAME, V15, LB)                                                                                \
    extern "C" __global__ void __launch_bounds__ LB NAME(                                                             \
        const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,                                                 \
        const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,                                  \
        const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,                                  \
        const uint8_t* __restrict__ host_w1_codes, const uint8_t* __restrict__ host_w1_scales,                        \
        const uint8_t* __restrict__ host_w3_codes, const uint8_t* __restrict__ host_w3_scales,                        \
        int hbm_e, int D, int I, float limit,                                                                         \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members, __nv_bfloat16* __restrict__ xd) {                                            \
        dsv41_mxfp4::gu_tk_split_body<V15>(X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales,              \
                                           host_w1_codes, host_w1_scales, host_w3_codes, host_w3_scales, hbm_e, D, I, \
                                           limit, active_ids, active_count, member_off, member_cnt, members, xd);     \
    }
// V15 caps gate/up at 96 registers (5 CTAs an SM; 128 uncapped, 4): -3 to -5% at R = 9-128 (20 B spilled)
DEF_GU_TK_SPLIT(tf_dsv41_mxfp4_gu_tk_split, false, (128))
DEF_GU_TK_SPLIT(tf_dsv41_mxfp4_gu_tk_split15, true, (128, 5))

#define DEF_DN_TK_SPLIT(NAME, V15)                                                                                    \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                           \
        const __nv_bfloat16* __restrict__ xd,                                                                         \
        const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,                                  \
        const uint8_t* __restrict__ host_w2_codes, const uint8_t* __restrict__ host_w2_scales,                        \
        int hbm_e, int I, int D,                                                                                      \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members, float* __restrict__ y) {                                                     \
        dsv41_mxfp4::dn_tk_split_body<V15>(xd, w2_codes, w2_scales, host_w2_codes, host_w2_scales, hbm_e, I, D,       \
                                           active_ids, active_count, member_off, member_cnt, members, y);             \
    }
DEF_DN_TK_SPLIT(tf_dsv41_mxfp4_dn_tk_split, false)
DEF_DN_TK_SPLIT(tf_dsv41_mxfp4_dn_tk_split15, true)

// V16 split token-tile kernels: gu_tk_split15 / dn_tk_split15 (V15 Grace/HBM interleave, same Grace C2C tiles) with
// the HBM tiles on tk_cta16, capped at 96 registers like gu_tk_split15. Same grids and arguments.
namespace dsv41_mxfp4 {

__device__ __forceinline__ void gu_tk_split16_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,
    const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,
    const uint8_t* __restrict__ host_w1_codes, const uint8_t* __restrict__ host_w1_scales,
    const uint8_t* __restrict__ host_w3_codes, const uint8_t* __restrict__ host_w3_scales,
    int hbm_e, int D, int I, float limit,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members, __nv_bfloat16* __restrict__ xd) {
    constexpr size_t TK_B = sizeof(TkSmem<true, TK16_GU>);
    constexpr size_t HO_B = 4 * 8 * 32 * sizeof(uint4) + 4 * 8 * 160;
    __shared__ __align__(16) uint8_t smem[TK_B > HO_B ? TK_B : HO_B];
    pdl_wait();
    int u, r0, yt;
    if (!split_tile<true>(active_ids, member_cnt, active_count[0], hbm_e, I >> 5, I >> 6, u, r0, yt)) return;
    const int cnt = member_cnt[u];
    const int slot = active_ids[u];
    if (slot >= hbm_e) {
        host_gate_up_tile<true>(X, x_stride, top_k, host_w1_codes, host_w1_scales, host_w3_codes, host_w3_scales, D, I,
                                limit, slot - hbm_e, cnt, member_off[u], members, xd,
                                reinterpret_cast<uint4(*)[8][32]>(smem),
                                reinterpret_cast<uint8_t(*)[8 * 160]>(smem + 4 * 8 * 32 * sizeof(uint4)), yt);
    } else {
        tk_cta16<true, TK16_GU>(X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales, D, I, limit, slot, r0,
                                min(cnt, r0 + TK_T), member_off[u], members, xd, nullptr, yt * 64,
                                *reinterpret_cast<TkSmem<true, TK16_GU>*>(smem));
    }
    pdl_launch();
}

__device__ __forceinline__ void dn_tk_split16_body(
    const __nv_bfloat16* __restrict__ xd,
    const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,
    const uint8_t* __restrict__ host_w2_codes, const uint8_t* __restrict__ host_w2_scales,
    int hbm_e, int I, int D,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members, float* __restrict__ y) {
    constexpr size_t TK_B = sizeof(TkSmem<false, TK16_DN>);
    constexpr size_t HO_B = 4 * 576 * sizeof(uint4) + 4 * 8 * 72;
    __shared__ __align__(16) uint8_t smem[TK_B > HO_B ? TK_B : HO_B];
    pdl_wait();
    int u, r0, yt;
    if (!split_tile<true>(active_ids, member_cnt, active_count[0], hbm_e, D >> 5, D >> 6, u, r0, yt)) return;
    const int cnt = member_cnt[u];
    const int slot = active_ids[u];
    if (slot >= hbm_e) {
        host_down_tile<true>(xd, host_w2_codes, host_w2_scales, I, D, slot - hbm_e, cnt, member_off[u], members, y,
                             reinterpret_cast<uint4(*)[576]>(smem),
                             reinterpret_cast<uint8_t(*)[8 * 72]>(smem + 4 * 576 * sizeof(uint4)), yt);
    } else {
        tk_cta16<false, TK16_DN>(xd, 0, 1, w2_codes, w2_scales, w2_codes, w2_scales, I, D, 0.f, slot, r0,
                                 min(cnt, r0 + TK_T), member_off[u], members, nullptr, y, yt * 64,
                                 *reinterpret_cast<TkSmem<false, TK16_DN>*>(smem));
    }
    pdl_launch();
}

}  // namespace dsv41_mxfp4

extern "C" __global__ void __launch_bounds__(128, TK16_SGU_MINB)
tf_dsv41_mxfp4_gu_tk_split16(const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
                             const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,
                             const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,
                             const uint8_t* __restrict__ host_w1_codes, const uint8_t* __restrict__ host_w1_scales,
                             const uint8_t* __restrict__ host_w3_codes, const uint8_t* __restrict__ host_w3_scales,
                             int hbm_e, int D, int I, float limit,
                             const int* __restrict__ active_ids, const int* __restrict__ active_count,
                             const int* __restrict__ member_off, const int* __restrict__ member_cnt,
                             const int* __restrict__ members, __nv_bfloat16* __restrict__ xd) {
    dsv41_mxfp4::gu_tk_split16_body(X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales, host_w1_codes,
                                    host_w1_scales, host_w3_codes, host_w3_scales, hbm_e, D, I, limit, active_ids,
                                    active_count, member_off, member_cnt, members, xd);
}

extern "C" __global__ void __launch_bounds__(128, TK16_SDN_MINB)
tf_dsv41_mxfp4_dn_tk_split16(const __nv_bfloat16* __restrict__ xd,
                             const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,
                             const uint8_t* __restrict__ host_w2_codes, const uint8_t* __restrict__ host_w2_scales,
                             int hbm_e, int I, int D,
                             const int* __restrict__ active_ids, const int* __restrict__ active_count,
                             const int* __restrict__ member_off, const int* __restrict__ member_cnt,
                             const int* __restrict__ members, float* __restrict__ y) {
    dsv41_mxfp4::dn_tk_split16_body(xd, w2_codes, w2_scales, host_w2_codes, host_w2_scales, hbm_e, I, D, active_ids,
                                    active_count, member_off, member_cnt, members, y);
}

// V16 HBM-only token-tile kernels: gu_tk / dn_tk on tk_cta16 / tk_dn16. Same arguments; gate/up keeps gu_tk's grid,
// down's grid y is D / (64 * nct) for nct 64-column tiles a CTA. GB300 (I = 1152 and 2304, Zipf 1.0, cold L2): a
// 4-deep gate/up ring is 1-4% faster than 3-deep at R <= 37 and 1-3% slower at R >= 64 (gu_tk16s4 / gu_tk16); down
// is fastest with 2 tiles a CTA at R <= 16 and 5 above (D = 5120: 159.8 instead of 185.0 us at R = 128, I = 1152).
#define DEF_GU_TK16(NAME, ST)                                                                                         \
    extern "C" __global__ void __launch_bounds__(128, TK16_GU_MINB) NAME(                                             \
        const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,                                                 \
        const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,                                  \
        const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,                                  \
        int D, int I, float limit,                                                                                    \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members, __nv_bfloat16* __restrict__ xd) {                                            \
        __shared__ dsv41_mxfp4::TkSmem<true, ST> sm;                                                                  \
        dsv41_mxfp4::pdl_wait();                                                                                      \
        int u, r0;                                                                                                    \
        if (!dsv41_mxfp4::tk_tile(active_ids, member_cnt, active_count[0], 0x7fffffff, blockIdx.x, u, r0)) return;    \
        dsv41_mxfp4::tk_cta16<true, ST>(X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales, D, I, limit,    \
                                        active_ids[u], r0, min(member_cnt[u], r0 + dsv41_mxfp4::TK_T), member_off[u], \
                                        members, xd, nullptr, blockIdx.y * 64, sm);                                   \
        dsv41_mxfp4::pdl_launch();                                                                                    \
    }
DEF_GU_TK16(tf_dsv41_mxfp4_gu_tk16, dsv41_mxfp4::TK16_GU)
DEF_GU_TK16(tf_dsv41_mxfp4_gu_tk16s4, 4)

__device__ int tf_dsv41_mxfp4_v16_ok = DSV41_F2S;  // 1 when the V16 kernels have the scaled F2FP decode (read at load)

extern "C" __global__ void __launch_bounds__(128, TK16_DN_MINB)
tf_dsv41_mxfp4_dn_tk16(const __nv_bfloat16* __restrict__ xd,
                       const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,
                       int I, int D,
                       const int* __restrict__ active_ids, const int* __restrict__ active_count,
                       const int* __restrict__ member_off, const int* __restrict__ member_cnt,
                       const int* __restrict__ members, float* __restrict__ y) {
    __shared__ dsv41_mxfp4::Tk16DnSmem<dsv41_mxfp4::TK16_DN> sm;
    dsv41_mxfp4::pdl_wait();
    int u, r0;
    if (!dsv41_mxfp4::tk_tile(active_ids, member_cnt, active_count[0], 0x7fffffff, blockIdx.x, u, r0)) return;
    const int nct = D / (64 * (int)gridDim.y);  // grid y: D / (64 * nct) column CTAs of nct 64-column tiles
    dsv41_mxfp4::tk_dn16<dsv41_mxfp4::TK16_DN>(nct, xd, w2_codes, w2_scales, I, D, active_ids[u], r0,
                                               min(member_cnt[u], r0 + dsv41_mxfp4::TK_T), member_off[u], members, y,
                                               blockIdx.y * 64 * nct, sm);
    dsv41_mxfp4::pdl_launch();
}

// --------------------------------------------------------------------------------------------------------------------
// V13 low-R swap-AB decode kernels (R <= 8: every expert has at most 8 tokens, one n8 token tile). TF_DS_MXFP4_V13=0
// keeps gu_sc1 / dn_sc1 and their split forms. On GB300 the one-warp sc1 CTAs at R = 1 are bound by each warp's
// serial instruction stream and dependent-load latency, not by DRAM (hot L2 runs as fast as cold; ~4 cycles an
// instruction with ~1.4 warps a scheduler), so the R <= 8 kernels give a 16-column tile more warps and less latency:
//  1. Gate and up run in separate warps (one weight matrix a warp, 4 warps a 32-column CTA); the up warp hands its
//     accumulators to the gate warp through SMEM for the SwiGLU.
//  2. A warp's whole scale block (rows x K / 32 contiguous bytes) is copied once with the first K chunk as 16-byte
//     cp.async words instead of 4-byte copies every chunk.
//  3. The X words of a lane's own token and K group ride in the per-lane cp.async ring (L1-allocating: every column
//     tile of an expert reads the same rows), never copied for tokens past cnt (their words stay zero).
//  4. The four expert-map words are loaded together (one dependent round trip less before the first copies).
//  5. The down kernels map their expert and issue the first weight chunks before griddepcontrol.wait: the grouping
//     that wrote the expert map finished before the gate/up grid (their predecessor) passed its own wait, and the
//     weights are constant, so those copies overlap the gate/up tail; xd is read only after the wait.
// Every output keeps its single sequential FP32 MMA chain over K with the same A rows and B fragments as sc_warp, so
// gate/up and down outputs are bit-identical to gu_sc1 / dn_sc1 (and to every V10-V12 kernel) for any R. Measured and
// dropped: TMA bulk weight stages (fewer resident CTAs), 8-row warps, a software-pipelined chunk loop, and an intra-CTA
// warp split-K (2 / 4 / 8 K slices summed in fixed order: no faster, and not bit-identical).
// --------------------------------------------------------------------------------------------------------------------
namespace dsv41_mxfp4 {

__device__ __forceinline__ void cpa16ca(void* smem, const void* g) {
    const uint32_t sa = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(g) : "memory");
}

constexpr int LO_KG = 160;  // max scale bytes per row (K <= 5120): a 16-row block is <= 160 uint4
constexpr int LO_DN_ST = 3;        // down ring depth
constexpr int LO_GU_SPLIT_ST = 4;  // gate/up ring depth of the split kernel

template <int ST>
struct LoSmem {
    uint4 w[ST][2][32];  // lane-own code chunks (rows gq, gq + 8)
    uint4 x[ST][4][32];  // lane-own X words (token gq, K group t)
    uint4 s[LO_KG];      // 16 rows x KG scale bytes
};

// One warp: one weight matrix's rows [row0, row0 + 16) of HBM expert `e` (output columns of the decode) for its
// cnt <= 8 members. lo_start issues the weight copies of chunks 0 .. ST - 2 (and the scale block) without reading any
// earlier kernel's output; lo_run adds the X copies and runs the MMA chain into acc ([0] (row gq, token 2t),
// [1] (row gq, token 2t+1), [2] (row gq+8, token 2t), [3] (row gq+8, token 2t+1)).
template <int ST>
__device__ __forceinline__ void lo_issue_w(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int K,
                                           int N, int e, int row0, int c, LoSmem<ST>& sm) {
    const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
    if (c >= (K >> 7)) return;
    const int st = c % ST;
#pragma unroll
    for (int h = 0; h < 2; ++h)
        cpa16(&sm.w[st][h][lane],
              reinterpret_cast<const uint4*>(codes + ((size_t)e * N + row0 + gq + 8 * h) * (size_t)(K >> 1)) + t + 4 * c);
    if (c == 0) {
        const uint4* src = reinterpret_cast<const uint4*>(scales + ((size_t)e * N + row0) * (size_t)(K >> 5));
        for (int v = lane; v < (K >> 5); v += 32) cpa16(&sm.s[v], src + v);
    }
}

template <int ST>
__device__ __forceinline__ void lo_start(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int K,
                                         int N, int e, int row0, LoSmem<ST>& sm) {
#pragma unroll
    for (int c = 0; c < ST - 1; ++c) lo_issue_w<ST>(codes, scales, K, N, e, row0, c, sm);
}

template <bool GU, int ST, bool F2S = false>
__device__ __forceinline__ void lo_run(
    const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales, int K, int N, int e, int cnt, int first,
    const int* __restrict__ members, int row0, LoSmem<ST>& sm, float (&acc)[4]) {
    const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
    const int KG = K >> 5, KG4 = K >> 7;
    const bool xv = gq < cnt;
    const int pr = xv ? members[first + gq] : 0;
    const uint4* xr = (GU ? reinterpret_cast<const uint4*>(X + (size_t)((unsigned)pr / (unsigned)top_k) * x_stride)
                          : reinterpret_cast<const uint4*>(X + (size_t)pr * K)) + 4 * t;
    auto issue_x = [&](int c) {
        if (c < KG4 && xv) {
#pragma unroll
            for (int k = 0; k < 4; ++k) cpa16ca(&sm.x[c % ST][k][lane], xr + 16 * c + k);
        }
    };
    if (!xv) {  // tokens past cnt read zeros: their ring words are never copied
#pragma unroll
        for (int q = 0; q < ST; ++q)
#pragma unroll
            for (int k = 0; k < 4; ++k) sm.x[q][k][lane] = make_uint4(0u, 0u, 0u, 0u);
    }
    // group q = {X of chunk q} (+ the weights of chunks 0 .. ST - 2 issued by lo_start before group 0), then
    // group c = {weights + X of chunk c}: waiting for group c covers chunk c's copies either way.
#pragma unroll
    for (int q = 0; q < ST - 1; ++q) {
        issue_x(q);
        cpa_commit();
    }
    acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
    const uint8_t* sb = reinterpret_cast<const uint8_t*>(sm.s) + gq * KG + t;
    auto load = [&](int c, uint4& w0, uint4& w1, uint32_t& s0, uint32_t& s1, uint4 (&xx)[4]) {
        lo_issue_w<ST>(codes, scales, K, N, e, row0, c + ST - 1, sm);
        issue_x(c + ST - 1);
        cpa_commit();
        cpa_wait<ST - 1>();
        if (c == 0) __syncwarp();  // the scale block is copied by all lanes
        const int st = c % ST;
        w0 = sm.w[st][0][lane];
        w1 = sm.w[st][1][lane];
        s0 = F2S ? sb[4 * c] * 0x101u : ue8m0_to_bf16x2(sb[4 * c]);
        s1 = F2S ? sb[8 * KG + 4 * c] * 0x101u : ue8m0_to_bf16x2(sb[8 * KG + 4 * c]);
#pragma unroll
        for (int k = 0; k < 4; ++k) xx[k] = sm.x[st][k][lane];
    };
    auto deq = [&](const uint4& w0, const uint4& w1, uint32_t s0, uint32_t s1, uint32_t (&A)[8][4]) {
        if constexpr (F2S) {  // V16: scaled E2M1 conversion (bit-identical, see dq4_e2m1)
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                uint32_t a0[4], a1[4];
                dq4_e2m1(u4_word(w0, jj), s0, a0);
                dq4_e2m1(u4_word(w1, jj), s1, a1);
                A[2 * jj][0] = a0[0];
                A[2 * jj][1] = a1[0];
                A[2 * jj][2] = a0[1];
                A[2 * jj][3] = a1[1];
                A[2 * jj + 1][0] = a0[2];
                A[2 * jj + 1][1] = a1[2];
                A[2 * jj + 1][2] = a0[3];
                A[2 * jj + 1][3] = a1[3];
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t wl = u4_word(w0, j >> 1) >> ((j & 1) * 16);
                const uint32_t wh = u4_word(w1, j >> 1) >> ((j & 1) * 16);
                A[j][0] = mul2(e2m1x2_to_bf16x2(wl), s0);
                A[j][1] = mul2(e2m1x2_to_bf16x2(wh), s1);
                A[j][2] = mul2(e2m1x2_to_bf16x2(wl >> 8), s0);
                A[j][3] = mul2(e2m1x2_to_bf16x2(wh >> 8), s1);
            }
        }
    };
    uint4 w0, w1, xc[4];
    uint32_t s0, s1, A[8][4];
    for (int c = 0; c < KG4; ++c) {
        load(c, w0, w1, s0, s1, xc);
        deq(w0, w1, s0, s1, A);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            mma_m16n8k16(acc, A[j][0], A[j][1], A[j][2], A[j][3], u4_word(xc[j >> 1], (j & 1) * 2),
                         u4_word(xc[j >> 1], (j & 1) * 2 + 1));
    }
    cpa_wait<0>();
}

// Gate/up: a CTA of 2 * TPC warps owns TPC column tiles of 16 columns; warp 2 * tile runs the gate matrix and
// warp 2 * tile + 1 the up matrix. All threads of the CTA must call it (one CTA barrier).
template <int ST, int TPC, bool F2S = false>
__device__ __forceinline__ void lo_gu_cta(
    const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,
    const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,
    int D, int I, float limit, int e, int cnt, int first, const int* __restrict__ members,
    __nv_bfloat16* __restrict__ xd, int col_cta, LoSmem<ST>* sm, float (*xu)[4][32]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
    const int tile = warp >> 1, m = warp & 1;
    const int col0 = col_cta + 16 * tile;
    const uint8_t* cb = m ? w3_codes : w1_codes;
    const uint8_t* sbp = m ? w3_scales : w1_scales;
    float acc[4];
    lo_start<ST>(cb, sbp, D, I, e, col0, sm[warp]);
    lo_run<true, ST, F2S>(X, x_stride, top_k, cb, sbp, D, I, e, cnt, first, members, col0, sm[warp], acc);
    if (m) {
#pragma unroll
        for (int k = 0; k < 4; ++k) xu[tile][k][lane] = acc[k];
    }
    __syncthreads();
    if (!m) {
#pragma unroll
        for (int s2 = 0; s2 < 2; ++s2) {
            const int i = 2 * t + s2;
            if (i < cnt) {
                const int pr = members[first + i];
                xd[(size_t)pr * I + col0 + gq] = __float2bfloat16_rn(swiglu_f32(acc[s2], xu[tile][s2][lane], limit));
                xd[(size_t)pr * I + col0 + gq + 8] = __float2bfloat16_rn(swiglu_f32(acc[2 + s2], xu[tile][2 + s2][lane], limit));
            }
        }
    }
}

// Down: after lo_start (issued before griddepcontrol.wait), one warp owns columns [col0, col0 + 16).
template <int ST, bool F2S = false>
__device__ __forceinline__ void lo_dn_finish(
    const __nv_bfloat16* __restrict__ xd, const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,
    int I, int D, int e, int cnt, int first, const int* __restrict__ members, float* __restrict__ y, int col0,
    LoSmem<ST>& sm) {
    const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
    float acc[4];
    lo_run<false, ST, F2S>(xd, 0, 1, w2_codes, w2_scales, I, D, e, cnt, first, members, col0, sm, acc);
#pragma unroll
    for (int s2 = 0; s2 < 2; ++s2) {
        const int i = 2 * t + s2;
        if (i < cnt) {
            const int pr = members[first + i];
            y[(size_t)pr * D + col0 + gq] = acc[s2];
            y[(size_t)pr * D + col0 + gq + 8] = acc[2 + s2];
        }
    }
}

}  // namespace dsv41_mxfp4

// HBM-only low-R kernels (R <= 8). Gate/up grid: (maxu, I / 32), Block: 128, dynamic SMEM lo_gu_smem(ST) (two
// 16-column tiles of a gate and an up warp). Down grid: (maxu, D / 32), Block: 64 (two 16-column warps). Same arguments
// as gu_sc1 / dn_sc1.
#define DEF_GU_LO(NAME, ST, F2S)                                                                                       \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                           \
        const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,                                                 \
        const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,                                  \
        const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,                                  \
        int D, int I, float limit,                                                                                    \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members, __nv_bfloat16* __restrict__ xd) {                                            \
        extern __shared__ __align__(16) uint8_t lo_dsm[];                                                             \
        __shared__ float xu[2][4][32];                                                                                \
        const int u = blockIdx.x; /* < maxu <= E: the expert-map words are in bounds (unused past nact) */            \
        dsv41_mxfp4::pdl_wait();                                                                                      \
        const int nact = active_count[0], cnt = member_cnt[u], e = active_ids[u], first = member_off[u];              \
        if (u >= nact || cnt <= 0) return;                                                                            \
        dsv41_mxfp4::lo_gu_cta<ST, 2, F2S>(X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales, D, I, \
                                             limit, e, cnt, first, members, xd, blockIdx.y * 32,                      \
                                             reinterpret_cast<dsv41_mxfp4::LoSmem<ST>*>(lo_dsm), xu);          \
        dsv41_mxfp4::pdl_launch();                                                                                    \
    }
DEF_GU_LO(tf_dsv41_mxfp4_gu_lo4, 4, false)
DEF_GU_LO(tf_dsv41_mxfp4_gu_lo3, 3, false)
DEF_GU_LO(tf_dsv41_mxfp4_gu_lo4_16, 4, true)  // V16: scaled E2M1 decode (bit-identical)
DEF_GU_LO(tf_dsv41_mxfp4_gu_lo3_16, 3, true)

#define DEF_DN_LO(NAME, F2S)                                                                                          \
    extern "C" __global__ void __launch_bounds__(64) NAME(                                                            \
        const __nv_bfloat16* __restrict__ xd,                                                                         \
        const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,                                  \
        int I, int D,                                                                                                 \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members, float* __restrict__ y) {                                                     \
        __shared__ dsv41_mxfp4::LoSmem<dsv41_mxfp4::LO_DN_ST> sm[2];                                                  \
        /* the expert map and the weights may be read before the wait (see 5. above); xd only after it */             \
        const int u = blockIdx.x; /* < maxu <= E */                                                                   \
        const int nact = active_count[0], cnt = member_cnt[u], e = active_ids[u], first = member_off[u];              \
        if (u >= nact || cnt <= 0) return;                                                                            \
        const int warp = threadIdx.x >> 5, col0 = blockIdx.y * 32 + warp * 16;                                        \
        dsv41_mxfp4::lo_start<dsv41_mxfp4::LO_DN_ST>(w2_codes, w2_scales, I, D, e, col0, sm[warp]);                   \
        dsv41_mxfp4::pdl_wait();                                                                                      \
        dsv41_mxfp4::lo_dn_finish<dsv41_mxfp4::LO_DN_ST, F2S>(xd, w2_codes, w2_scales, I, D, e, cnt, first, members,  \
                                                              y, col0, sm[warp]);                                     \
        dsv41_mxfp4::pdl_launch();                                                                                    \
    }
DEF_DN_LO(tf_dsv41_mxfp4_dn_lo, false)
DEF_DN_LO(tf_dsv41_mxfp4_dn_lo16, true)  // V16: scaled E2M1 decode (bit-identical)

// Split HBM3e + Grace NVLink-C2C low-R kernels (R <= 8). Grids and arguments as gu_sc1_split / dn_sc1_split: host
// experts run the C2C staging tiles on every 32-column CTA; HBM experts run gu_lo's two 16-column gate/up tiles on
// every CTA (dynamic SMEM lo_gu_split_smem) and dn_lo's warps four to a 64-column CTA on the first D / 64 CTAs.
// V15 (TF_DS_MXFP4_V15=0 keeps the V14 grid mapping) maps the linear CTA index (v15_place): gate/up runs its Grace
// units first while they fit in about one wave (one or two Grace experts' 32-column tiles, too few to fill the C2C
// link when spread) and spreads them uniformly beyond; down always spreads them (its Grace units would otherwise be
// the upper half of the column rows, after every HBM CTA).
namespace dsv41_mxfp4 {

// Grace-first placement only while the Grace units fit in about one CTA an SM (152 SMs on GB300): GB300 R <= 8 gate/up
// with one or two Grace experts (72-144 CTAs at I = 2304) runs 4-15% faster Grace-first than uniform, with three or
// more (uniform routing) 5-18% slower.
constexpr long kV15FrontCtas = 160;

// Work of low-R CTA (blockIdx.x, blockIdx.y): active index u and column tile. HBM units are NYH column tiles of an
// expert out of NYG = N / 32 for a Grace one. a0 / a1: active_ids[lane] / [lane + 32] (nact <= 64 <= E), loaded
// with active_count so the mapping costs no extra dependent load.
template <bool V15>
__device__ __forceinline__ bool lo_split_unit(int nact, int a0, int a1, int hbm_e, int NYG, int NYH, bool grace_first,
                                              int& u, int& ytile) {
    if constexpr (!V15) {
        u = blockIdx.x;
        ytile = blockIdx.y;
        return u < nact;
    } else {
        // nact <= P <= 64 at R <= 8: each warp counts the host experts (no barrier, one coalesced load a lane)
        const int lane = threadIdx.x & 31;
        const int n_host = __popc(__ballot_sync(0xffffffffu, lane < nact && a0 >= hbm_e)) +
                           __popc(__ballot_sync(0xffffffffu, lane + 32 < nact && a1 >= hbm_e));
        const int n_hbm = nact - n_host;
        long idx;
        const long ng = (long)n_host * NYG;
        const bool g = v15_place((long)blockIdx.y * gridDim.x + blockIdx.x, ng, (long)n_hbm * NYH,
                                 grace_first && ng <= kV15FrontCtas, idx);
        if (idx < 0) return false;
        if (g) {
            u = (int)(idx % n_host);
            ytile = (int)(idx / n_host);
        } else {
            u = n_host + (int)(idx % n_hbm);
            ytile = (int)(idx / n_hbm);
        }
        return true;
    }
}

template <bool V15, bool F2S = false>
__device__ __forceinline__ void gu_lo_split_body(
    const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,
    const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,
    const uint8_t* __restrict__ host_w1_codes, const uint8_t* __restrict__ host_w1_scales,
    const uint8_t* __restrict__ host_w3_codes, const uint8_t* __restrict__ host_w3_scales,
    int hbm_e, int D, int I, float limit,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members, __nv_bfloat16* __restrict__ xd, uint8_t* lo_dsm) {
    __shared__ float xu[2][4][32];
    pdl_wait();
    const int lane = threadIdx.x & 31;
    const int nact = active_count[0];
    const int a0 = V15 ? active_ids[lane] : 0, a1 = V15 ? active_ids[lane + 32] : 0;
    int u, yt;
    if (!lo_split_unit<V15>(nact, a0, a1, hbm_e, I >> 5, I >> 5, true, u, yt)) return;
    // u < maxu <= E: the expert-map words are in bounds (unused past nact)
    const int cnt = member_cnt[u], slot = active_ids[u], first = member_off[u];
    if (cnt <= 0) return;
    if (slot >= hbm_e) {
        host_gate_up_tile<false>(X, x_stride, top_k, host_w1_codes, host_w1_scales, host_w3_codes, host_w3_scales, D, I,
                                 limit, slot - hbm_e, cnt, first, members, xd, reinterpret_cast<uint4(*)[8][32]>(lo_dsm),
                                 reinterpret_cast<uint8_t(*)[8 * 160]>(lo_dsm + 4 * 8 * 32 * sizeof(uint4)), yt);
    } else {
        lo_gu_cta<LO_GU_SPLIT_ST, 2, F2S>(X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales, D, I, limit,
                                          slot, cnt, first, members, xd, yt * 32,
                                          reinterpret_cast<LoSmem<LO_GU_SPLIT_ST>*>(lo_dsm), xu);
    }
    pdl_launch();
}

template <bool V15, bool F2S = false>
__device__ __forceinline__ void dn_lo_split_body(
    const __nv_bfloat16* __restrict__ xd,
    const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,
    const uint8_t* __restrict__ host_w2_codes, const uint8_t* __restrict__ host_w2_scales,
    int hbm_e, int I, int D,
    const int* __restrict__ active_ids, const int* __restrict__ active_count,
    const int* __restrict__ member_off, const int* __restrict__ member_cnt,
    const int* __restrict__ members, float* __restrict__ y) {
    constexpr size_t LO_B = 4 * sizeof(LoSmem<LO_DN_ST>);
    constexpr size_t HO_B = 4 * 576 * sizeof(uint4) + 4 * 8 * 72;
    __shared__ __align__(16) uint8_t smem[LO_B > HO_B ? LO_B : HO_B];
    // the expert map and the weights may be read before the wait (see 5. above); xd only after it
    const int lane = threadIdx.x & 31;
    const int nact = active_count[0];
    const int a0 = V15 ? active_ids[lane] : 0, a1 = V15 ? active_ids[lane + 32] : 0;
    int u, yt;
    if (!lo_split_unit<V15>(nact, a0, a1, hbm_e, D >> 5, D >> 6, false, u, yt)) return;
    const int cnt = member_cnt[u], slot = active_ids[u], first = member_off[u];  // u < maxu <= E
    if (cnt <= 0) return;
    if (slot >= hbm_e) {
        pdl_wait();
        host_down_tile<false>(xd, host_w2_codes, host_w2_scales, I, D, slot - hbm_e, cnt, first, members, y,
                              reinterpret_cast<uint4(*)[576]>(smem),
                              reinterpret_cast<uint8_t(*)[8 * 72]>(smem + 4 * 576 * sizeof(uint4)), yt);
    } else {
        if (yt >= (D >> 6)) return;
        const int warp = threadIdx.x >> 5, col0 = yt * 64 + warp * 16;
        auto& sm = reinterpret_cast<LoSmem<LO_DN_ST>*>(smem)[warp];
        lo_start<LO_DN_ST>(w2_codes, w2_scales, I, D, slot, col0, sm);
        pdl_wait();
        lo_dn_finish<LO_DN_ST, F2S>(xd, w2_codes, w2_scales, I, D, slot, cnt, first, members, y, col0, sm);
    }
    pdl_launch();
}

}  // namespace dsv41_mxfp4

#define DEF_GU_LO_SPLIT(NAME, V15, F2S)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                           \
        const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,                                                 \
        const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,                                  \
        const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,                                  \
        const uint8_t* __restrict__ host_w1_codes, const uint8_t* __restrict__ host_w1_scales,                        \
        const uint8_t* __restrict__ host_w3_codes, const uint8_t* __restrict__ host_w3_scales,                        \
        int hbm_e, int D, int I, float limit,                                                                         \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members, __nv_bfloat16* __restrict__ xd) {                                            \
        extern __shared__ __align__(16) uint8_t lo_dsm[];                                                             \
        dsv41_mxfp4::gu_lo_split_body<V15, F2S>(X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales,         \
                                           host_w1_codes, host_w1_scales, host_w3_codes, host_w3_scales, hbm_e, D, I, \
                                           limit, active_ids, active_count, member_off, member_cnt, members, xd,      \
                                           lo_dsm);                                                                   \
    }
DEF_GU_LO_SPLIT(tf_dsv41_mxfp4_gu_lo_split, false, false)
DEF_GU_LO_SPLIT(tf_dsv41_mxfp4_gu_lo_split15, true, false)
DEF_GU_LO_SPLIT(tf_dsv41_mxfp4_gu_lo_split16, true, true)  // V16: V15 mapping + scaled E2M1 decode (bit-identical)

#define DEF_DN_LO_SPLIT(NAME, V15, F2S)                                                                                \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                           \
        const __nv_bfloat16* __restrict__ xd,                                                                         \
        const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,                                  \
        const uint8_t* __restrict__ host_w2_codes, const uint8_t* __restrict__ host_w2_scales,                        \
        int hbm_e, int I, int D,                                                                                      \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members, float* __restrict__ y) {                                                     \
        dsv41_mxfp4::dn_lo_split_body<V15, F2S>(xd, w2_codes, w2_scales, host_w2_codes, host_w2_scales, hbm_e, I, D,  \
                                           active_ids, active_count, member_off, member_cnt, members, y);             \
    }
DEF_DN_LO_SPLIT(tf_dsv41_mxfp4_dn_lo_split, false, false)
DEF_DN_LO_SPLIT(tf_dsv41_mxfp4_dn_lo_split15, true, false)
DEF_DN_LO_SPLIT(tf_dsv41_mxfp4_dn_lo_split16, true, true)  // V16: V15 mapping + scaled E2M1 decode (bit-identical)

// --------------------------------------------------------------------------------------------------------------------
// V14 Grace-split gate/up for R > 64 (TF_DS_MXFP4_V14=0 keeps gu_tk_split). Same grid and arguments as gu_tk_split:
// a host expert is one work item running the M16 C2C staging tile on every 32-column CTA; an HBM work tile (expert,
// 8 tokens) runs gu_lo_split's 32-column gate/up CTA (lo_gu_cta: gate and up in separate warps, per-warp cp.async
// rings, dynamic SMEM lo_gu_smem(LO_GU_SPLIT_ST)) on every CTA, where gu_tk_split's 64-column HBM tiles leave half
// of its I / 32 CTAs idle. Outputs keep the single sequential FP32 MMA chain over K of tk_cta / sc_warp, so they are
// bit-identical to V10-V13 for any R. GB300 (I = 2304, 70 Grace experts, Zipf 1.0, cold L2): gate/up -2.0 to -2.8% at
// R = 96 and 128, even at R = 48 and 64, slower at R = 16 and 32. Measured and dropped (bit-identical, all slower):
// the same CTA on HBM-only tiles (gu_tk -> +4 to +28% at R = 16-128, I = 1152), dn_lo's warps on the down tiles
// with the weight prefetch before griddepcontrol.wait (+6 to +30%, HBM and split), and an 8-warp gu_tk (gate and up
// warps sharing the CTA's X ring, 52 instead of 72 registers: +7 to +14%). gu_tk / dn_tk are not register or
// occupancy bound at R >= 16.
// --------------------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_mxfp4_gu_tl_split(const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,
                           const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,
                           const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,
                           const uint8_t* __restrict__ host_w1_codes, const uint8_t* __restrict__ host_w1_scales,
                           const uint8_t* __restrict__ host_w3_codes, const uint8_t* __restrict__ host_w3_scales,
                           int hbm_e, int D, int I, float limit,
                           const int* __restrict__ active_ids, const int* __restrict__ active_count,
                           const int* __restrict__ member_off, const int* __restrict__ member_cnt,
                           const int* __restrict__ members, __nv_bfloat16* __restrict__ xd) {
    extern __shared__ __align__(16) uint8_t lo_dsm[];
    __shared__ float xu[2][4][32];
    dsv41_mxfp4::pdl_wait();
    int u, r0;
    if (!dsv41_mxfp4::tk_tile(active_ids, member_cnt, active_count[0], hbm_e, blockIdx.x, u, r0)) return;
    const int cnt = member_cnt[u];
    const int slot = active_ids[u];
    if (slot >= hbm_e) {
        dsv41_mxfp4::host_gate_up_tile<true>(
            X, x_stride, top_k, host_w1_codes, host_w1_scales, host_w3_codes, host_w3_scales, D, I, limit,
            slot - hbm_e, cnt, member_off[u], members, xd, reinterpret_cast<uint4(*)[8][32]>(lo_dsm),
            reinterpret_cast<uint8_t(*)[8 * 160]>(lo_dsm + 4 * 8 * 32 * sizeof(uint4)));
    } else {
        dsv41_mxfp4::lo_gu_cta<dsv41_mxfp4::LO_GU_SPLIT_ST, 2>(
            X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales, D, I, limit, slot,
            min(cnt - r0, dsv41_mxfp4::TK_T), member_off[u] + r0, members, xd, blockIdx.y * 32,
            reinterpret_cast<dsv41_mxfp4::LoSmem<dsv41_mxfp4::LO_GU_SPLIT_ST>*>(lo_dsm), xu);
    }
    dsv41_mxfp4::pdl_launch();
}

// --------------------------------------------------------------------------------------------------------------------
// TF_DS_MXFP4_TC: Blackwell tcgen05 block-scaled tensor-core decode MoE (sm_100a / sm_103a only).
// sm_103a has no warp-level block-scaled or FP4 mma.sync (ptxas rejects them; FP8 mma.sync lowers to F2FP + HMMA.F16),
// so this path issues `tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X` (UTCQMMA): A = 128 weight
// rows of E2M1 (gate rows 0-63 + up rows 64-127 for gate/up, 128 w2 rows for down), B = the expert's tokens as E4M3,
// UE8M0 block-32 scales for both, FP32 accumulators in tensor memory. The MXFP4 codes are copied unchanged into the
// 16U4_ALIGN16B SMEM form tcgen05 reads (8 code bytes in each 16-byte slot), so the weights see no software
// dequantization. Activations are quantized once per token and 32-element block (E4M3 + UE8M0; the down input by the
// gate/up epilogue). Each token's outputs depend only on its own row (per-row quantization, fixed K order, no
// atomics): row-invariant and deterministic, with numerics that differ from the BF16-activation V10 kernels by design.
// Opt-in (TF_DS_MXFP4_TC=1): on GB300 it measures 1.6-2x slower than the V10 swap-AB kernels (latency-bound CTAs).
// --------------------------------------------------------------------------------------------------------------------
#if (defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL))
#define DSV41_TC 1
#else
#define DSV41_TC 0
#endif
__device__ int tf_dsv41_mxfp4_tc_ok = DSV41_TC;  // 1 in a tcgen05-capable device image (read by the host at load)

namespace dsv41_tc {

constexpr int A_BYTES = 16384;  // 128 rows x 128 K as 16 x (8B codes + 8B pad) per row
constexpr int SF_BYTES = 512;   // one 128 x 4 UE8M0 scale atom

constexpr int NA = 3;            // A tile ring depth (filled from registers just before use)
constexpr int PF = 6;            // register prefetch depth of the weight codes and scales (stages)
__host__ __device__ constexpr int b_bytes(int nmax) { return nmax * 128; }
__host__ __device__ constexpr int nbr(int nmax) { return nmax <= 32 ? 8 : nmax <= 64 ? 6 : 4; }  // token ring depth
// Dynamic SMEM: 1024B header (barriers, TMEM base, token table), NA A tiles + scale atoms, nbr token tiles + atoms.
__host__ __device__ constexpr int smem_bytes(int nmax) {
    return 1024 + NA * (A_BYTES + SF_BYTES) + nbr(nmax) * (b_bytes(nmax) + SF_BYTES);
}

#if DSV41_TC
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t desc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
    return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
           ((uint64_t)((sbo >> 4) & 0x3FFF) << 32) | (1ull << 46);
}
__device__ __forceinline__ void cpa16(uint32_t s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(g) : "memory");
}
__device__ __forceinline__ void cpa4(uint32_t s, const void* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(g) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    uint32_t ok;
    do {
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    } while (!ok);
}
__device__ __forceinline__ void ld16(uint32_t taddr, uint32_t (&r)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
                 : "r"(taddr));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
#endif

// UE8M0 exponent s with |v| * 2^-s <= 448 for the block max `amax` (0 -> byte 0).
__device__ __forceinline__ int e4m3_block_exp(float amax) {
    const uint32_t b = __float_as_uint(amax);
    const int eb = (int)((b >> 23) & 0xFFu);
    if (eb == 0) return -127;
    int s = eb - 127 - 8;
    if (amax > __uint_as_float((uint32_t)(s + 127 + 8) << 23) * 1.75f) s += 1;
    return max(-127, min(127, s));
}
__device__ __forceinline__ uint32_t e4m3_q(float v, int s) {
    const float x = v * __uint_as_float((uint32_t)max(1, min(254, 127 - s)) << 23);
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.f), "f"(x));
    return r & 0xFFu;
}

// One CTA (160 threads): 128 A rows (`arow[m]` codes / `srow[m]` scales, K/2 and K/32 bytes a row) against the
// expert's `cnt` tokens (`brow[n]` E4M3 rows of K bytes, `bsrow[n]` scale rows of K/32 bytes). Leaves FP32 D[m][n]
// in TMEM and returns the TMEM base (the caller reads D with warps 0-3, then frees TMEM with tc_free). Warps 0-3
// produce: packed codes and scales register-staged PF stages ahead (8 LDG.64 + 1 LDG.32 a thread a stage) and
// stored into an NA-deep ring of tcgen05 A tiles (8B codes in 16B slots; the pad bytes are ignored), tokens by
// cp.async nbr - 2 stages ahead into their own ring. Warp 4 issues the MMAs (K = 128 a stage: 2 scale copies +
// 4 MMAs) off full/empty mbarriers, so neither side waits on the other's latency.
template <int NMAX>
__device__ __forceinline__ uint32_t tc_mainloop(uint8_t* smem, int K, int cnt, int N,
                                                const uint8_t* const* arow_tab, const uint8_t* const* srow_tab,
                                                const uint8_t* const* brow_tab, const uint8_t* const* bsrow_tab) {
#if DSV41_TC
    const int tid = threadIdx.x, warp = tid >> 5;
    constexpr int NBR = nbr(NMAX);
    constexpr int DB = NBR - 2;                                // token prefetch distance (stages)
    uint64_t* full = reinterpret_cast<uint64_t*>(smem);       // [NA] producers -> MMA (128 arrivals)
    uint64_t* emptyA = full + NA;                              // [NA] MMA -> producers (tcgen05.commit)
    uint64_t* emptyB = emptyA + NA;                            // [NBR]
    uint64_t* done = emptyB + NBR;                             // [1]  all MMAs complete
    uint32_t* tbase = reinterpret_cast<uint32_t*>(done + 1);
    uint8_t* Abuf = smem + 1024;                               // [NA][A_BYTES]
    uint8_t* SAbuf = Abuf + NA * A_BYTES;                      // [NA][SF_BYTES]
    uint8_t* Bring = SAbuf + NA * SF_BYTES;                    // [NBR][b_bytes(NMAX)]
    uint8_t* SBring = Bring + NBR * b_bytes(NMAX);             // [NBR][SF_BYTES]
    const int NB = N >> 3;
    const int KG4 = K >> 7;
    const uint32_t ncols_need = (uint32_t)N + 8u * NA;
    const uint32_t ncols = ncols_need <= 32 ? 32 : ncols_need <= 64 ? 64 : ncols_need <= 128 ? 128 : 256;
    if (warp == 4) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(sa(tbase)), "r"(ncols));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
        if (tid == 128) {
            for (int i = 0; i < NA; ++i) {
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;" :: "r"(sa(&full[i])));
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(&emptyA[i])));
            }
            for (int i = 0; i < NBR; ++i) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(&emptyB[i])));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(done)));
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    } else {
        // padded token rows and scale slots stay zero (cp.async writes only the cnt real tokens)
        for (int st = 0; st < NBR; ++st) {
            uint8_t* B = Bring + st * b_bytes(NMAX);
            for (int i = tid; i < (N - cnt) * 8; i += 128) {
                const int n = cnt + (i >> 3), kc = i & 7;
                *reinterpret_cast<uint4*>(B + ((kc * NB + (n >> 3)) * 8 + (n & 7)) * 16) = make_uint4(0u, 0u, 0u, 0u);
            }
            uint32_t* SB = reinterpret_cast<uint32_t*>(SBring + st * SF_BYTES);
            for (int n = cnt + tid; n < 128; n += 128) SB[4 * (n & 31) + (n >> 5)] = 0u;
        }
    }
    __syncthreads();  // barrier init, TMEM base, zero fill
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const uint32_t tb = *tbase;
    const uint32_t sf0 = tb + (uint32_t)N;
    if (warp < 4) {
        const int kc_t = tid & 7;
        const uint8_t* ap[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) ap[j] = arow_tab[(tid >> 3) + 16 * j] + 8 * kc_t;
        const uint8_t* sp = srow_tab[tid];
        uint2 ra[PF][8];
        uint32_t rs[PF];
        auto ldg_a = [&](int c, uint2 (&r)[8], uint32_t& sv) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];" : "=r"(r[j].x), "=r"(r[j].y) : "l"(ap[j] + 64 * c));
            asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(sv) : "l"(sp + 4 * c));
        };
        auto cp_b = [&](int c) {  // tokens of stage c into ring slot c % NBR (free once the MMAs of c - NBR are done)
            if (c < KG4) {
                const int st = c % NBR;
                if (c >= NBR) mbar_wait(sa(&emptyB[st]), (uint32_t)(((c / NBR) - 1) & 1));
                const uint32_t b0 = sa(Bring + st * b_bytes(NMAX));
                for (int n = tid >> 3; n < cnt; n += 16)
                    cpa16(b0 + ((kc_t * NB + (n >> 3)) * 8 + (n & 7)) * 16, brow_tab[n] + 128 * c + 16 * kc_t);
                if (tid < cnt) cpa4(sa(SBring + st * SF_BYTES) + 16 * (tid & 31) + 4 * (tid >> 5), bsrow_tab[tid] + 4 * c);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };
#pragma unroll
        for (int q = 0; q < PF; ++q)
            if (q < KG4) ldg_a(q, ra[q], rs[q]);
#pragma unroll
        for (int q = 0; q < DB; ++q) cp_b(q);
        for (int c0 = 0; c0 < KG4; c0 += PF) {
#pragma unroll
            for (int q = 0; q < PF; ++q) {
                const int c = c0 + q;
                if (c < KG4) {
                    const int st = c % NA;
                    cp_b(c + DB);
                    if (c >= NA) mbar_wait(sa(&emptyA[st]), (uint32_t)(((c / NA) - 1) & 1));
                    uint8_t* A = Abuf + st * A_BYTES;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int m = (tid >> 3) + 16 * j;
                        *reinterpret_cast<uint2*>(A + ((kc_t * 16 + (m >> 3)) * 8 + (m & 7)) * 16) = ra[q][j];
                    }
                    *reinterpret_cast<uint32_t*>(SAbuf + st * SF_BYTES + 16 * (tid & 31) + 4 * (tid >> 5)) = rs[q];
                    if (c + PF < KG4) ldg_a(c + PF, ra[q], rs[q]);
                    asm volatile("cp.async.wait_group %0;\n" :: "n"(DB) : "memory");
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(sa(&full[st])) : "memory");
                }
            }
        }
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    } else if (tid == 128) {
        const uint32_t idesc0 = (5u << 7) | (0u << 10) | ((uint32_t)(N >> 3) << 17) | (1u << 23) | ((128u >> 4) << 24);
        for (int c = 0; c < KG4; ++c) {
            const int st = c % NA;
            mbar_wait(sa(&full[st]), (uint32_t)((c / NA) & 1));
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            const int sb = c % NBR;
            const uint32_t t_sfa = sf0 + 8u * st, t_sfb = t_sfa + 4u;
            uint8_t* A = Abuf + st * A_BYTES;
            uint8_t* B = Bring + sb * b_bytes(NMAX);
            asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(t_sfa), "l"(desc(sa(SAbuf + st * SF_BYTES), 0, 128)));
            asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(t_sfb), "l"(desc(sa(SBring + sb * SF_BYTES), 0, 128)));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint64_t da = desc(sa(A) + 2 * k * 2048, 2048, 128);
                const uint64_t db = desc(sa(B) + 2 * k * NB * 128, NB * 128, 128);
                const uint32_t idesc = idesc0 | ((uint32_t)k << 4) | ((uint32_t)k << 29);
                const uint32_t acc = (c > 0 || k > 0) ? 1u : 0u;
                asm volatile("{.reg .pred p; setp.ne.b32 p, %4, 0; tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%5], [%6], p;}"
                             :: "r"(tb), "l"(da), "l"(db), "r"(idesc), "r"(acc),
                                "r"(t_sfa | ((uint32_t)k << 30)), "r"(t_sfb | ((uint32_t)k << 30)));
            }
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(sa(&emptyA[st])));
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(sa(&emptyB[sb])));
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(sa(done)));
    }
    mbar_wait(sa(done), 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    return tb;
#else
    __trap();
    return 0;
#endif
}

__device__ __forceinline__ void tc_free(uint32_t tb, int N) {
#if DSV41_TC
    const uint32_t ncols_need = (uint32_t)N + 8u * NA;
    const uint32_t ncols = ncols_need <= 32 ? 32 : ncols_need <= 64 ? 64 : ncols_need <= 128 ? 128 : 256;
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if ((threadIdx.x >> 5) == 4) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tb), "r"(ncols));
#endif
}

// Gate+up+SwiGLU for HBM expert `slot`, 64 output columns [col0, col0 + 64): xd (bf16), xdq/xds (E4M3 + UE8M0 for
// the TC down kernel). Block 160.
template <int NMAX>
__device__ __forceinline__ void tc_gate_up(uint8_t* smem, const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                           int top_k, const uint8_t* __restrict__ w1c, const uint8_t* __restrict__ w1s,
                                           const uint8_t* __restrict__ w3c, const uint8_t* __restrict__ w3s, int D, int I,
                                           float limit, int slot, int cnt, int first, const int* __restrict__ members,
                                           __nv_bfloat16* __restrict__ xd, uint8_t* __restrict__ xdq,
                                           uint8_t* __restrict__ xds, int col0) {
#if DSV41_TC
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int* toks = reinterpret_cast<int*>(smem + 128);  // [128] pair ids
    __shared__ const uint8_t* arow[128];
    __shared__ const uint8_t* srow[128];
    __shared__ const uint8_t* brow[128];
    __shared__ const uint8_t* bsrow[128];
    const int KG = D >> 5;
    if (tid < 128) {
        const int m = tid;
        const size_t row = (size_t)slot * I + col0 + (m & 63);
        arow[m] = ((m < 64) ? w1c : w3c) + row * (size_t)(D >> 1);
        srow[m] = ((m < 64) ? w1s : w3s) + row * (size_t)KG;
        if (m < cnt) {
            const int pr = members[first + m];
            toks[m] = pr;
            brow[m] = xq + (size_t)(pr / top_k) * D;
            bsrow[m] = xs + (size_t)(pr / top_k) * KG;
        }
    }
    __syncthreads();
    const int N = max(16, (cnt + 15) & ~15);
    const uint32_t tb = tc_mainloop<NMAX>(smem, D, cnt, N, arow, srow, brow, bsrow);
    // warps 2-3 (up rows) park their accumulators in the (now idle) stage SMEM; warps 0-1 apply SwiGLU and quantize
    float* up = reinterpret_cast<float*>(smem + 1024);  // [N][64]
    const uint32_t trow = tb + ((uint32_t)(warp * 32) << 16);
    if (warp == 2 || warp == 3) {
        for (int n0 = 0; n0 < N; n0 += 16) {
            uint32_t r[16];
            ld16(trow + n0, r);
#pragma unroll
            for (int j = 0; j < 16; ++j) up[(n0 + j) * 64 + (tid - 64)] = __uint_as_float(r[j]);
        }
    }
    __syncthreads();
    if (warp < 2) {
        const int col = col0 + tid;
        for (int n0 = 0; n0 < N; n0 += 16) {
            uint32_t r[16];
            ld16(trow + n0, r);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int n = n0 + j;
                if (n < cnt) {  // uniform across the warp
                    const int pr = toks[n];
                    const float h = dsv41_mxfp4::swiglu_f32(__uint_as_float(r[j]), up[n * 64 + tid], limit);
                    xd[(size_t)pr * I + col] = __float2bfloat16_rn(h);
                    float amax = fabsf(h);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    const int s = e4m3_block_exp(amax);
                    xdq[(size_t)pr * I + col] = (uint8_t)e4m3_q(h, s);
                    if (lane == 0) xds[(size_t)pr * (I >> 5) + (col >> 5)] = (uint8_t)(s + 127);
                }
            }
        }
    }
    tc_free(tb, N);
#endif
}

// Down for HBM expert `slot`, 128 output columns [col0, col0 + 128): y (fp32). Block 160.
template <int NMAX>
__device__ __forceinline__ void tc_down(uint8_t* smem, const uint8_t* __restrict__ xdq, const uint8_t* __restrict__ xds,
                                        const uint8_t* __restrict__ w2c, const uint8_t* __restrict__ w2s, int I, int D,
                                        int slot, int cnt, int first, const int* __restrict__ members,
                                        float* __restrict__ y, int col0) {
#if DSV41_TC
    const int tid = threadIdx.x, warp = tid >> 5;
    int* toks = reinterpret_cast<int*>(smem + 128);
    __shared__ const uint8_t* arow[128];
    __shared__ const uint8_t* srow[128];
    __shared__ const uint8_t* brow[128];
    __shared__ const uint8_t* bsrow[128];
    const int KG = I >> 5;
    if (tid < 128) {
        const int m = tid;
        const size_t row = (size_t)slot * D + col0 + m;
        arow[m] = w2c + row * (size_t)(I >> 1);
        srow[m] = w2s + row * (size_t)KG;
        if (m < cnt) {
            const int pr = members[first + m];
            toks[m] = pr;
            brow[m] = xdq + (size_t)pr * I;
            bsrow[m] = xds + (size_t)pr * KG;
        }
    }
    __syncthreads();
    const int N = max(16, (cnt + 15) & ~15);
    const uint32_t tb = tc_mainloop<NMAX>(smem, I, cnt, N, arow, srow, brow, bsrow);
    const uint32_t trow = tb + ((uint32_t)(warp * 32) << 16);
    const int col = col0 + tid;
    if (warp < 4) {
        for (int n0 = 0; n0 < N; n0 += 16) {
            uint32_t r[16];
            ld16(trow + n0, r);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int n = n0 + j;
                if (n < cnt) y[(size_t)toks[n] * D + col] = __uint_as_float(r[j]);
            }
        }
    }
    tc_free(tb, N);
#endif
}

}  // namespace dsv41_tc

// Per-token, per-32-element-block E4M3 + UE8M0 quantization of the decode input rows for the TC gate/up kernel.
// Grid: (R, K / 256), Block: 256 (one 32-element block a warp).
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_mxfp4_tc_quant(const __nv_bfloat16* __restrict__ X, int x_stride, int K, uint8_t* __restrict__ xq,
                        uint8_t* __restrict__ xs) {
    dsv41_mxfp4::pdl_wait();
    const int r = blockIdx.x;
    const int k = blockIdx.y * 256 + threadIdx.x;
    if (k < K) {
        const float v = __bfloat162float(X[(size_t)r * x_stride + k]);
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const int s = dsv41_tc::e4m3_block_exp(amax);
        xq[(size_t)r * K + k] = (uint8_t)dsv41_tc::e4m3_q(v, s);
        if ((threadIdx.x & 31) == 0) xs[(size_t)r * (K >> 5) + (k >> 5)] = (uint8_t)(s + 127);
    }
    dsv41_mxfp4::pdl_launch();
}

// TC decode kernels. HBM-only: gate/up Grid (maxu, I / 64), down Grid (maxu, D / 128). Split HBM3e + Grace: Grid
// (maxu, I / 32) and (maxu, D / 32) with the V10 C2C staging tile for Grace experts (BF16 X / xd, unchanged
// arithmetic, warps 0-3) and the TC tile on the first I / 64 (D / 128) column CTAs for HBM experts. Block 160, SMEM
// dsv41_tc::smem_bytes(NMAX); NMAX >= the decode window's rows (each expert holds at most R tokens), <= 128.
#define DEF_TC_GU(NAME, NMAX, HM16)                                                                                    \
    extern "C" __global__ void __launch_bounds__(160) NAME(                                                            \
        const __nv_bfloat16* __restrict__ X, int x_stride, const uint8_t* __restrict__ xq,                             \
        const uint8_t* __restrict__ xs, int top_k,                                                                     \
        const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,                                   \
        const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,                                   \
        const uint8_t* __restrict__ host_w1_codes, const uint8_t* __restrict__ host_w1_scales,                         \
        const uint8_t* __restrict__ host_w3_codes, const uint8_t* __restrict__ host_w3_scales,                         \
        int hbm_e, int D, int I, float limit,                                                                          \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                      \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                        \
        const int* __restrict__ members, __nv_bfloat16* __restrict__ xd, uint8_t* __restrict__ xdq,                    \
        uint8_t* __restrict__ xds, int split) {                                                                        \
        extern __shared__ __align__(1024) uint8_t tc_smem[];                                                           \
        const int u = blockIdx.x;                                                                                      \
        dsv41_mxfp4::pdl_wait();                                                                                       \
        if (u >= active_count[0]) return;                                                                              \
        const int cnt = member_cnt[u];                                                                                 \
        if (cnt <= 0) return;                                                                                          \
        const int slot = active_ids[u];                                                                                \
        if (split && slot >= hbm_e) {                                                                                  \
            if (threadIdx.x >= 128) return;                                                                            \
            dsv41_mxfp4::host_gate_up_tile<HM16>(                                                                      \
                X, x_stride, top_k, host_w1_codes, host_w1_scales, host_w3_codes, host_w3_scales, D, I, limit,         \
                slot - hbm_e, cnt, member_off[u], members, xd, reinterpret_cast<uint4(*)[8][32]>(tc_smem),             \
                reinterpret_cast<uint8_t(*)[8 * 160]>(tc_smem + 4 * 8 * 32 * sizeof(uint4)));                          \
        } else {                                                                                                       \
            if ((int)blockIdx.y >= (I >> 6)) return;                                                                   \
            dsv41_tc::tc_gate_up<NMAX>(tc_smem, xq, xs, top_k, w1_codes, w1_scales, w3_codes, w3_scales, D, I, limit,  \
                                       slot, cnt, member_off[u], members, xd, xdq, xds, blockIdx.y * 64);              \
        }                                                                                                              \
        dsv41_mxfp4::pdl_launch();                                                                                     \
    }

#define DEF_TC_DN(NAME, NMAX, HM16)                                                                                    \
    extern "C" __global__ void __launch_bounds__(160) NAME(                                                            \
        const __nv_bfloat16* __restrict__ xd, const uint8_t* __restrict__ xdq, const uint8_t* __restrict__ xds,        \
        const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,                                   \
        const uint8_t* __restrict__ host_w2_codes, const uint8_t* __restrict__ host_w2_scales,                         \
        int hbm_e, int I, int D,                                                                                       \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                      \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                        \
        const int* __restrict__ members, float* __restrict__ y, int split) {                                           \
        extern __shared__ __align__(1024) uint8_t tc_smem[];                                                           \
        const int u = blockIdx.x;                                                                                      \
        dsv41_mxfp4::pdl_wait();                                                                                       \
        if (u >= active_count[0]) return;                                                                              \
        const int cnt = member_cnt[u];                                                                                 \
        if (cnt <= 0) return;                                                                                          \
        const int slot = active_ids[u];                                                                                \
        if (split && slot >= hbm_e) {                                                                                  \
            if (threadIdx.x >= 128) return;                                                                            \
            dsv41_mxfp4::host_down_tile<HM16>(        xd, host_w2_codes, host_w2_scales, I, D, slot - hbm_e, cnt,      \
                                                    member_off[u], members, y,                                         \
                                                    reinterpret_cast<uint4(*)[576]>(tc_smem),                          \
                                                    reinterpret_cast<uint8_t(*)[8 * 72]>(tc_smem + 4 * 576 * 16));     \
        } else {                                                                                                       \
            if ((int)blockIdx.y >= (D >> 7)) return;                                                                   \
            dsv41_tc::tc_down<NMAX>(tc_smem, xdq, xds, w2_codes, w2_scales, I, D, slot, cnt, member_off[u], members, y, \
                                    blockIdx.y * 128);                                                                 \
        }                                                                                                              \
        dsv41_mxfp4::pdl_launch();                                                                                     \
    }

// R <= 8 | <= 16 | <= 32 | <= 64 | <= 128 (the Grace tile takes 8 or 16 tokens a pass, as gu/dn_sc1/sc2_split)
DEF_TC_GU(tf_dsv41_mxfp4_tc_gu8, 16, false)
DEF_TC_GU(tf_dsv41_mxfp4_tc_gu16, 16, true)
DEF_TC_GU(tf_dsv41_mxfp4_tc_gu32, 32, true)
DEF_TC_GU(tf_dsv41_mxfp4_tc_gu64, 64, true)
DEF_TC_GU(tf_dsv41_mxfp4_tc_gu128, 128, true)
DEF_TC_DN(tf_dsv41_mxfp4_tc_dn8, 16, false)
DEF_TC_DN(tf_dsv41_mxfp4_tc_dn16, 16, true)
DEF_TC_DN(tf_dsv41_mxfp4_tc_dn32, 32, true)
DEF_TC_DN(tf_dsv41_mxfp4_tc_dn64, 64, true)
DEF_TC_DN(tf_dsv41_mxfp4_tc_dn128, 128, true)

// TF_DS_DUMP_EXPERT_COUNTS: adds 1 (launches) and its tokens to counts[e][0..1] for every routed expert of this decode
// launch (counters in Grace-mapped memory). Reads only `pick`; never feeds a result. Block: 512, Grid: 1.
extern "C" __global__ void __launch_bounds__(512)
tf_dsv41_mxfp4_count(const int* __restrict__ pick, int R, int slots, int top_k, int E_routed, unsigned* __restrict__ counts) {
    __shared__ int seen[512];
    const int tid = threadIdx.x;
    seen[tid] = 0;
    __syncthreads();
    dsv41_mxfp4::pdl_wait();
    const int P = R * top_k;
    for (int p = tid; p < P; p += 512) {
        const int r = p / top_k;
        const int s = p - r * top_k;
        const int e = pick[r * slots + s];
        if (e >= 0 && e < E_routed && e < 512) atomicAdd(&seen[e], 1);
    }
    __syncthreads();
    if (tid < E_routed && seen[tid] > 0) {
        atomicAdd(&counts[2 * tid], 1u);
        atomicAdd(&counts[2 * tid + 1], (unsigned)seen[tid]);
    }
    dsv41_mxfp4::pdl_launch();
}
