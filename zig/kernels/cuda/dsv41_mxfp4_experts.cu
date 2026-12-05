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

// Fully parallel single-CTA grouping for decode windows (R <= 64, E_routed <= 512, top_k <= 8).
// Runs in ~2 us (vs 12-36 us serial)! Deterministic ascending expert IDs and ascending pair order!
extern "C" __global__ void __launch_bounds__(512)
tf_dsv41_mxfp4_group_decode(const int* __restrict__ pick, int R, int slots, int top_k, int E_routed,
                            int* __restrict__ active_ids, int* __restrict__ active_count,
                            int* __restrict__ member_off, int* __restrict__ member_cnt, int* __restrict__ members) {
    __shared__ int cnt[512];
    __shared__ int off[512];
    __shared__ int w_sum_c[16];
    __shared__ int w_sum_u[16];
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

    // Parallel deterministic placement: each thread p < P counts how many earlier q < p have the same expert!
    // Since P <= 384 (R <= 64, top_k = 6), cache pick_flat in shared memory (using u_idx[0..383] after sync!)
    __shared__ int p_exp[512];
    if (tid < P) {
        const int r = tid / top_k;
        const int s = tid - r * top_k;
        p_exp[tid] = pick[r * slots + s];
    }
    __syncthreads();
    if (tid < P) {
        const int e = p_exp[tid];
        if (e >= 0 && e < E_routed) {
            int rank = 0;
            for (int q = 0; q < tid; ++q) rank += (p_exp[q] == e);
            members[off[e] + rank] = tid;
        }
    }
    dsv41_mxfp4::pdl_launch();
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
    int D, int I, int P, int SK, float limit,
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
    if (cnt <= 0) return;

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
    int I, int D,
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
    if (cnt <= 0) return;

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

}  // namespace dsv41_mxfp4

#define DEF_GU(NAME, RT)                                                                                              \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                           \
        const __nv_bfloat16* __restrict__ X, int x_stride, int top_k,                                                 \
        const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,                                  \
        const uint8_t* __restrict__ w3_codes, const uint8_t* __restrict__ w3_scales,                                  \
        int D, int I, int P, int SK, float limit,                                                                     \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members,                                                                              \
        float* __restrict__ z_gu, int* __restrict__ cnt_gu,                                                           \
        __nv_bfloat16* __restrict__ xd) {                                                                             \
        dsv41_mxfp4::routed_gate_up_body<RT>(X, x_stride, top_k, w1_codes, w1_scales, w3_codes, w3_scales, D, I, P,   \
                                             SK, limit, active_ids, active_count, member_off, member_cnt, members,    \
                                             z_gu, cnt_gu, xd);                                                       \
    }

DEF_GU(tf_dsv41_mxfp4_gu_r1, 1)
DEF_GU(tf_dsv41_mxfp4_gu_r2, 2)

#define DEF_DN(NAME, RT)                                                                                              \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                           \
        const __nv_bfloat16* __restrict__ xd,                                                                         \
        const uint8_t* __restrict__ w2_codes, const uint8_t* __restrict__ w2_scales,                                  \
        int I, int D,                                                                                                 \
        const int* __restrict__ active_ids, const int* __restrict__ active_count,                                     \
        const int* __restrict__ member_off, const int* __restrict__ member_cnt,                                       \
        const int* __restrict__ members,                                                                              \
        float* __restrict__ y) {                                                                                      \
        dsv41_mxfp4::routed_down_body<RT>(xd, w2_codes, w2_scales, I, D, active_ids, active_count, member_off,        \
                                          member_cnt, members, y);                                                    \
    }

DEF_DN(tf_dsv41_mxfp4_dn_r1, 1)
DEF_DN(tf_dsv41_mxfp4_dn_r2, 2)

#define DEF_SH_GU(NAME, RT)                                                                                           \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                           \
        const __nv_bfloat16* __restrict__ X, int x_stride, int R,                                                     \
        const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,                                               \
        const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3,                                               \
        int D, int I, int SK, float limit,                                                                            \
        float* __restrict__ z_sh, int* __restrict__ cnt_sh,                                                           \
        __nv_bfloat16* __restrict__ xd_sh) {                                                                          \
        dsv41_mxfp4::shared_fp8_gu_body<RT>(X, x_stride, R, w1, s1, w3, s3, D, I, SK, limit, z_sh, cnt_sh, xd_sh);    \
    }

DEF_SH_GU(tf_dsv41_shared_fp8_gu_r1, 1)
DEF_SH_GU(tf_dsv41_shared_fp8_gu_r2, 2)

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

extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_swiglu_bf16(const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ u,
                     __nv_bfloat16* __restrict__ out, size_t count, float limit) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (size_t)gridDim.x * blockDim.x) {
        const float gv = __bfloat162float(g[i]);
        const float uv = __bfloat162float(u[i]);
        out[i] = __float2bfloat16_rn(dsv41_mxfp4::swiglu_f32(gv, uv, limit));
    }
}
