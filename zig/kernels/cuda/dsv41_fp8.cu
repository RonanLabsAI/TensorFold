// DeepSeek-V4.1 official FP8 (E4M3 + 32x32 UE8M0) & BF16 dense linears for sm_103a (GB300) and sm_80+.
// Zero weight repacking: reads row-major checkpoint layout [N, K] (and [N/32, K/32] UE8M0 scales) directly.
// High-bandwidth K=128 LDG.E.128 K-permuted MMA layout:
//   Each lane t in 0..3 owns one full 32-element scale block (k = 128*g4 + 32*t .. +31), loading 2x uint4 (32B FP8)
//   or 4x uint4 (64B BF16) -> 128B/256B fully coalesced cacheline transactions across t=0..3, zero shuffles, zero smem.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <limits.h>
#include <cooperative_groups.h>

#if defined(TF_NATIVE_FP_DECODE) && ((defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200) || \
    defined(__CUDA_ARCH_FEAT_SM103_ALL))
#define DSV41_FP_NATIVE 1
#else
#define DSV41_FP_NATIVE 0
#endif

namespace dsv41_fp8 {

constexpr int GMAX = 8;
constexpr int WARPS = 4;            // 4 warps = 128 threads/CTA, 8 output cols per warp = 32 cols/CTA (= 1 FP8 scale block!)
constexpr int BN = WARPS * 8;       // 32 (every DSV4.1 N is divisible by 128, hence 32)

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

__device__ __forceinline__ uint4 ld_stream_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Blackwell streams two aligned uint4 vectors per lane in a single weight load.
__device__ __forceinline__ void ld_bf16_weight_pair(const uint4* p, uint4& a, uint4& b) {
#if __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.cg.L2::128B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w), "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                 : "l"(p));
#else
    a = ld_stream_u4(p);
    b = ld_stream_u4(p + 1);
#endif
}

__device__ __forceinline__ void ld_x_pair(const uint4* p, uint4& a, uint4& b) {
#if __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.nc.L1::evict_last.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w), "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                 : "l"(p));
#else
    a = __ldg(p);
    b = __ldg(p + 1);
#endif
}

__device__ __forceinline__ uint32_t ld_stream_u8(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t mul2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
    return r;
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

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = __cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = __cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

struct Fp8GLayer {
    uint64_t x;        // const __nv_bfloat16* [M, K] (stride ldx)
    uint64_t W;        // const uint8_t* [N, K] (FP8 E4M3) or const __nv_bfloat16* [N, K] (when S == 0)
    uint64_t S;        // const uint8_t* [N/32, K/32] (UE8M0) or 0 for BF16 weights
    uint64_t y;        // __nv_bfloat16* or float* [M, N] (stride ldy)
    uint64_t Z;        // float* [SK, M, N] partials when SK > 1
    uint64_t counters; // int* [N/64] atomic arrival counters when SK > 1 (left zeroed)
    int64_t ldx;
    int64_t ldy;
    int32_t y_dtype;   // 1 = bf16, 2 = f32
    int32_t K;
    int32_t N;
    int32_t SK;
    int32_t first;     // starting CTA index in grouped grid
    int32_t pad0;
    uint64_t rcos;     // optional fused RoPE cos [*, rrd/2] f32 (0 = off)
    uint64_t rsin;     // optional fused RoPE sin [*, rrd/2] f32
    uint64_t rpos;     // optional fused RoPE pos [M] i64
    int32_t rhd;
    int32_t rrd;
};

struct Fp8GArgs {
    Fp8GLayer l[GMAX];
    int32_t n;
    int32_t M;
};

__device__ __forceinline__ void store_pair(const Fp8GLayer& L, int row, int col, float v0, float v1) {
    if (L.y_dtype == 2) {
        *reinterpret_cast<float2*>(reinterpret_cast<float*>(L.y) + (size_t)row * L.ldy + col) = make_float2(v0, v1);
        return;
    }
    if (L.rcos != 0) {
        const int col_in_head = col % L.rhd;
        const int rope_start = L.rhd - L.rrd;
        if (col_in_head >= rope_start) {
            const int k = (col_in_head - rope_start) >> 1;
            const int half = L.rrd >> 1;
            const int64_t pos = reinterpret_cast<const int64_t*>(L.rpos)[row];
            const int64_t tidx = pos * half + k;
            const float c = __ldg(reinterpret_cast<const float*>(L.rcos) + tidx);
            const float d = __ldg(reinterpret_cast<const float*>(L.rsin) + tidx);
            const float a = __bfloat162float(__float2bfloat16_rn(v0));
            const float b = __bfloat162float(__float2bfloat16_rn(v1));
            v0 = __fmaf_rn(a, c, -__fmul_rn(b, d));
            v1 = __fmaf_rn(b, c, __fmul_rn(a, d));
        }
    }
    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(L.y) + (size_t)row * L.ldy + col) =
        __floats2bfloat162_rn(v0, v1);
}

template <int RT, bool HALF_M, bool WIDE_LOADS = false, int FIXED_K = 0, int FIXED_SK = 0, bool CTA_SPLIT = false>
__device__ __forceinline__ void glinear_body(const Fp8GArgs& A) {
    const int bid = blockIdx.x;
    int li = A.n - 1;
#pragma unroll
    for (int i = 0; i < GMAX; ++i) {
        if (i + 1 < A.n && bid < A.l[i + 1].first) {
            li = i;
            break;
        }
    }
    const Fp8GLayer& L = A.l[li];
    const int local_bid = bid - L.first;
    const int SK = FIXED_SK ? FIXED_SK : L.SK;
    const int nb = CTA_SPLIT ? local_bid : local_bid / SK;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int sk = CTA_SPLIT ? warp / 2 : local_bid - nb * SK;
    const int lane = tid & 31;
    const int gq = lane >> 2;
    const int t = lane & 3;

    const int cta_col = nb * (CTA_SPLIT ? BN / 2 : BN);
    const int col_base = cta_col + (CTA_SPLIT ? warp % 2 : warp) * 8;
    const int M = A.M;
    const int K = L.K;
    const int N = L.N;
    const int KG = FIXED_K ? FIXED_K / 32 : K >> 5;
    const int KG4 = FIXED_K ? FIXED_K / 128 : K >> 7;
    const int c0 = (KG4 * sk) / SK;
    const int c1 = (KG4 * (sk + 1)) / SK;

    const __nv_bfloat16* X = reinterpret_cast<const __nv_bfloat16*>(L.x);
    const bool is_fp8 = (L.S != 0);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    pdl_wait();

    if (FIXED_K || is_fp8) {
        const uint8_t* sr = reinterpret_cast<const uint8_t*>(L.S) + (size_t)(cta_col >> 5) * KG + t;
        const uint4* wf = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(L.W) + (size_t)(col_base + gq) * K) + 2 * t;
        const int m_step = HALF_M ? 8 : (16 * RT);
        for (int m0 = 0; m0 < M; m0 += m_step) {
            bool va[RT], vb[RT];
            const uint4* xra[RT];
            const uint4* xrb[RT];
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                const int ra = m0 + (HALF_M ? 0 : 16 * r) + gq;
                va[r] = (ra < M);
                xra[r] = reinterpret_cast<const uint4*>(X + (size_t)(va[r] ? ra : 0) * L.ldx) + 4 * t;
                if constexpr (!HALF_M) {
                    const int rb = m0 + 16 * r + gq + 8;
                    vb[r] = (rb < M);
                    xrb[r] = reinterpret_cast<const uint4*>(X + (size_t)(vb[r] ? rb : 0) * L.ldx) + 4 * t;
                } else {
                    vb[r] = false;
                    xrb[r] = nullptr;
                }
            }
            float acc[RT][4];
#pragma unroll
            for (int r = 0; r < RT; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;

            if (c0 < c1) {
                uint4 w0 = ld_stream_u4(wf + 8 * c0);
                uint4 w1 = ld_stream_u4(wf + 8 * c0 + 1);
                uint32_t sc = ue8m0_to_bf16x2(ld_stream_u8(sr + 4 * c0));
                for (int c = c0; c < c1; ++c) {
                    uint4 w0n, w1n;
                    uint32_t scn = 0;
                    if (c + 1 < c1) {
                        w0n = ld_stream_u4(wf + 8 * (c + 1));
                        w1n = ld_stream_u4(wf + 8 * (c + 1) + 1);
                        scn = ue8m0_to_bf16x2(ld_stream_u8(sr + 4 * (c + 1)));
                    }
                    const uint32_t b00 = mul2(e4m3x2_to_bf16x2(w0.x), sc), b01 = mul2(e4m3x2_to_bf16x2(w0.x >> 16), sc);
                    const uint32_t b02 = mul2(e4m3x2_to_bf16x2(w0.y), sc), b03 = mul2(e4m3x2_to_bf16x2(w0.y >> 16), sc);
                    const uint32_t b04 = mul2(e4m3x2_to_bf16x2(w0.z), sc), b05 = mul2(e4m3x2_to_bf16x2(w0.z >> 16), sc);
                    const uint32_t b06 = mul2(e4m3x2_to_bf16x2(w0.w), sc), b07 = mul2(e4m3x2_to_bf16x2(w0.w >> 16), sc);
#pragma unroll
                    for (int r = 0; r < RT; ++r) {
                        uint4 xa0 = zero4, xa1 = zero4;
                        if (va[r]) {
                            if constexpr (WIDE_LOADS) ld_x_pair(xra[r] + 16 * c, xa0, xa1);
                            else {
                                xa0 = __ldg(xra[r] + 16 * c);
                                xa1 = __ldg(xra[r] + 16 * c + 1);
                            }
                        }
                        if constexpr (HALF_M) {
                            mma_m16n8k16(acc[r], xa0.x, 0u, xa0.y, 0u, b00, b01);
                            mma_m16n8k16(acc[r], xa0.z, 0u, xa0.w, 0u, b02, b03);
                            mma_m16n8k16(acc[r], xa1.x, 0u, xa1.y, 0u, b04, b05);
                            mma_m16n8k16(acc[r], xa1.z, 0u, xa1.w, 0u, b06, b07);
                        } else {
                            const uint4 xb0 = vb[r] ? __ldg(xrb[r] + 16 * c)     : zero4;
                            const uint4 xb1 = vb[r] ? __ldg(xrb[r] + 16 * c + 1) : zero4;
                            mma_m16n8k16(acc[r], xa0.x, xb0.x, xa0.y, xb0.y, b00, b01);
                            mma_m16n8k16(acc[r], xa0.z, xb0.z, xa0.w, xb0.w, b02, b03);
                            mma_m16n8k16(acc[r], xa1.x, xb1.x, xa1.y, xb1.y, b04, b05);
                            mma_m16n8k16(acc[r], xa1.z, xb1.z, xa1.w, xb1.w, b06, b07);
                        }
                    }
                    const uint32_t b10 = mul2(e4m3x2_to_bf16x2(w1.x), sc), b11 = mul2(e4m3x2_to_bf16x2(w1.x >> 16), sc);
                    const uint32_t b12 = mul2(e4m3x2_to_bf16x2(w1.y), sc), b13 = mul2(e4m3x2_to_bf16x2(w1.y >> 16), sc);
                    const uint32_t b14 = mul2(e4m3x2_to_bf16x2(w1.z), sc), b15 = mul2(e4m3x2_to_bf16x2(w1.z >> 16), sc);
                    const uint32_t b16 = mul2(e4m3x2_to_bf16x2(w1.w), sc), b17 = mul2(e4m3x2_to_bf16x2(w1.w >> 16), sc);
#pragma unroll
                    for (int r = 0; r < RT; ++r) {
                        uint4 xa2 = zero4, xa3 = zero4;
                        if (va[r]) {
                            if constexpr (WIDE_LOADS) ld_x_pair(xra[r] + 16 * c + 2, xa2, xa3);
                            else {
                                xa2 = __ldg(xra[r] + 16 * c + 2);
                                xa3 = __ldg(xra[r] + 16 * c + 3);
                            }
                        }
                        if constexpr (HALF_M) {
                            mma_m16n8k16(acc[r], xa2.x, 0u, xa2.y, 0u, b10, b11);
                            mma_m16n8k16(acc[r], xa2.z, 0u, xa2.w, 0u, b12, b13);
                            mma_m16n8k16(acc[r], xa3.x, 0u, xa3.y, 0u, b14, b15);
                            mma_m16n8k16(acc[r], xa3.z, 0u, xa3.w, 0u, b16, b17);
                        } else {
                            const uint4 xb2 = vb[r] ? __ldg(xrb[r] + 16 * c + 2) : zero4;
                            const uint4 xb3 = vb[r] ? __ldg(xrb[r] + 16 * c + 3) : zero4;
                            mma_m16n8k16(acc[r], xa2.x, xb2.x, xa2.y, xb2.y, b10, b11);
                            mma_m16n8k16(acc[r], xa2.z, xb2.z, xa2.w, xb2.w, b12, b13);
                            mma_m16n8k16(acc[r], xa3.x, xb3.x, xa3.y, xb3.y, b14, b15);
                            mma_m16n8k16(acc[r], xa3.z, xb3.z, xa3.w, xb3.w, b16, b17);
                        }
                    }
                    w0 = w0n; w1 = w1n; sc = scn;
                }
            }

            const int out_col = col_base + 2 * t;
            if constexpr (CTA_SPLIT) {
                // Warp pairs cover the same columns and the original two ordered K partitions.
                static_assert(RT == 1 && HALF_M && FIXED_SK == 2);
                __shared__ float2 first_half[64];
                const int i = tid % 64;
                if (!sk && va[0]) first_half[i] = make_float2(acc[0][0], acc[0][1]);
                __syncthreads();
                if (sk && va[0]) {
                    const float2 first = first_half[i];
                    store_pair(L, gq, out_col, (0.f + first.x) + acc[0][0], (0.f + first.y) + acc[0][1]);
                }
                pdl_launch();
                return;
            }
            if (SK == 1) {
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    if (va[r]) store_pair(L, m0 + (HALF_M ? 0 : 16 * r) + gq, out_col, acc[r][0], acc[r][1]);
                    if constexpr (!HALF_M) {
                        if (vb[r]) store_pair(L, m0 + 16 * r + gq + 8, out_col, acc[r][2], acc[r][3]);
                    }
                }
            } else {
                float* Zp = reinterpret_cast<float*>(L.Z) + ((size_t)sk * M) * N;
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    if (va[r]) st_cg_f2(Zp + (size_t)(m0 + (HALF_M ? 0 : 16 * r) + gq) * N + out_col, acc[r][0], acc[r][1]);
                    if constexpr (!HALF_M) {
                        if (vb[r]) st_cg_f2(Zp + (size_t)(m0 + 16 * r + gq + 8) * N + out_col, acc[r][2], acc[r][3]);
                    }
                }
            }
        }
    } else {
        const size_t n_idx = (size_t)col_base + gq;
        const uint4* w_bf16 = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(L.W) + n_idx * K) + 4 * t;
        const int m_step = HALF_M ? 8 : (16 * RT);
        for (int m0 = 0; m0 < M; m0 += m_step) {
            bool va[RT], vb[RT];
            const uint4* xra[RT];
            const uint4* xrb[RT];
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                const int ra = m0 + (HALF_M ? 0 : 16 * r) + gq;
                va[r] = (ra < M);
                xra[r] = reinterpret_cast<const uint4*>(X + (size_t)(va[r] ? ra : 0) * L.ldx) + 4 * t;
                if constexpr (!HALF_M) {
                    const int rb = m0 + 16 * r + gq + 8;
                    vb[r] = (rb < M);
                    xrb[r] = reinterpret_cast<const uint4*>(X + (size_t)(vb[r] ? rb : 0) * L.ldx) + 4 * t;
                } else {
                    vb[r] = false;
                    xrb[r] = nullptr;
                }
            }
            float acc[RT][4];
#pragma unroll
            for (int r = 0; r < RT; ++r) acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
            for (int c = c0; c < c1; ++c) {
                uint4 wide[4];
                if constexpr (WIDE_LOADS) {
                    ld_bf16_weight_pair(w_bf16 + 16 * c + 0, wide[0], wide[1]);
                    ld_bf16_weight_pair(w_bf16 + 16 * c + 2, wide[2], wide[3]);
                }
                uint4 xp[RT][2];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint4 wq = WIDE_LOADS ? wide[q] : ld_stream_u4(w_bf16 + 16 * c + q);
#pragma unroll
                    for (int r = 0; r < RT; ++r) {
                        uint4 xa;
                        if constexpr (WIDE_LOADS) {
                            if ((q & 1) == 0) {
                                xp[r][0] = xp[r][1] = zero4;
                                if (va[r]) ld_x_pair(xra[r] + 16 * c + q, xp[r][0], xp[r][1]);
                            }
                            xa = xp[r][q & 1];
                        } else {
                            xa = va[r] ? __ldg(xra[r] + 16 * c + q) : zero4;
                        }
                        if constexpr (HALF_M) {
                            mma_m16n8k16(acc[r], xa.x, 0u, xa.y, 0u, wq.x, wq.y);
                            mma_m16n8k16(acc[r], xa.z, 0u, xa.w, 0u, wq.z, wq.w);
                        } else {
                            const uint4 xb = vb[r] ? __ldg(xrb[r] + 16 * c + q) : zero4;
                            mma_m16n8k16(acc[r], xa.x, xb.x, xa.y, xb.y, wq.x, wq.y);
                            mma_m16n8k16(acc[r], xa.z, xb.z, xa.w, xb.w, wq.z, wq.w);
                        }
                    }
                }
            }
            const int out_col = col_base + 2 * t;
            if (SK == 1) {
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    if (va[r]) store_pair(L, m0 + (HALF_M ? 0 : 16 * r) + gq, out_col, acc[r][0], acc[r][1]);
                    if constexpr (!HALF_M) {
                        if (vb[r]) store_pair(L, m0 + 16 * r + gq + 8, out_col, acc[r][2], acc[r][3]);
                    }
                }
            } else {
                float* Zp = reinterpret_cast<float*>(L.Z) + ((size_t)sk * M) * N;
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    if (va[r]) st_cg_f2(Zp + (size_t)(m0 + (HALF_M ? 0 : 16 * r) + gq) * N + out_col, acc[r][0], acc[r][1]);
                    if constexpr (!HALF_M) {
                        if (vb[r]) st_cg_f2(Zp + (size_t)(m0 + 16 * r + gq + 8) * N + out_col, acc[r][2], acc[r][3]);
                    }
                }
            }
        }
    }

    if (SK > 1) {
        __shared__ int is_last;
        int* cnt = reinterpret_cast<int*>(L.counters) + nb;
        fence_acq_rel_gpu();
        __syncthreads();
        if (tid == 0) {
            const int prev = atomic_add_acq_rel_gpu(cnt, 1);
            is_last = (prev == SK - 1) ? 1 : 0;
        }
        __syncthreads();
        if (!is_last) return;
        fence_acq_rel_gpu();

        const float* Z = reinterpret_cast<const float*>(L.Z);
        const int pair_idx = tid & 15;
        const int row_q = tid >> 4;
        const int col = nb * BN + 2 * pair_idx;
        const size_t stride_sk = (size_t)M * N;
        for (int row = row_q; row < M; row += 8) {
            float s0 = 0.f, s1 = 0.f;
            const float* p = Z + (size_t)row * N + col;
            for (int s = 0; s < SK; ++s) {
                const float2 val = ld_cg_f2(p + (size_t)s * stride_sk);
                s0 += val.x;
                s1 += val.y;
            }
            store_pair(L, row, col, s0, s1);
        }
        __syncthreads();
        if (tid == 0) st_release_i32(cnt, 0);
    }
    pdl_launch();
}

}  // namespace dsv41_fp8

extern "C" __global__ void __launch_bounds__(128) tf_dsv41_fp8_glinear_m8(dsv41_fp8::Fp8GArgs args) {
    dsv41_fp8::glinear_body<1, true>(args);
}

extern "C" __global__ void __launch_bounds__(128, 8) tf_dsv41_fp8_glinear_m8_stream(dsv41_fp8::Fp8GArgs args) {
#if __CUDA_ARCH__ >= 1000
    dsv41_fp8::glinear_body<1, true, true>(args);
#else
    dsv41_fp8::glinear_body<1, true>(args);
#endif
}

// Each warp computes a fixed K slice for eight output columns. Reduce slices
// inside the CTA in K order, independent of the number of activation rows.
template <int SK>
__device__ __forceinline__ void dense_bf16_m8(const dsv41_fp8::Fp8GLayer& l, int bid, int m) {
    using namespace dsv41_fp8;
    const int tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32;
    const int row = lane / 4, t = lane % 4;
    const int base = (bid * (blockDim.x / (32 * SK)) + warp / SK) * 8;
    const int split = warp % SK;
    const int tiles = l.K / 128;
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(l.x);
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(l.W);
    const auto* xp = reinterpret_cast<const uint4*>(x + (row < m ? row * l.ldx : 0)) + 4 * t;
    const auto* wp = reinterpret_cast<const uint4*>(w + (size_t)(base + row) * l.K) + 4 * t;
    float sum[4] = {};
    const int end = tiles * (split + 1) / SK;
    int c = tiles * split / SK;
    if (c < end) {
        uint4 wa, wb, wc, wd;
        ld_bf16_weight_pair(wp + 16 * c, wa, wb);
        ld_bf16_weight_pair(wp + 16 * c + 2, wc, wd);
        for (; c < end; ++c) {
            uint4 na, nb, nc, nd;
            uint4 xa{}, xb{}, xc{}, xd{};
            if (c + 1 < end) ld_bf16_weight_pair(wp + 16 * (c + 1), na, nb);
            if (row < m) ld_x_pair(xp + 16 * c, xa, xb);
            mma_m16n8k16(sum, xa.x, 0, xa.y, 0, wa.x, wa.y);
            mma_m16n8k16(sum, xa.z, 0, xa.w, 0, wa.z, wa.w);
            mma_m16n8k16(sum, xb.x, 0, xb.y, 0, wb.x, wb.y);
            mma_m16n8k16(sum, xb.z, 0, xb.w, 0, wb.z, wb.w);
            if (c + 1 < end) ld_bf16_weight_pair(wp + 16 * (c + 1) + 2, nc, nd);
            if (row < m) ld_x_pair(xp + 16 * c + 2, xc, xd);
            mma_m16n8k16(sum, xc.x, 0, xc.y, 0, wc.x, wc.y);
            mma_m16n8k16(sum, xc.z, 0, xc.w, 0, wc.z, wc.w);
            mma_m16n8k16(sum, xd.x, 0, xd.y, 0, wd.x, wd.y);
            mma_m16n8k16(sum, xd.z, 0, xd.w, 0, wd.z, wd.w);
            if (c + 1 < end) { wa = na; wb = nb; wc = nc; wd = nd; }
        }
    }
    if constexpr (SK > 1) {
        __shared__ float2 partials[SK * 32 > 128 ? SK * 32 : 128];
        partials[tid] = make_float2(sum[0], sum[1]);
        __syncthreads();
        if (split == 0 && row < m) {
#pragma unroll
            for (int i = 1; i < SK; ++i) {
                const float2 p = partials[tid + i * 32];
                sum[0] += p.x;
                sum[1] += p.y;
            }
        }
    }
    if (split == 0 && row < m) store_pair(l, row, base + 2 * t, sum[0], sum[1]);
}

template <int WIDE_SK>
__device__ __forceinline__ void dense_bf16_m8_group(const dsv41_fp8::Fp8GArgs& args) {
    using namespace dsv41_fp8;
    int li = 0;
    while (li + 1 < args.n && blockIdx.x >= args.l[li + 1].first) ++li;
    const auto& l = args.l[li];
    const int bid = blockIdx.x - l.first;
    pdl_wait();
    if constexpr (WIDE_SK > 4) dense_bf16_m8<WIDE_SK>(l, bid, args.M);
    else if (l.SK == 4) dense_bf16_m8<4>(l, bid, args.M);
    else dense_bf16_m8<2>(l, bid, args.M);
    pdl_launch();
}

extern "C" __global__ void __launch_bounds__(128, 8)
tf_dsv41_dense_bf16_m8(dsv41_fp8::Fp8GArgs args) {
    dense_bf16_m8_group<4>(args);
}

extern "C" __global__ void __launch_bounds__(256, 4)
tf_dsv41_dense_bf16_m8_sk8(dsv41_fp8::Fp8GArgs args) {
    dense_bf16_m8_group<8>(args);
}

extern "C" __global__ void __launch_bounds__(512, 2)
tf_dsv41_dense_bf16_m8_sk16(dsv41_fp8::Fp8GArgs args) {
    dense_bf16_m8_group<16>(args);
}

// Specialize K and split count for a group of FP8 projections with identical K tiling.
extern "C" __global__ void __launch_bounds__(128, 8) tf_dsv41_fp8_glinear_m8_fixed(dsv41_fp8::Fp8GArgs args) {
#if __CUDA_ARCH__ >= 1000
    const auto& first = args.l[0];
    if (first.K == 5120 && first.SK == 8) dsv41_fp8::glinear_body<1, true, true, 5120, 8>(args);
    else if (first.K == 1280 && first.SK == 2) dsv41_fp8::glinear_body<1, true, true, 1280, 2, true>(args);
    else if (first.K == 4096 && first.SK == 8) dsv41_fp8::glinear_body<1, true, true, 4096, 8>(args);
    else if (first.K == 4096 && first.SK == 6) dsv41_fp8::glinear_body<1, true, true, 4096, 6>(args);
    else dsv41_fp8::glinear_body<1, true, true>(args);
#else
    dsv41_fp8::glinear_body<1, true>(args);
#endif
}

extern "C" __global__ void __launch_bounds__(128) tf_dsv41_fp8_glinear_r1(dsv41_fp8::Fp8GArgs args) {
    dsv41_fp8::glinear_body<1, false>(args);
}

extern "C" __global__ void __launch_bounds__(128) tf_dsv41_fp8_glinear_r2(dsv41_fp8::Fp8GArgs args) {
    dsv41_fp8::glinear_body<2, false>(args);
}

extern "C" __global__ void __launch_bounds__(128) tf_dsv41_fp8_glinear_r4(dsv41_fp8::Fp8GArgs args) {
    dsv41_fp8::glinear_body<4, false>(args);
}

// Native CUDA router gate for arbitrary R (unlocks ROUND_ROWS=48/64 past Triton _rowmm_parts AOT cap):
// X [R, K] bf16 (stride ldx) @ W [N, K]^T fp16 -> OUT [R, N] fp32.
// Grid: (cdiv(N, 16), R), Block: 128 (4 warps x 4 experts/warp = 16 experts/CTA), deterministic shfl_down reduction.
extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_router_gate(const __nv_bfloat16* __restrict__ X, int ldx, const __half* __restrict__ W,
                     float* __restrict__ OUT, int R, int K, int N) {
    const int row = blockIdx.y;
    if (row >= R) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 4 + warp) * 4;
    if (n0 >= N) return;
    const int K8 = K >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(X + (size_t)row * ldx);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    dsv41_fp8::pdl_wait();
    for (int c = lane; c < K8; c += 32) {
        const uint4 x = __ldg(xv + c);
        const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.x));
        const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.y));
        const float2 fx2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.z));
        const float2 fx3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.w));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (n0 + j >= N) break;
            const uint4 w = __ldg(reinterpret_cast<const uint4*>(W + (size_t)(n0 + j) * K) + c);
            const float2 fw0 = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
            const float2 fw1 = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
            const float2 fw2 = __half22float2(*reinterpret_cast<const __half2*>(&w.z));
            const float2 fw3 = __half22float2(*reinterpret_cast<const __half2*>(&w.w));
            acc[j] = fmaf(fx0.x, fw0.x, acc[j]);
            acc[j] = fmaf(fx0.y, fw0.y, acc[j]);
            acc[j] = fmaf(fx1.x, fw1.x, acc[j]);
            acc[j] = fmaf(fx1.y, fw1.y, acc[j]);
            acc[j] = fmaf(fx2.x, fw2.x, acc[j]);
            acc[j] = fmaf(fx2.y, fw2.y, acc[j]);
            acc[j] = fmaf(fx3.x, fw3.x, acc[j]);
            acc[j] = fmaf(fx3.y, fw3.y, acc[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (n0 + j >= N) break;
        float v = acc[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) OUT[(size_t)row * N + n0 + j] = v;
    }
    dsv41_fp8::pdl_launch();
}

// Each warp keeps its best TOPK candidates. A final warp merges the four lists,
// breaking score ties by expert ID and accumulating weights in Triton's order.
template<int N, int TOPK, bool PARTIAL_CTA = false>
__device__ __forceinline__ void route_row(const float (&logits)[N / 128], const float* bias, float scale,
                                         int shared_id, int* pick, float* weights, int row) {
    constexpr unsigned mask = 0xffffffffu;
    constexpr int invalid = INT_MIN;
    constexpr int negative_infinity = ~0x7f800000;
    constexpr int per_lane = N / 128;
    const int tid = threadIdx.x % 128;
    const int group = PARTIAL_CTA ? threadIdx.x / 128 : 0;
    const int lane = tid % 32;
    const int warp = tid / 32;
    float weight[per_lane];
    int key[per_lane];
    constexpr int groups = PARTIAL_CTA ? 2 : 1;
    __shared__ int candidate_keys[groups][4 * TOPK], candidate_ids[groups][4 * TOPK];
    __shared__ float candidate_values[groups][4 * TOPK], first_weight[groups];
    auto* keys = candidate_keys[group];
    auto* ids = candidate_ids[group];
    auto* values = candidate_values[group];
#pragma unroll
    for (int j = 0; j < per_lane; ++j) {
        const int e = j * 128 + tid;
        const float v = logits[j];
        float exp_v, root;
        asm("ex2.approx.f32 %0, %1;" : "=f"(exp_v) : "f"(v * 1.4426950408889634f));
        const float sp = v > 20.f ? v : logf(1.f + exp_v);
        asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(sp));
        const float score = root + bias[e];
        // Monotonic signed integer representation for the warp max instruction.
        const int bits = __float_as_int(score == 0.f ? 0.f : score);
        weight[j] = root;
        key[j] = bits < 0 ? bits ^ 0x7fffffff : bits;
    }
    if (tid == 0) first_weight[group] = weight[0];
#pragma unroll
    for (int j = 0; j < TOPK; ++j) {
        int best = key[0], pos = 0;
        float value = weight[0];
#pragma unroll
        for (int z = 1; z < per_lane; ++z) {
            if (key[z] > best) {
                best = key[z];
                pos = z;
                value = weight[z];
            }
        }
        const int highest = __reduce_max_sync(mask, best);
        const int my_id = pos * 128 + tid;
        const int winner = __reduce_min_sync(mask, best == highest ? my_id : N);
        if (my_id == winner) {
            keys[warp * TOPK + j] = best;
            values[warp * TOPK + j] = value;
            ids[warp * TOPK + j] = winner;
        }
#pragma unroll
        for (int z = 0; z < per_lane; ++z) {
            if (z * 128 + tid == winner) key[z] = invalid;
        }
    }
    if constexpr (PARTIAL_CTA) asm volatile("bar.sync %0, 128;" :: "r"(1 + group) : "memory");
    else __syncthreads();
    if (warp == 0) {
        int k = lane < 4 * TOPK ? keys[lane] : invalid;
        int e = lane < 4 * TOPK ? ids[lane] : N;
        const float w = lane < 4 * TOPK ? values[lane] : 0.f;
        int selected = shared_id;
        float total = 0.f, selected_weight = 0.f;
#pragma unroll
        for (int j = 0; j < TOPK; ++j) {
            const int highest = __reduce_max_sync(mask, k);
            const int best = __reduce_min_sync(mask, k == highest ? (e * 32 + lane) : INT_MAX);
            const int winner = best / 32;
            const int source = best % 32;
            const float candidate_weight = __shfl_sync(mask, w, source);
            // Triton marks selected logits -inf, so if only -inf remains it chooses expert zero.
            const bool exhausted = highest == negative_infinity;
            const float winner_weight = exhausted ? first_weight[group] : candidate_weight;
            total += winner_weight;
            if (lane == j) {
                selected = exhausted ? 0 : winner;
                selected_weight = winner_weight;
            }
            if (lane == source && !exhausted) {
                k = invalid;
                e = N;
            }
        }
        if (lane <= TOPK) {
            const int i = row * (TOPK + 1) + lane;
            float w;
            asm("div.full.f32 %0, %1, %2;" : "=f"(w) : "f"(selected_weight), "f"(total + 1e-20f));
            pick[i] = selected;
            weights[i] = lane < TOPK ? w * scale : 1.f;
        }
    }
}

template<int N, int TOPK, bool PARTS>
__device__ __forceinline__ void route_logits(const float* logits, const float* bias, float scale,
                                            int shared_id, int* pick, float* weights) {
    const int row = blockIdx.x;
    float v[N / 128] = {};
#pragma unroll
    for (int j = 0; j < N / 128; ++j) {
        const int e = j * 128 + threadIdx.x;
        if constexpr (PARTS) {
#pragma unroll
            for (int k = 0; k < 20; ++k) v[j] += logits[(size_t(row) * 20 + k) * N + e];
        } else {
            v[j] = logits[size_t(row) * N + e];
        }
    }
    route_row<N, TOPK>(v, bias, scale, shared_id, pick, weights, row);
}

extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_route(const float* logits, const float* bias, float scale, int shared_id,
               int* pick, float* weights, int n, int kc) {
    dsv41_fp8::pdl_wait();
    if (n == 384) {
        if (kc == 0) route_logits<384, 6, false>(logits, bias, scale, shared_id, pick, weights);
        else route_logits<384, 6, true>(logits, bias, scale, shared_id, pick, weights);
    } else {
        if (kc == 0) route_logits<128, 3, false>(logits, bias, scale, shared_id, pick, weights);
        else route_logits<128, 3, true>(logits, bias, scale, shared_id, pick, weights);
    }
    dsv41_fp8::pdl_launch();
}

// Eight CTAs project disjoint expert groups. Each 128-thread routing group
// reads one row from distributed shared memory and reuses the standalone route math.
template<int SK>
__device__ __forceinline__ void gate_route(const __nv_bfloat16* x, int ldx,
    const __nv_bfloat16* w, int rows, int k, const float* bias, float scale,
    int shared_id, int* pick, float* weights) {
    using namespace dsv41_fp8;
    pdl_wait();
#if __CUDA_ARCH__ >= 900
    constexpr int experts = 48, tile_rows = 16;
    __shared__ float partial[SK][tile_rows][experts];
    const auto cluster = cooperative_groups::this_cluster();
    const int rank = cluster.block_rank();
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int expert = 8 * (warp / SK);
    const int split = warp % SK;
    const int r = blockIdx.x * tile_rows + lane / 4;
    const int t = lane % 4;
    const auto* xp = reinterpret_cast<const uint4*>(x + (r < rows ? size_t(r) * ldx : 0)) + 4 * t;
    const auto* xh = reinterpret_cast<const uint4*>(x + (r + 8 < rows ? size_t(r + 8) * ldx : 0)) + 4 * t;
    const auto* wp = reinterpret_cast<const uint4*>(w + size_t(rank * experts + expert + lane / 4) * k) + 4 * t;
    const int tiles = k / 128;
    float sum[4] = {};
    for (int i = tiles * split / SK; i < tiles * (split + 1) / SK; ++i) {
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            uint4 wa, wb, xa, xb, ha, hb;
            ld_bf16_weight_pair(wp + 16 * i + j, wa, wb);
            ld_x_pair(xp + 16 * i + j, xa, xb);
            ld_x_pair(xh + 16 * i + j, ha, hb);
            mma_m16n8k16(sum, xa.x, ha.x, xa.y, ha.y, wa.x, wa.y);
            mma_m16n8k16(sum, xa.z, ha.z, xa.w, ha.w, wa.z, wa.w);
            mma_m16n8k16(sum, xb.x, hb.x, xb.y, hb.y, wb.x, wb.y);
            mma_m16n8k16(sum, xb.z, hb.z, xb.w, hb.w, wb.z, wb.w);
        }
    }
    partial[split][lane / 4][expert + 2 * t] = sum[0];
    partial[split][lane / 4][expert + 2 * t + 1] = sum[1];
    partial[split][lane / 4 + 8][expert + 2 * t] = sum[2];
    partial[split][lane / 4 + 8][expert + 2 * t + 1] = sum[3];
    cluster.sync();
    const int local_row = rank + (threadIdx.x / 128) * 8;
    const int row = blockIdx.x * tile_rows + local_row;
    if (row < rows && threadIdx.x < 256) {
        float logits[3] = {};
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int e = j * 128 + threadIdx.x % 128;
            const auto* remote = cluster.map_shared_rank(partial, e / experts);
#pragma unroll
            for (int i = 0; i < SK; ++i)
                logits[j] += remote[i][local_row][e % experts];
        }
        route_row<384, 6, true>(logits, bias, scale, shared_id, pick, weights, row);
    }
    cluster.sync();
#endif
    pdl_launch();
}

extern "C" __global__ void __launch_bounds__(768)
tf_dsv41_gate_route(const __nv_bfloat16* x, int ldx, const __nv_bfloat16* w, int rows,
                    int k, const float* bias, float scale, int shared_id, int* pick, float* weights) {
    gate_route<4>(x, ldx, w, rows, k, bias, scale, shared_id, pick, weights);
}

// cuBLASLt VEC32_UE8M0 scales are 128x4 tiles. The four K-scales for each group of 32 outer
// rows are adjacent, so one 16-byte store repeats the four checkpoint scale words across those rows.
__device__ __forceinline__ size_t mxfp8_scale_offset(int row, int kg, int g) {
    return (size_t)(row / 128 * kg + (g & ~3)) * 128 + (row % 32) * 16 + (row % 128 / 32) * 4 + (g & 3);
}

// Quantize activations and tile the checkpoint scales for the same matmul. Both scale tensors are temporary.
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_prepare_mxfp8(const __nv_bfloat16* x, const uint8_t* scales, uint8_t* q, uint8_t* xs, uint8_t* ws,
                      int m, int n, int k, int ldx) {
    const int kg = k / 32;
    const int x_blocks = (m * kg + 7) / 8;
    dsv41_fp8::pdl_wait();
    if (blockIdx.x < x_blocks) {
        const int lane = threadIdx.x % 32;
        const int v = blockIdx.x * 8 + threadIdx.x / 32;
        const int row = v / kg, g = v % kg;
        if (row < m) {
            const float a = __bfloat162float(x[(size_t)row * ldx + g * 32 + lane]);
            float max_abs = fabsf(a);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, off));
            const float scale = fmaxf(max_abs, 0x1p-100f) * (1.f / 448.f);
            const unsigned exponent = (__float_as_uint(scale) + 0x7fffffu) >> 23;
            if (lane == 0) xs[mxfp8_scale_offset(row, kg, g)] = exponent;
            q[v * 32 + lane] = __nv_fp8_e4m3(a * __uint_as_float((254 - exponent) << 23)).__x;
        }
    } else {
        const int i = (blockIdx.x - x_blocks) * blockDim.x + threadIdx.x;
        const int kg4 = kg / 4;
        const int tiles = (n + 127) / 128 * kg4;
        if (i < tiles * 32) {
            const int tile = i / 32, ng = tile / kg4 * 4, g = tile % kg4;
            const uint32_t* s = reinterpret_cast<const uint32_t*>(scales);
            uint4 word;
            word.x = (ng + 0) * 32 < n ? __ldg(s + (ng + 0) * kg4 + g) : 0;
            word.y = (ng + 1) * 32 < n ? __ldg(s + (ng + 1) * kg4 + g) : 0;
            word.z = (ng + 2) * 32 < n ? __ldg(s + (ng + 2) * kg4 + g) : 0;
            word.w = (ng + 3) * 32 < n ? __ldg(s + (ng + 3) * kg4 + g) : 0;
            reinterpret_cast<uint4*>(ws)[i] = word;
        }
        const int padded = (128 - m) * kg;
        // The first weight CTAs also clear the activation-scale padding without touching live rows.
        if (i < padded)
            xs[mxfp8_scale_offset(m + i / kg, kg, i % kg)] = 0;
    }
    dsv41_fp8::pdl_launch();
}

// A quad processes one 32-element activation block. Eight BF16 values per
// thread amortize the activation address calculation and scale reduction.
__device__ __forceinline__ void pack_mxfp8_activations(const __nv_bfloat16* x, uint8_t* q, uint8_t* xs,
                                                      int v, int m, int kg, int ldx) {
    const int row = v / kg, g = v % kg;
    const int lane = threadIdx.x % 4;
    const unsigned mask = __ballot_sync(0xffffffffu, row < m);
    if (row >= m) return;
    const auto raw = reinterpret_cast<const uint4*>(x + (size_t)row * ldx)[g * 4 + lane];
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
    float2 values[4];
    float max_abs = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        values[j] = make_float2(__uint_as_float(words[j] << 16), __uint_as_float(words[j] & 0xffff0000u));
        max_abs = fmaxf(max_abs, fmaxf(fabsf(values[j].x), fabsf(values[j].y)));
    }
    max_abs = fmaxf(max_abs, __shfl_xor_sync(mask, max_abs, 2, 4));
    max_abs = fmaxf(max_abs, __shfl_xor_sync(mask, max_abs, 1, 4));
    const float scale = fmaxf(max_abs, 0x1p-100f) * (1.f / 448.f);
    const unsigned exponent = (__float_as_uint(scale) + 0x7fffffu) >> 23;
    if (lane == 0) xs[mxfp8_scale_offset(row, kg, g)] = exponent;
    const float inv = __uint_as_float((254 - exponent) << 23);
    uint2 codes{};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const auto pair = __nv_fp8x2_e4m3(make_float2(values[j].x * inv, values[j].y * inv)).__x;
        if (j < 2) codes.x |= uint32_t(pair) << (16 * j);
        else codes.y |= uint32_t(pair) << (16 * (j - 2));
    }
    reinterpret_cast<uint2*>(q)[v * 4 + lane] = codes;
}

struct Mxfp8Prepare {
    const __nv_bfloat16* x;
    const uint8_t* s;
    uint8_t* q;
    uint8_t* xs;
    uint8_t* ws;
    int m, n, k, ldx;
    int first, x_blocks;
    const void* w;
    void* y;
    int ldo;
};

struct Mxfp8GroupMeta {
    int k[dsv41_fp8::GMAX], n[dsv41_fp8::GMAX], m[dsv41_fp8::GMAX], ldo[dsv41_fp8::GMAX];
    const void* w[dsv41_fp8::GMAX];
    const void* x[dsv41_fp8::GMAX];
    void* out[dsv41_fp8::GMAX];
    const void* ws[dsv41_fp8::GMAX];
    const void* xs[dsv41_fp8::GMAX];
};

struct Mxfp8PrepareGroup {
    Mxfp8Prepare calls[dsv41_fp8::GMAX];
    int count;
    Mxfp8GroupMeta* meta;
};

static_assert(sizeof(Mxfp8Prepare) == 88 && sizeof(Mxfp8PrepareGroup) == 720);

extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_prepare_mxfp8_group(const __grid_constant__ Mxfp8PrepareGroup a) {
    int i = 0;
    while (i + 1 < a.count && blockIdx.x >= a.calls[i + 1].first) ++i;
    const auto& p = a.calls[i];
    const int block = blockIdx.x - p.first;
    const int kg = p.k / 32;
    dsv41_fp8::pdl_wait();
    if (a.meta && blockIdx.x == 0 && threadIdx.x < a.count) {
        const int j = threadIdx.x;
        const auto& call = a.calls[j];
        a.meta->k[j] = call.k;
        a.meta->n[j] = call.n;
        a.meta->m[j] = call.m;
        a.meta->ldo[j] = call.ldo;
        a.meta->w[j] = call.w;
        a.meta->x[j] = call.q;
        a.meta->out[j] = call.y;
        a.meta->ws[j] = call.ws;
        a.meta->xs[j] = call.xs;
    }
    if (block < p.x_blocks) {
        pack_mxfp8_activations(p.x, p.q, p.xs, block * 64 + threadIdx.x / 4, p.m, kg, p.ldx);
    } else {
        const int word = (block - p.x_blocks) * blockDim.x + threadIdx.x;
        const int kg4 = kg / 4;
        const int tile = word / 32;
        if (tile < ((p.n + 127) / 128) * kg4) {
            const int ng = tile / kg4 * 4, g = tile % kg4;
            const auto* s = reinterpret_cast<const uint32_t*>(p.s) + ng * kg4 + g;
            // Four consecutive lanes load the source scales once per warp.
            const int lane = threadIdx.x % 32;
            const uint32_t value = lane < 4 && (ng + lane) * 32 < p.n ? __ldg(s + lane * kg4) : 0;
            const uint4 packed = make_uint4(__shfl_sync(0xffffffffu, value, 0), __shfl_sync(0xffffffffu, value, 1),
                                            __shfl_sync(0xffffffffu, value, 2), __shfl_sync(0xffffffffu, value, 3));
            reinterpret_cast<uint4*>(p.ws)[word] = packed;
        }
        // Use the weight CTAs to clear quad-aligned scale padding.
        const int padded = (p.m + 127) / 128 * 128;
        if (p.x_blocks > 0 && word < (padded - p.m) * kg4) {
            const auto off = mxfp8_scale_offset(p.m + word / kg4, kg, (word % kg4) * 4);
            *reinterpret_cast<uint32_t*>(p.xs + off) = 0;
        }
    }
    dsv41_fp8::pdl_launch();
}

// Fast FP16 -> BF16 conversion for load-time router gate BF16 cache.
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t count) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (size_t)gridDim.x * blockDim.x) {
        out[i] = __float2bfloat16_rn(__half2float(in[i]));
    }
}

// Fast FP8 (E4M3 + 32x32 UE8M0) -> BF16 dequant for prefill (M > 128) and load-time dense BF16 cache.
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_fp8_dequant_bf16(const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                          __nv_bfloat16* __restrict__ out, int N, int K) {
    const size_t total_vec = ((size_t)N * K) >> 3;
    const int KG = K >> 5;
    const int kv = K >> 3;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total_vec;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int n = (int)(idx / kv);
        const int k8 = (int)(idx - (size_t)n * kv);
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(W) + idx);
        const uint32_t s = __ldg(S + (size_t)(n >> 5) * KG + (k8 >> 2));
        const uint32_t scale = dsv41_fp8::ue8m0_to_bf16x2(s);
        uint4 dst;
        dst.x = dsv41_fp8::mul2(dsv41_fp8::e4m3x2_to_bf16x2(raw.x), scale);
        dst.y = dsv41_fp8::mul2(dsv41_fp8::e4m3x2_to_bf16x2(raw.x >> 16), scale);
        dst.z = dsv41_fp8::mul2(dsv41_fp8::e4m3x2_to_bf16x2(raw.y), scale);
        dst.w = dsv41_fp8::mul2(dsv41_fp8::e4m3x2_to_bf16x2(raw.y >> 16), scale);
        reinterpret_cast<uint4*>(out)[idx] = dst;
    }
}

// Alignment-agnostic window KV RMSNorm + interleaved RoPE (last rd=64 dims) + 32-elem UE8M0 FP8 quant-dequant + ring write.
// 1 CTA per row, 512 threads (D=512: 16 warps x 32 threads = exact 32-element UE8M0 blocks). Handles odd R / 8-byte aligned POS.
extern "C" __global__ void __launch_bounds__(512)
tf_dsv41_kv_norm_rope(const __nv_bfloat16* __restrict__ Y, const __nv_bfloat16* __restrict__ W,
                      const float* __restrict__ COS, const float* __restrict__ SIN,
                      const int64_t* __restrict__ POS, __nv_bfloat16* __restrict__ OUT,
                      __nv_bfloat16* __restrict__ RING, const int64_t* __restrict__ SLOT_OF,
                      int ring_size, float eps, int D, int RD, int quant) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid >= D) return;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    dsv41_fp8::pdl_wait();

    const float y = __bfloat162float(Y[(size_t)row * D + tid]);
    float ss = y * y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    __shared__ float wsum[16];
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (D >> 5)) ? wsum[lane] : 0.f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
        if (lane == 0) wsum[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float rstd = wsum[0];
    const float w = __bfloat162float(W[tid]);
    float v = __bfloat162float(__float2bfloat16_rn(y * rstd * w));

    const int rope_start = D - RD;
    if (tid >= rope_start) {
        const int half = RD >> 1;
        const int k = (tid - rope_start) >> 1;
        const int64_t pos = POS[row];
        const float c = __ldg(COS + pos * half + k);
        const float s = __ldg(SIN + pos * half + k);
        const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
        const float rot = ((tid & 1) == 0) ? __fmaf_rn(v, c, -__fmul_rn(partner, s))
                                           : __fmaf_rn(v, c, __fmul_rn(partner, s));
        v = __bfloat162float(__float2bfloat16_rn(rot));
    }

    if (quant) {
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float sc = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(sc);
        bits = (bits + 0x007FFFFFu) & 0x7F800000u;
        sc = __uint_as_float(bits);
        const float qv = fminf(fmaxf(v / sc, -448.0f), 448.0f);
        const __nv_fp8_e4m3 f8(qv);
        v = (float)f8 * sc;
    }

    const __nv_bfloat16 out_v = __float2bfloat16_rn(v);
    OUT[(size_t)row * D + tid] = out_v;
    const int64_t slot = SLOT_OF[row];
    if (slot >= 0) {
        RING[(size_t)slot * D + tid] = out_v;
    }
    dsv41_fp8::pdl_launch();
}

// Alignment-agnostic in-place interleaved RoPE (or inverse RoPE) on the last RD dims of X [R, H, HD] bf16.
// 1 warp (32 threads = RD/2 pairs) per (row, head): zero smem, zero syncthreads, full Blackwell PDL overlap.
extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_rope_heads(__nv_bfloat16* __restrict__ X, const float* __restrict__ COS, const float* __restrict__ SIN,
                    const int64_t* __restrict__ POS, int R, int H, int HD, int RD, int inv) {
    const int half = RD >> 1;  // 32
    const int heads_per_cta = blockDim.x / half;  // 8 heads per 256-thread CTA
    const int k = threadIdx.x & (half - 1);
    const int h_local = threadIdx.x / half;
    const int idx = blockIdx.x * heads_per_cta + h_local;
    const int total_heads = R * H;
    dsv41_fp8::pdl_wait();
    if (idx < total_heads) {
        const int row = idx / H;
        const int64_t pos = POS[row];
        const float c = __ldg(COS + pos * half + k);
        const float s = __ldg(SIN + pos * half + k);
        __nv_bfloat162* ptr = reinterpret_cast<__nv_bfloat162*>(
            X + (size_t)idx * HD + (HD - RD) + 2 * k);
        const float2 ab = __bfloat1622float2(*ptr);
        const float r0 = inv ? __fmaf_rn(ab.x, c, __fmul_rn(ab.y, s))
                             : __fmaf_rn(ab.x, c, -__fmul_rn(ab.y, s));
        const float r1 = inv ? __fmaf_rn(ab.y, c, -__fmul_rn(ab.x, s))
                             : __fmaf_rn(ab.y, c, __fmul_rn(ab.x, s));
        *ptr = __floats2bfloat162_rn(r0, r1);
    }
    dsv41_fp8::pdl_launch();
}

namespace dsv41_fp8 {

constexpr int ATTN_HEADS = 16;
constexpr int ATTN_KEYS = 32;
constexpr int ATTN_ROPE = 64;

struct SparseMerge {
    float* pm;
    float* pl;
    float* po;
    const float* sink;
    const float* cos;
    const float* sin;
    const int64_t* pos;
    __nv_bfloat16* out;
    int rows;
    int heads;
    int hd;
    int splits;
    int split_heads;
    int online;
};

struct SparseDecode {
    const __nv_bfloat16* q;
    const __nv_bfloat16* wsrc;
    const uint8_t* comp;
    const uint8_t* csc;
    const int64_t* idx;
    const int64_t* wbase;
    const int64_t* cbase;
    SparseMerge merge;
    int n_idx;
    int ring_rows;
    int window;
    float scale;
    int direct;
    const int64_t* rope_pos;
};

static_assert(sizeof(SparseMerge) == 88 && sizeof(SparseDecode) == 176, "Zig sparse attention ABI");

__device__ __forceinline__ size_t attn_row(int row, int head, int rows, int heads, bool split_heads) {
    if (split_heads) {
        // V12 FP8 TP1 writes two independent [R, H/2, HD] query and output slabs.
        return (size_t)(head / (heads / 2) * rows + row) * (heads / 2) + head % (heads / 2);
    }
    return (size_t)row * heads + head;
}

__device__ __forceinline__ __nv_bfloat162 attn_rope_pair(
    float a, float b, const SparseMerge& m, int64_t pos, int d, int hd) {
    const __nv_bfloat162 ab16 = __floats2bfloat162_rn(a, b);
    if (d < hd - ATTN_ROPE) return ab16;
    // Match the BF16 rounding between Triton's merge and the standalone RoPE.
    const float2 ab = __bfloat1622float2(ab16);
    const size_t i = pos * (ATTN_ROPE / 2) + (d - (hd - ATTN_ROPE)) / 2;
    const float c = m.cos[i];
    const float s = m.sin[i];
    return __floats2bfloat162_rn(__fmaf_rn(ab.x, c, __fmul_rn(ab.y, s)),
                                __fmaf_rn(ab.y, c, -__fmul_rn(ab.x, s)));
}

__device__ __forceinline__ float attn_exp(float x) {
    const float log2x = x * 1.4426950408889634f;
    float result;
    asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(log2x));
    return result;
}

__device__ __forceinline__ float attn_divide(float numerator, float denominator) {
    float result;
    asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(numerator), "f"(denominator));
    return result;
}

// Native splits and their single-CTA equivalent use the same ordered reduction.
__device__ __forceinline__ float2 attn_merge_scale(float& m, float ms, float ls) {
    const float next = fmaxf(m, ms);
    const float2 scale = make_float2(attn_exp(m - next), ls == 0.0f ? 0.0f : attn_exp(ms - next));
    m = next;
    return scale;
}

__device__ __forceinline__ float attn_merge_value(float left, float right, float2 scale) {
    return __fmaf_rn(right, scale.y, __fmul_rn(left, scale.x));
}

__device__ __forceinline__ uint32_t e2m1x2_to_bf16x2(uint32_t b) {
#if DSV41_FP_NATIVE
    uint32_t r;
    asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.bf16x2.e2m1x2 %0, a; }" : "=r"(r) : "r"(b));
    return r;
#else
    const uint32_t v = (b & 0xFu) | ((b & 0xF0u) << 12);
    const uint32_t t = ((v & 0x00070007u) << 6) | ((v & 0x00080008u) << 12);
    return mul2(t, 0x7E807E80u);
#endif
}

__device__ __forceinline__ int attn_smem_col(int key, int col) {
    return col ^ ((key & 7) * 8);
}

// Each packed vector feeds both halves of the BF16 tile.
template<int HD>
__device__ __forceinline__ void attn_stage_fp4(const SparseDecode& a, int64_t cb, int64_t pick_lane,
                                              __nv_bfloat16* kv, int* valid) {
    constexpr int threads_per_key = HD / 32;
    constexpr int keys_per_step = 128 / threads_per_key;
    const int vec = threadIdx.x % threads_per_key;
#pragma unroll
    for (int first = 0; first < ATTN_KEYS; first += keys_per_step) {
        const int key = first + threadIdx.x / threads_per_key;
        const int64_t ci = __shfl_sync(0xffffffff, pick_lane, key);
        if (vec == 0) valid[key] = ci >= 0;
#pragma unroll
        for (int d = vec * 8; d < HD / 2; d += HD / 4) {
            auto* lo = reinterpret_cast<uint32_t*>(kv + key * HD + attn_smem_col(key, d));
            auto* hi = lo + HD / 4;
            if (ci < 0) {
                *reinterpret_cast<uint4*>(lo) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(hi) = make_uint4(0, 0, 0, 0);
            } else {
                const int64_t row = cb + ci;
                const uint64_t packed = *reinterpret_cast<const uint64_t*>(a.comp + row * (HD / 2) + d);
                const uint32_t sl = a.csc[row * (HD / 16) + d / 16];
                const uint32_t sh = a.csc[row * (HD / 16) + d / 16 + HD / 32];
                const uint32_t scale_lo = e4m3x2_to_bf16x2(sl | (sl << 8));
                const uint32_t scale_hi = e4m3x2_to_bf16x2(sh | (sh << 8));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t pair = packed >> (j * 16);
                    lo[j] = mul2(e2m1x2_to_bf16x2((pair & 15) | ((pair >> 4) & 240)), scale_lo);
                    hi[j] = mul2(e2m1x2_to_bf16x2(((pair >> 4) & 15) | ((pair >> 8) & 240)), scale_hi);
                }
            }
        }
    }
}

template<int HD>
__device__ __forceinline__ void attn_stage_bf16(const SparseDecode& a, int block, int64_t pick_lane, int64_t pos,
                                               int last_slot, int64_t wb, int64_t cb,
                                               __nv_bfloat16* kv, int* valid) {
    constexpr int vecs = HD / 8;
    const int tid = threadIdx.x;
    const bool window = block < a.window / ATTN_KEYS;
#pragma unroll
    for (int first = 0; first < ATTN_KEYS * vecs; first += 128) {
        const int i = first + tid;
        const int key = i / vecs;
        const int d = (i % vecs) * 8;
        const int offset = block * ATTN_KEYS + key;
        auto* dst = kv + key * HD + attn_smem_col(key, d);
        const __nv_bfloat16* src;
        bool live;
        if (window) {
            const int64_t wp = pos - (a.window - 1) + offset;
            live = wp >= 0;
            const int rel = last_slot - (a.window - 1) + offset;
            const int slot = rel < 0 ? rel + a.ring_rows : rel;
            src = a.wsrc + (wb + slot) * HD + d;
        } else {
            const int64_t ci = __shfl_sync(0xffffffff, pick_lane, key);
            live = ci >= 0;
            const auto* comp = reinterpret_cast<const __nv_bfloat16*>(a.comp);
            src = comp + (live ? cb + ci : 0) * HD + d;
        }
        if (d == 0) valid[key] = live;
        const uint32_t address = __cvta_generic_to_shared(dst);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(address), "l"(src), "r"(live ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
}

__device__ __forceinline__ uint32_t attn_pair(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ void attn_ldmatrix_trans(uint32_t& a, uint32_t& b, const void* p) {
    const uint32_t address = __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0,%1}, [%2];"
                 : "=r"(a), "=r"(b) : "r"(address));
}

template<int HD, bool DIRECT, bool CLUSTER = false>
__device__ __forceinline__ void attn_decode(const SparseDecode& a, __nv_bfloat16* kv,
                                           __nv_bfloat16 p[ATTN_HEADS][ATTN_KEYS],
                                           float stats[4][ATTN_HEADS], int* valid, __nv_bfloat16* q_shared) {
    const auto& m = a.merge;
    const int row = blockIdx.x;
    const int group = blockIdx.y;
    const int head = group * ATTN_HEADS;
    const int sp = blockIdx.z;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane / 4;
    const int t = (lane % 4) * 2;
    const int heads[2] = {head + g, head + g + 8};
    constexpr int out_tiles = HD / 32;
    const int blocks = (a.window + a.n_idx + ATTN_KEYS - 1) / ATTN_KEYS;
    pdl_wait();
    const int64_t pos = m.pos[row];
    const int last_slot = pos % a.ring_rows;
    const int64_t wb = a.wbase ? a.wbase[row] : 0;
    const int64_t cb = a.cbase ? a.cbase[row] : wb;
    const auto* q_tile = a.q + attn_row(row, head, m.rows, m.heads, m.split_heads) * HD;
    uint32_t q[HD / 16][4];
    if constexpr (HD == 128) {
#pragma unroll
        for (int i = 0; i < HD / 16; ++i) {
            const auto* q0 = q_tile + g * HD;
            const auto* q1 = q0 + 8 * HD;
            q[i][0] = attn_pair(q0 + i * 16 + t);
            q[i][1] = attn_pair(q1 + i * 16 + t);
            q[i][2] = attn_pair(q0 + i * 16 + 8 + t);
            q[i][3] = attn_pair(q1 + i * 16 + 8 + t);
        }
    } else {
        // Sharing the larger Q tile avoids replicating 128 registers per thread.
        for (int i = threadIdx.x; i < ATTN_HEADS * HD / 8; i += 128) {
            const int r = i / (HD / 8);
            const int d = (i % (HD / 8)) * 8;
            *reinterpret_cast<uint4*>(q_shared + r * HD + attn_smem_col(r, d)) =
                *reinterpret_cast<const uint4*>(q_tile + r * HD + d);
        }
        __syncthreads();
    }
    float merged[out_tiles][4] = {};
    float mm[2] = {-1e30f, -1e30f};
    float ml[2] = {};
    for (int split = DIRECT ? 0 : sp; split < (DIRECT ? m.splits : sp + 1); ++split) {
        float acc[out_tiles][4] = {};
        float mi[2] = {-1e30f, -1e30f};
        float li[2] = {};
        for (int block = split; block < blocks; block += m.splits) {
            int64_t pick_lane = -1;
            const bool window = block < a.window / ATTN_KEYS;
            if (window) {
                if (pos - a.window + (block + 1) * ATTN_KEYS < 0) continue;
            } else {
                // Every warp votes on the same picks, so no CTA barrier is needed to skip a tile.
                const int pick = block * ATTN_KEYS - a.window + lane;
                pick_lane = pick < a.n_idx ? a.idx[(size_t)row * a.n_idx + pick] : -1;
                if (!__any_sync(0xffffffff, pick_lane >= 0)) continue;
            }
            if (!window && a.csc) attn_stage_fp4<HD>(a, cb, pick_lane, kv, valid);
            else attn_stage_bf16<HD>(a, block, pick_lane, pos, last_slot, wb, cb, kv, valid);
            __syncthreads();

            float score[4] = {};
            float hi[4] = {};
            // Match Triton's two independent half-width dot products.
#pragma unroll
            for (int i = 0; i < HD / 16; ++i) {
                const int key = warp * 8 + (lane & 7);
                const int d = i * 16 + (lane & 8);
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, kv + key * HD + attn_smem_col(key, d));
                uint32_t a0, a1, a2, a3;
                if constexpr (HD == 128) {
                    a0 = q[i][0]; a1 = q[i][1]; a2 = q[i][2]; a3 = q[i][3];
                } else {
                    const int r = lane & 15;
                    const int col = i * 16 + ((lane & 16) / 2);
                    ldmatrix_x4(a0, a1, a2, a3, q_shared + r * HD + attn_smem_col(r, col));
                }
                if (i < HD / 32) mma_m16n8k16(score, a0, a1, a2, a3, b0, b1);
                else mma_m16n8k16(hi, a0, a1, a2, a3, b0, b1);
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int key = warp * 8 + t;
                score[2 * r] = valid[key] ? (score[2 * r] + hi[2 * r]) * a.scale : -CUDART_INF_F;
                score[2 * r + 1] = valid[key + 1] ? (score[2 * r + 1] + hi[2 * r + 1]) * a.scale : -CUDART_INF_F;
                float vmax = fmaxf(score[2 * r], score[2 * r + 1]);
                vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffff, vmax, 1));
                vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffff, vmax, 2));
                // The BF16 probability tile is filled after all four warp maxima are known.
                if (t == 0) stats[warp][r * 8 + g] = vmax;
            }
            __syncthreads();

            float alpha[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int h = r * 8 + g;
                const float vmax = fmaxf(fmaxf(stats[0][h], stats[1][h]), fmaxf(stats[2][h], stats[3][h]));
                const float next = fmaxf(mi[r], vmax);
                alpha[r] = attn_exp(mi[r] - next);
                mi[r] = next;
                score[2 * r] = attn_exp(score[2 * r] - next);
                score[2 * r + 1] = attn_exp(score[2 * r + 1] - next);
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int h = r * 8 + g;
                const auto pair = __floats2bfloat162_rn(score[2 * r], score[2 * r + 1]);
                *reinterpret_cast<__nv_bfloat162*>(&p[h][warp * 8 + t]) = pair;
                float sum = score[2 * r] + score[2 * r + 1];
                sum += __shfl_xor_sync(0xffffffff, sum, 1);
                sum += __shfl_xor_sync(0xffffffff, sum, 2);
                if (t == 0) stats[warp][h] = sum;
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int h = r * 8 + g;
                const float sum = (stats[0][h] + stats[1][h]) + (stats[2][h] + stats[3][h]);
                li[r] = __fmaf_rn(li[r], alpha[r], sum);
            }
#pragma unroll
            for (int j = 0; j < out_tiles; ++j) {
                const int d = (j * 4 + warp) * 8;
                float value[4] = {};
#pragma unroll
                for (int k = 0; k < ATTN_KEYS; k += 16) {
                    const int key = k + (lane & 15);
                    uint32_t v0, v1;
                    attn_ldmatrix_trans(v0, v1, kv + key * HD + attn_smem_col(key, d));
                    mma_m16n8k16(value, attn_pair(&p[g][k + t]), attn_pair(&p[g + 8][k + t]),
                                 attn_pair(&p[g][k + t + 8]), attn_pair(&p[g + 8][k + t + 8]), v0, v1);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[j][i] = __fmaf_rn(acc[j][i], alpha[i / 2], value[i]);
            }
            __syncthreads();
        }
        if (DIRECT) {
            float2 blend[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                blend[r] = attn_merge_scale(mm[r], mi[r], li[r]);
                ml[r] = attn_merge_value(ml[r], li[r], blend[r]);
            }
#pragma unroll
            for (int j = 0; j < out_tiles; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) merged[j][i] = attn_merge_value(merged[j][i], acc[j][i], blend[i / 2]);
            }
        } else {
            const size_t part = ((size_t)row * m.heads + head) * m.splits + split * ATTN_HEADS;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const size_t i = part + g + 8 * r;
                if (warp == 0 && t == 0) {
                    const float mx = li[r] == 0.0f ? -CUDART_INF_F : mi[r];
                    if constexpr (CLUSTER) {
                        stats[0][g + r * 8] = mx;
                        stats[1][g + r * 8] = li[r];
                    } else {
                        m.pm[i] = mx;
                        m.pl[i] = li[r];
                    }
                }
#pragma unroll
                for (int j = 0; j < out_tiles; ++j) {
                    const int d = (j * 4 + warp) * 8 + t;
                    auto* dst = CLUSTER
                        ? reinterpret_cast<float2*>(kv) + ((g + 8 * r) * HD + d) / 2
                        : reinterpret_cast<float2*>(m.po + i * HD + d);
                    *dst = make_float2(acc[j][r * 2], acc[j][r * 2 + 1]);
                }
            }
        }
    }
    if constexpr (DIRECT) {
        const int64_t rope_pos = a.rope_pos ? a.rope_pos[row] : pos;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float denom = ml[r] + attn_exp(m.sink[heads[r]] - mm[r]);
            auto* out = reinterpret_cast<__nv_bfloat162*>(m.out + attn_row(row, heads[r], m.rows, m.heads, m.split_heads) * HD);
#pragma unroll
            for (int j = 0; j < out_tiles; ++j) {
                const int d = (j * 4 + warp) * 8 + t;
                out[d / 2] = ml[r] == 0.0f ? __floats2bfloat162_rn(0.0f, 0.0f)
                    : attn_rope_pair(attn_divide(merged[j][r * 2], denom),
                                     attn_divide(merged[j][r * 2 + 1], denom), m, rope_pos, d, HD);
            }
        }
    }
#if __CUDA_ARCH__ >= 900
    if constexpr (CLUSTER) {
        // The KV tile is dead. Each split stores its FP32 states there for the other
        // CTAs in its cluster, then writes a disjoint portion of the final output.
        const auto cluster = cooperative_groups::this_cluster();
        cluster.sync();
        const int64_t rope_pos = a.rope_pos ? a.rope_pos[row] : pos;
        for (int pair = sp * 128 + threadIdx.x; pair < ATTN_HEADS * HD / 2; pair += 8 * 128) {
            const int h = pair / (HD / 2), d = (pair % (HD / 2)) * 2;
            float max_score = -1e30f, denom = 0.0f;
            float2 value = make_float2(0, 0);
            float2 block[8], norm[8];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const auto* remote = cluster.map_shared_rank(stats, s);
                block[s] = cluster.map_shared_rank(reinterpret_cast<float2*>(kv), s)[pair];
                norm[s] = make_float2(remote[0][h], remote[1][h]);
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const float2 blend = attn_merge_scale(max_score, norm[s].x, norm[s].y);
                denom = attn_merge_value(denom, norm[s].y, blend);
                value.x = attn_merge_value(value.x, block[s].x, blend);
                value.y = attn_merge_value(value.y, block[s].y, blend);
            }
            auto* out = reinterpret_cast<__nv_bfloat162*>(m.out + attn_row(row, head + h, m.rows, m.heads, m.split_heads) * HD);
            const bool empty = denom == 0.0f;
            denom += attn_exp(m.sink[head + h] - max_score);
            out[d / 2] = empty ? __floats2bfloat162_rn(0.0f, 0.0f)
                : attn_rope_pair(attn_divide(value.x, denom), attn_divide(value.y, denom), m, rope_pos, d, HD);
        }
        cluster.sync();
    }
#endif
    pdl_launch();
}

template<int HD, bool SPLIT_ONLY = false, bool CLUSTER = false>
__device__ __forceinline__ void attn_entry(const SparseDecode& a) {
    __shared__ __align__(16) __nv_bfloat16 kv[ATTN_KEYS * HD];
    __shared__ __align__(16) __nv_bfloat16 probabilities[ATTN_HEADS][ATTN_KEYS];
    __shared__ float totals[4][ATTN_HEADS];
    __shared__ int valid[ATTN_KEYS];
    __shared__ __align__(16) __nv_bfloat16 q_shared[HD == 512 ? ATTN_HEADS * HD : 1];
    if constexpr (SPLIT_ONLY) attn_decode<HD, false, CLUSTER>(a, kv, probabilities, totals, valid, q_shared);
    else if (a.direct) attn_decode<HD, true>(a, kv, probabilities, totals, valid, q_shared);
    else attn_decode<HD, false>(a, kv, probabilities, totals, valid, q_shared);
}

}  // namespace dsv41_fp8

extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_sparse_attn_decode_rope(dsv41_fp8::SparseDecode a) {
    dsv41_fp8::attn_entry<128>(a);
}

extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_sparse_attn_decode_rope_hd512(dsv41_fp8::SparseDecode a) {
    dsv41_fp8::attn_entry<512>(a);
}

// The split-only path removes the direct path's live merge tile and fits three CTAs per SM.
extern "C" __global__ void __launch_bounds__(128, 3)
tf_dsv41_sparse_attn_decode_rope_hd512_split(dsv41_fp8::SparseDecode a) {
    dsv41_fp8::attn_entry<512, true>(a);
}

extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_sparse_attn_decode_rope_hd512_cluster(dsv41_fp8::SparseDecode a) {
#if __CUDA_ARCH__ >= 900
    dsv41_fp8::attn_entry<512, true, true>(a);
#else
    dsv41_fp8::pdl_wait();
#endif
}

extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_sparse_attn_merge_rope(dsv41_fp8::SparseMerge m) {
    using namespace dsv41_fp8;
    const int row = blockIdx.x;
    const int pair = blockIdx.y * blockDim.x + threadIdx.x;
    const int head = pair / (m.hd / 2);
    const int d = (pair % (m.hd / 2)) * 2;
    const int first = head / ATTN_HEADS * ATTN_HEADS;
    const int group_heads = min(m.heads - first, ATTN_HEADS);
    const size_t part = ((size_t)row * m.heads + first) * m.splits + head % ATTN_HEADS;

    pdl_wait();
    if (head < m.heads) {
        float max_score = -1e30f;
        if (!m.online) {
            for (int sp = 0; sp < m.splits; ++sp) max_score = fmaxf(max_score, m.pm[part + sp * group_heads]);
        }
        float denom = 0.0f;
        float2 value = make_float2(0, 0);
        for (int sp = 0; sp < m.splits; ++sp) {
            const size_t i = part + sp * group_heads;
            const float ms = m.pm[i];
            const float ls = m.pl[i];
            const float2 block = *reinterpret_cast<const float2*>(m.po + i * m.hd + d);
            const float2 blend = m.online ? attn_merge_scale(max_score, ms, ls)
                                          : make_float2(1.0f, attn_exp(ms - max_score));
            denom = attn_merge_value(denom, ls, blend);
            value.x = attn_merge_value(value.x, block.x, blend);
            value.y = attn_merge_value(value.y, block.y, blend);
        }
        auto* out = reinterpret_cast<__nv_bfloat162*>(m.out + attn_row(row, head, m.rows, m.heads, m.split_heads) * m.hd);
        const bool empty = denom == 0.0f;
        denom += attn_exp(m.sink[head] - max_score);
        out[d / 2] = empty ? __floats2bfloat162_rn(0.0f, 0.0f)
            : attn_rope_pair(attn_divide(value.x, denom), attn_divide(value.y, denom), m, m.pos[row], d, m.hd);
    }
    pdl_launch();
}

namespace dsv41_fp8 {

struct IndexScoreRows {
    const __nv_bfloat16* q;
    const uint8_t* k;
    const uint8_t* scales;
    const __nv_bfloat16* weights;
    const int64_t* vis;
    void* out;
    int64_t* tmax;
    int n;
    int keys;
    const int64_t* base;
};

static_assert(sizeof(IndexScoreRows) == 72, "Zig index score ABI");

__device__ __forceinline__ int64_t index_score_key(float score, int col) {
    const int bits = score == 0.0f ? 0 : __float_as_int(score);
    const uint32_t ordered = bits < 0 ? bits ^ 0x7fffffffu : bits;
    return int64_t((uint64_t(ordered) << 32) | (0xffffffffu - uint32_t(col)));
}

// One query row per CTA. Each warp scores eight keys against all 32 heads.
template<int tile>
__device__ __forceinline__ void index_score_rows(const IndexScoreRows& a) {
    constexpr int heads = 32, dim = 128, threads = tile * 4;
    __shared__ __align__(16) __nv_bfloat16 qs[heads * dim], ks[tile * dim];
    __shared__ int64_t keys[tile];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid / 32;
    const int row = blockIdx.y;
    const int first = blockIdx.x * tile;
    const size_t out = size_t(row) * a.n;
    const size_t max_out = size_t(row) * gridDim.x + blockIdx.x;

    pdl_wait();
    const int live = int(max(int64_t(0), min(int64_t(a.n), a.vis[row])));
    if (first >= live) {
        if (tid < min(tile, a.n - first)) {
            const int col = first + tid;
            if (a.keys) static_cast<int64_t*>(a.out)[out + col] = index_score_key(-CUDART_INF_F, col);
            else static_cast<float*>(a.out)[out + col] = -CUDART_INF_F;
        }
        if (a.tmax && tid == 0) a.tmax[max_out] = index_score_key(-CUDART_INF_F, first);
        pdl_launch();
        return;
    }
    const size_t first_key = (a.base ? a.base[row] : 0) + first;

    for (int i = tid; i < heads * dim / 8; i += threads) {
        const int h = i / (dim / 8), d = (i % (dim / 8)) * 8;
        *reinterpret_cast<uint4*>(qs + h * dim + attn_smem_col(h, d)) =
            reinterpret_cast<const uint4*>(a.q)[size_t(row) * (heads * dim / 8) + i];
    }
    if (a.scales) {
        for (int i = tid; i < tile * dim / 8; i += threads) {
            const int k = i / (dim / 8), d = (i % (dim / 8)) * 4;
            const int col = first + k;
            const size_t key = first_key + k;
            const uint32_t code = col < live ? reinterpret_cast<const uint32_t*>(a.k)[(key * dim / 2 + d) / 4] : 0;
            const uint32_t sl = col < live ? a.scales[key * (dim / 32) + d / 32] : 127;
            const uint32_t sh = col < live ? a.scales[key * (dim / 32) + 2 + d / 32] : 127;
            auto* lo = reinterpret_cast<uint32_t*>(ks + k * dim + attn_smem_col(k, d));
            auto* hi = lo + dim / 4;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t pair = code >> (16 * j);
                lo[j] = mul2(e2m1x2_to_bf16x2((pair & 15) | ((pair >> 4) & 240)), (sl << 7) | (sl << 23));
                hi[j] = mul2(e2m1x2_to_bf16x2(((pair >> 4) & 15) | ((pair >> 8) & 240)), (sh << 7) | (sh << 23));
            }
        }
    } else {
        for (int i = tid; i < tile * dim / 8; i += threads) {
            const int k = i / (dim / 8), d = (i % (dim / 8)) * 8;
            const int col = first + k;
            *reinterpret_cast<uint4*>(ks + k * dim + attn_smem_col(k, d)) = col < live
                ? reinterpret_cast<const uint4*>(a.k)[(first_key + k) * (dim / 8) + d / 8]
                : make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    const int kh = warp * 8 + (lane & 7);
    const int qh = lane & 15;
    const int g = lane / 4;
    float sums[2][2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float lo[4] = {}, hi[4] = {};
        const int h = half * 16 + qh;
#pragma unroll
        for (int d = 0; d < dim; d += 16) {
            uint32_t q0, q1, q2, q3, k0, k1;
            ldmatrix_x4(q0, q1, q2, q3, qs + h * dim + attn_smem_col(h, d + (lane & 16) / 2));
            ldmatrix_x2(k0, k1, ks + kh * dim + attn_smem_col(kh, d + (lane & 8)));
            if (d < dim / 2) mma_m16n8k16(lo, q0, q1, q2, q3, k0, k1);
            else mma_m16n8k16(hi, q0, q1, q2, q3, k0, k1);
        }
        const auto* w = a.weights + size_t(row) * heads + half * 16 + g;
        const float w0 = __bfloat162float(w[0]), w1 = __bfloat162float(w[8]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float x = __fmul_rn(fmaxf(lo[i] + hi[i], 0.0f), w0);
            const float y = __fmul_rn(fmaxf(lo[i + 2] + hi[i + 2], 0.0f), w1);
            // Triton's tree pairs h and h+8, then reduces h mod 8, then joins the two halves.
            float sum = x + y;
            sum += __shfl_xor_sync(0xffffffff, sum, 16);
            sum += __shfl_xor_sync(0xffffffff, sum, 8);
            sum += __shfl_xor_sync(0xffffffff, sum, 4);
            sums[half][i] = sum;
        }
    }
    if (g == 0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int offset = warp * 8 + 2 * (lane & 3) + i;
            const int col = first + offset;
            const float score = col < live ? sums[0][i] + sums[1][i] : -CUDART_INF_F;
            if (a.keys) {
                const int64_t key = index_score_key(score, col);
                if (col < a.n) static_cast<int64_t*>(a.out)[out + col] = key;
                if (tile == 64 && a.tmax) keys[offset] = col < a.n ? key : INT64_MIN;
            } else if (col < a.n) {
                static_cast<float*>(a.out)[out + col] = score;
            }
        }
    }
    if (tile == 64 && a.tmax) {
        __syncthreads();
        if (warp == 0) {
            int64_t best = max(keys[lane], keys[lane + 32]);
#pragma unroll
            for (int i = 16; i > 0; i /= 2) best = max(best, __shfl_xor_sync(0xffffffff, best, i));
            if (lane == 0) a.tmax[max_out] = best;
        }
    }
    pdl_launch();
}

}  // namespace dsv41_fp8

extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_index_score_rows(dsv41_fp8::IndexScoreRows a) {
    dsv41_fp8::index_score_rows<64>(a);
}

extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_index_score_decode(dsv41_fp8::IndexScoreRows a) {
    dsv41_fp8::index_score_rows<32>(a);
}

struct Bf16RowSlice {
    __nv_bfloat16* out;
    int width;
    int stride;
};

struct Bf16RowSlices {
    Bf16RowSlice slices[4];
};

extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_split_bf16_rows(const __nv_bfloat16* src, Bf16RowSlices group, int width) {
    const int row = blockIdx.x;
    const int slice = blockIdx.y;
    int start = 0;
    for (int i = 0; i < slice; ++i) start += group.slices[i].width;
    const auto& dst = group.slices[slice];
    dsv41_fp8::pdl_wait();
    for (int c = threadIdx.x; c < dst.width; c += blockDim.x) {
        dst.out[(size_t)row * dst.stride + c] = src[(size_t)row * width + start + c];
    }
    dsv41_fp8::pdl_launch();
}

struct RowSlicePair {
    Bf16RowSlice slices[2];
};

extern "C" __global__ void __launch_bounds__(128)
tf_dsv41_split_row_pair(const uint4* src, RowSlicePair pair, int f32) {
    const int row = blockIdx.x;
    const int elems_per_vec = f32 ? 4 : 8;
    const auto& a = pair.slices[0];
    const auto& b = pair.slices[1];
    const int wa = a.width / elems_per_vec;
    const int width = wa + b.width / elems_per_vec;
    auto* dst_a = reinterpret_cast<uint4*>(a.out) + size_t(row) * (a.stride / elems_per_vec);
    auto* dst_b = reinterpret_cast<uint4*>(b.out) + size_t(row) * (b.stride / elems_per_vec);
    dsv41_fp8::pdl_wait();
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        const uint4 v = src[size_t(row) * width + c];
        if (c < wa) dst_a[c] = v;
        else dst_b[c - wa] = v;
    }
    dsv41_fp8::pdl_launch();
}
