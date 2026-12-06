// DeepSeek-V4.1 official FP8 (E4M3 + 32x32 UE8M0) & BF16 dense linears for sm_103a (GB300) and sm_80+.
// Zero weight repacking: reads row-major checkpoint layout [N, K] (and [N/32, K/32] UE8M0 scales) directly.
// High-bandwidth K=128 LDG.E.128 K-permuted MMA layout:
//   Each lane t in 0..3 owns one full 32-element scale block (k = 128*g4 + 32*t .. +31), loading 2x uint4 (32B FP8)
//   or 4x uint4 (64B BF16) -> 128B/256B fully coalesced cacheline transactions across t=0..3, zero shuffles, zero smem.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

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
