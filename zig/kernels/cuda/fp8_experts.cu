// Device code of fp8/experts.cu (lines 12-326, host launchers, comments and ATen dropped) and its instances.

#include <cuda_bf16.h>
#include <stdint.h>

#include "experts.cuh"
#include "common/fp_pairs.cuh"

namespace tf_fp8_experts {

constexpr int LANE4 = 2;
constexpr int BLOCK4 = 32 * LANE4;
constexpr int PER_SCALE = 4;

__device__ __forceinline__ uint4 ld_nc(const uint4* p) { return tf_common::ld_nc(p); }

using tf_common::fp8pair;

template <int M>
struct Stage {
  uint4 w[M][LANE4];
  uint2 xa[2], xb[2];
};

template <int M>
__device__ __forceinline__ void load_stage(Stage<M>& st, const uint4* blk, int g, int lane, int t,
                                           const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1) {
  const uint4* b = blk + (size_t)g * (M * BLOCK4) + lane * LANE4;
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int h = 0; h < LANE4; ++h) st.w[m][h] = ld_nc(b + m * BLOCK4 + h);
  const uint2 zero = make_uint2(0u, 0u);
  const int k0 = g * 32 + 4 * t;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    st.xa[h] = v0 ? __ldg(reinterpret_cast<const uint2*>(x0 + k0 + 16 * h)) : zero;
    st.xb[h] = v1 ? __ldg(reinterpret_cast<const uint2*>(x1 + k0 + 16 * h)) : zero;
  }
}

template <int M>
__device__ __forceinline__ void compute_stage(float (&part)[M][NTW][4], const Stage<M>& st) {
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t a0 = st.xa[h].x, a2 = st.xa[h].y, a1 = st.xb[h].x, a3 = st.xb[h].y;
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const uint32_t word = comp(st.w[m][h], j);
        mma(part[m][j], a0, a1, a2, a3, fp8pair(word), fp8pair(word >> 16));
      }
    }
}

template <int M>
__device__ __forceinline__ void k_loop(float (&acc)[M][1][NTW][4], const uint4* blk, const float* sc, int KG,
                                       int lane, int t, const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0,
                                       bool v1, int sstride) {
  constexpr int D = 2;
  Stage<M> st[D];
  float part[M][NTW][4];
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < KG) load_stage<M>(st[d], blk, d, lane, t, x0, x1, v0, v1);
  for (int g0 = 0; g0 < KG; g0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int g = g0 + d;
      if (g < KG) {
        if (g % PER_SCALE == 0) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) part[m][j][0] = part[m][j][1] = part[m][j][2] = part[m][j][3] = 0.f;
        }
        compute_stage<M>(part, st[d]);
        if (g + D < KG) load_stage<M>(st[d], blk, g + D, lane, t, x0, x1, v0, v1);
        if (g % PER_SCALE == PER_SCALE - 1) {
          const int sg = g / PER_SCALE;
#pragma unroll
          for (int m = 0; m < M; ++m) {
            const float s = __ldg(sc + m * sstride + sg);
#pragma unroll
            for (int j = 0; j < NTW; ++j)
#pragma unroll
              for (int q = 0; q < 4; ++q) acc[m][0][j][q] = fmaf(part[m][j][q], s, acc[m][0][j][q]);
          }
        }
      }
    }
  }
}

template <int M, int EPI, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
    fp8_expert_kernel(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                      const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                      const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                      float limit, int skip) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)x1r * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      k_loop<M>(acc, blk, sc, KG, lane, t, x0, x1, v0, v1, NR * SG);
      epilogue<EPI, M, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, limit);
    }
  }
}

constexpr int PWARPS = 4, PSTAGES = 4, PMIN = 1;

template <int M, int RT, int CW>
struct PromptCfg {
  static constexpr int RW = PWARPS / CW;
  static_assert(RW * RT * 16 == 64, "a prompt item holds 64 pairs");
};

template <int M, int EPI, int RT, int CW>
__global__ void __launch_bounds__(PWARPS * 32, PMIN)
    fp8_expert_prompt_kernel(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                             const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                             const int* __restrict__ items, const int* __restrict__ counts,
                             const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip) {
  constexpr int RW = PromptCfg<M, RT, CW>::RW;
  __shared__ uint4 sw[PSTAGES][CW][M * BLOCK4];
  __shared__ uint4 sx[PSTAGES][64][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int cw = warp % CW, rw = warp / CW;
  const int groups = NB / CW;
  const int units = __ldg(counts) * groups;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * CW + cw;
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    int pr0[RT], pr1[RT];
    bool v0[RT], v1[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int r0 = (rw * RT + r) * 16;
      v0[r] = r0 + gq < cnt;
      v1[r] = r0 + gq + 8 < cnt;
      pr0[r] = v0[r] ? __ldg(members + first + r0 + gq) : 0;
      pr1[r] = v1[r] ? __ldg(members + first + r0 + gq + 8) : 0;
    }
    const __nv_bfloat16* xrow[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int p = min((threadIdx.x + c * PWARPS * 32) / 4, cnt - 1);
      const int pr = __ldg(members + first + p);
      xrow[c] = X + (size_t)(slots ? pr / slots : pr) * x_stride + ((threadIdx.x + c * PWARPS * 32) % 4) * 8;
    }
    const uint4* base = W + ((size_t)e * NB + cg * CW) * (size_t)KG * (M * BLOCK4);
    auto stage = [&](int g) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int i = threadIdx.x + c * PWARPS * 32;
        cp16(&sx[g % PSTAGES][i / 4][i % 4], xrow[c] + g * 32);
      }
      for (int i = threadIdx.x; i < CW * M * BLOCK4; i += PWARPS * 32) {
        const int c = i / (M * BLOCK4), j = i % (M * BLOCK4);
        cp16(&sw[g % PSTAGES][c][j], base + ((size_t)c * KG + g) * (M * BLOCK4) + j);
      }
    };
    __syncthreads();
#pragma unroll
    for (int g = 0; g < PSTAGES - 1; ++g) {
      if (g < KG) stage(g);
      cp_commit();
    }
    float acc[M][RT][NTW][4];
    float part[M][RT][NTW][4];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
    const bool live = rw * RT * 16 < cnt;
    for (int g = 0; g < KG; ++g) {
      cp_wait<PSTAGES - 2>();
      __syncthreads();
      if (g + PSTAGES - 1 < KG) stage(g + PSTAGES - 1);
      cp_commit();
      if (!live) continue;
      if (g % PER_SCALE == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
              part[m][r][j][0] = part[m][r][j][1] = part[m][r][j][2] = part[m][r][j][3] = 0.f;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint2 xa[RT], xb[RT];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
          const int r0 = (rw * RT + r) * 16 + gq;
          xa[r] = reinterpret_cast<const uint2*>(&sx[g % PSTAGES][r0][0])[4 * h + t];
          xb[r] = reinterpret_cast<const uint2*>(&sx[g % PSTAGES][r0 + 8][0])[4 * h + t];
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const uint4 wv = sw[g % PSTAGES][cw][m * BLOCK4 + lane * LANE4 + h];
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const uint32_t word = comp(wv, j);
#if TF_FP_NATIVE
            const uint32_t b0 = tf_common::e4m3x2(word), b1 = tf_common::e4m3x2(word >> 16);
#else
            const uint32_t b0 = fp8pair(word), b1 = fp8pair(word >> 16);
#endif
#pragma unroll
            for (int r = 0; r < RT; ++r) mma(part[m][r][j], xa[r].x, xb[r].x, xa[r].y, xb[r].y, b0, b1);
          }
        }
      }
      if (g % PER_SCALE == PER_SCALE - 1) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const float s = __ldg(sc + m * NR * SG + g / PER_SCALE);
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
#pragma unroll
              for (int q = 0; q < 4; ++q) acc[m][r][j][q] = fmaf(part[m][r][j][q], s, acc[m][r][j][q]);
        }
      }
    }
    cp_wait<0>();
    if (live) {
#pragma unroll
      for (int r = 0; r < RT; ++r)
        epilogue<EPI, M, RT>(acc, r, out, N, cb * COLS + 2 * t, pr0[r], pr1[r], v0[r], v1[r], limit);
    }
  }
}

// The sm_103 decode form (fp8_expert_fast; Fp8Experts.fast, TF_SM103_EXPERTS), beside the kernels above, which stay
// as they are: Blackwell's cvt of e4m3 pairs where the image decodes natively (TF_FP_NATIVE: -Dnative-fp-decode on
// sm_103a / sm_120a) and fma.rn.f32x2 from sm_100. The same tiles, sums and order as fp8_expert_kernel (cvt of a
// non-NaN code is exact, f32x2 is two fmaf), so the same bits. (The prompt form already takes the cvt natively; an
// f32x2 copy of it measured within noise on GB300, so it has none.)
namespace fast {

// fp8pair(w) and fp8pair(w >> 16).
__device__ __forceinline__ void fp8pairs(uint32_t w, uint32_t& lo, uint32_t& hi) {
#if TF_FP_NATIVE
  asm("{ .reg .b16 l, h; mov.b32 {l, h}, %2; cvt.rn.bf16x2.e4m3x2 %0, l; cvt.rn.bf16x2.e4m3x2 %1, h; }"
      : "=r"(lo), "=r"(hi)
      : "r"(w));
#else
  lo = fp8pair(w);
  hi = fp8pair(w >> 16);
#endif
}

// a[q] = fmaf(p[q], s, a[q]) for q 0 .. 3.
__device__ __forceinline__ void fma4(float (&a)[4], const float (&p)[4], float s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#pragma unroll
  for (int q = 0; q < 4; q += 2)
    asm("{ .reg .b64 a, p, s; mov.b64 a, {%0, %1}; mov.b64 p, {%2, %3}; mov.b64 s, {%4, %4}; fma.rn.f32x2 a, p, s, a;"
        " mov.b64 {%0, %1}, a; }"
        : "+f"(a[q]), "+f"(a[q + 1])
        : "f"(p[q]), "f"(p[q + 1]), "f"(s));
#else
#pragma unroll
  for (int q = 0; q < 4; ++q) a[q] = fmaf(p[q], s, a[q]);
#endif
}

template <int M>
__device__ __forceinline__ void compute_hw(float (&part)[M][NTW][4], const Stage<M>& st) {
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t a0 = st.xa[h].x, a2 = st.xa[h].y, a1 = st.xb[h].x, a3 = st.xb[h].y;
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        uint32_t b0, b1;
        fp8pairs(comp(st.w[m][h], j), b0, b1);
        mma(part[m][j], a0, a1, a2, a3, b0, b1);
      }
    }
}

template <int M>
__device__ __forceinline__ void k_loop_hw_range(float (&acc)[M][1][NTW][4], const uint4* blk, const float* sc,
                                                int g_start, int g_end, int lane, int t, const __nv_bfloat16* x0,
                                                const __nv_bfloat16* x1, bool v0, bool v1, int sstride) {
  constexpr int D = 2;
  Stage<M> st[D];
  float part[M][NTW][4];
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (g_start + d < g_end) load_stage<M>(st[d], blk, g_start + d, lane, t, x0, x1, v0, v1);
  for (int g0 = g_start; g0 < g_end; g0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int g = g0 + d;
      if (g < g_end) {
        if (g % PER_SCALE == 0) {
#pragma unroll
          for (int m = 0; m < M; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j) part[m][j][0] = part[m][j][1] = part[m][j][2] = part[m][j][3] = 0.f;
        }
        compute_hw<M>(part, st[d]);
        if (g + D < g_end) load_stage<M>(st[d], blk, g + D, lane, t, x0, x1, v0, v1);
        if (g % PER_SCALE == PER_SCALE - 1) {
          const int sg = g / PER_SCALE;
#pragma unroll
          for (int m = 0; m < M; ++m) {
            const float s = __ldg(sc + m * sstride + sg);
#pragma unroll
            for (int j = 0; j < NTW; ++j) fma4(acc[m][0][j], part[m][j], s);
          }
        }
      }
    }
  }
}

template <int M>
__device__ __forceinline__ void k_loop_hw(float (&acc)[M][1][NTW][4], const uint4* blk, const float* sc, int KG,
                                       int lane, int t, const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0,
                                       bool v1, int sstride) {
  k_loop_hw_range<M>(acc, blk, sc, 0, KG, lane, t, x0, x1, v0, v1, sstride);
}

}  // namespace fast

template <int M, int EPI, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
    fp8_expert_fast(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                    const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                    float limit, int skip) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)x1r * x_stride;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      fast::k_loop_hw<M>(acc, blk, sc, KG, lane, t, x0, x1, v0, v1, NR * SG);
      epilogue<EPI, M, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, limit);
    }
  }
}

// 4-warp in-CTA split-K decode form for M=2 SwiGLU (requires KG % 16 == 0): cuts per-warp K-latency 4x on GB300.
extern "C" __global__ void __launch_bounds__(128)
    tf_fp8_expert_fast_up_sk4(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                              const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                              const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out,
                              int N, float limit, int skip) {
  __shared__ float smem[3][32][2 * NTW * 4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  const int kg_chunk = KG >> 2;
  const int g_start = warp * kg_chunk, g_end = g_start + kg_chunk;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (2 * BLOCK4);
    const float* sc = scale + ((size_t)e * 2 * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)x1r * x_stride;
      float acc[2][1][NTW][4];
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      fast::k_loop_hw_range<2>(acc, blk, sc, g_start, g_end, lane, t, x0, x1, v0, v1, NR * SG);
      if (warp > 0) {
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
          for (int j = 0; j < NTW; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) smem[warp - 1][lane][(m * NTW + j) * 4 + q] = acc[m][0][j][q];
      }
      __syncthreads();
      if (warp == 0) {
#pragma unroll
        for (int w = 0; w < 3; ++w)
#pragma unroll
          for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
#pragma unroll
              for (int q = 0; q < 4; ++q) acc[m][0][j][q] += smem[w][lane][(m * NTW + j) * 4 + q];
        epilogue<2, 2, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, limit);
      }
      __syncthreads();
    }
  }
}

// 4-warp in-CTA split-K decode form for M=1 BF16 down (requires KG % 16 == 0): fills all 160 SMs on GB300 at C1.
extern "C" __global__ void __launch_bounds__(128)
    tf_fp8_expert_fast_down_bf16_sk4(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                     const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                                     const int* __restrict__ items, const int* __restrict__ counts,
                                     const int* __restrict__ members, void* __restrict__ out, int N, float limit,
                                     int skip) {
  __shared__ float smem[3][32][NTW * 4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  const int SG = KG / PER_SCALE, NR = (NB * COLS) / 128;
  const int kg_chunk = KG >> 2;
  const int g_start = warp * kg_chunk, g_end = g_start + kg_chunk;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * BLOCK4;
    const float* sc = scale + ((size_t)e * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const int x0r = slots ? pr0 / slots : pr0, x1r = slots ? pr1 / slots : pr1;
      const __nv_bfloat16* x0 = X + (size_t)x0r * x_stride;
      const __nv_bfloat16* x1 = X + (size_t)x1r * x_stride;
      float acc[1][1][NTW][4];
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[0][0][j][0] = acc[0][0][j][1] = acc[0][0][j][2] = acc[0][0][j][3] = 0.f;
      fast::k_loop_hw_range<1>(acc, blk, sc, g_start, g_end, lane, t, x0, x1, v0, v1, NR * SG);
      if (warp > 0) {
#pragma unroll
        for (int j = 0; j < NTW; ++j)
#pragma unroll
          for (int q = 0; q < 4; ++q) smem[warp - 1][lane][j * 4 + q] = acc[0][0][j][q];
      }
      __syncthreads();
      if (warp == 0) {
#pragma unroll
        for (int w = 0; w < 3; ++w)
#pragma unroll
          for (int j = 0; j < NTW; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[0][0][j][q] += smem[w][lane][j * 4 + q];
        epilogue<3, 1, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, limit);
      }
      __syncthreads();
    }
  }
}

// 1-warp/CTA branchless PF=4 L2::256B sm_103 decode kernel (Fp8Experts.Fast.pf4, opt-out TF_FP8_PF4=0):
// 0 SMEM, 0 barriers, 0 spills, 100% bit-exact with fp8_expert_fast (+9-26% faster at C16 across all 5 FP8 families).
__device__ __forceinline__ uint4 ld_nc_256(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
#else
  return ld_nc(p);
#endif
}

__device__ __forceinline__ void cp16z(void* dst, const void* src, bool valid) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

template <int M, int EPI, int PF>
__device__ __forceinline__ void fp8_decode_w1_pf4_body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                                       const uint4* __restrict__ W, const float* __restrict__ scale,
                                                       int KG, int NB, const int* __restrict__ items,
                                                       const int* __restrict__ counts, const int* __restrict__ members,
                                                       void* __restrict__ out, int N, float limit, int skip) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB, SG = KG >> 2, NR = (NB * COLS) / 128;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip || cnt <= 0) continue;
    const uint4* wbase = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4) + lane * 2;
    const float* sc = scale + ((size_t)e * M * NR + (cb * COLS) / 128) * SG;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      const bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      const int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      const int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const __nv_bfloat16* x0 = X + (size_t)(slots ? pr0 / slots : pr0) * x_stride + 4 * t;
      const __nv_bfloat16* x1 = X + (size_t)(slots ? pr1 / slots : pr1) * x_stride + 4 * t;
      float acc[M][1][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j) acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      uint4 wr[PF][M][2];
      auto load_w = [&](int p, int g) {
        const uint4* b = wbase + (size_t)g * (M * BLOCK4);
#pragma unroll
        for (int m = 0; m < M; ++m) {
          wr[p][m][0] = ld_nc_256(b + m * BLOCK4);
          wr[p][m][1] = ld_nc_256(b + m * BLOCK4 + 1);
        }
      };
#pragma unroll
      for (int p = 0; p < PF; ++p) load_w(p, p);
      for (int sg = 0; sg < SG; ++sg) {
        float part[M][NTW][4];
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int j = 0; j < NTW; ++j) part[m][j][0] = part[m][j][1] = part[m][j][2] = part[m][j][3] = 0.f;
#pragma unroll
        for (int gg = 0; gg < 4; ++gg) {
          const int g = sg * 4 + gg, p = gg % PF;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int ko = g * 32 + 16 * h;
            const uint2 xa = v0 ? __ldg(reinterpret_cast<const uint2*>(x0 + ko)) : make_uint2(0, 0);
            const uint2 xb = v1 ? __ldg(reinterpret_cast<const uint2*>(x1 + ko)) : make_uint2(0, 0);
#pragma unroll
            for (int m = 0; m < M; ++m) {
              const uint4 wv = wr[p][m][h];
#pragma unroll
              for (int j = 0; j < NTW; ++j) {
                uint32_t b0, b1;
                fast::fp8pairs(comp(wv, j), b0, b1);
                mma(part[m][j], xa.x, xb.x, xa.y, xb.y, b0, b1);
              }
            }
          }
          if (g + PF < KG) load_w(p, g + PF);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const float s = __ldg(sc + m * NR * SG + sg);
#pragma unroll
          for (int j = 0; j < NTW; ++j) fast::fma4(acc[m][0][j], part[m][j], s);
        }
      }
      epilogue<EPI, M, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, limit);
    }
  }
}

// CW=4 (128 cols = 1 FP8 scale block, RT=2 = 32 rows/pass) sm_103 prompt kernel (Fp8Experts.Fast.prompt_cw4,
// opt-out TF_FP8_PROMPT_CW4=0): 4 warps share ONE X buffer in SMEM (cp.async.cg, STX=4), stream W via L2::256B
// (PFW=4), zero stack spills, 100% bit-exact with fp8_expert_fast!
template <int M, int EPI>
__device__ __forceinline__ void fp8_prompt_cw4_body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                                    const uint4* __restrict__ W, const float* __restrict__ scale,
                                                    int KG, int NB, const int* __restrict__ items,
                                                    const int* __restrict__ counts, const int* __restrict__ members,
                                                    void* __restrict__ out, int N, float limit, int skip) {
  constexpr int RT = 2, STX = 4, PFW = 4;
  __shared__ uint4 sx[STX][RT * 16][4];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, t = lane & 3;
  const int groups = NB >> 2, units = __ldg(counts) * groups;
  const int SG = KG >> 2, NR = (NB * COLS) / 128;
  const int xr = tid >> 2, xq = tid & 3;

  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip || cnt <= 0) continue;
    const int cb = cg * 4 + warp;
    const uint4* wbase = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4) + lane * 2;
    const float* sc = scale + ((size_t)e * M * NR + cg) * SG;

    for (int rbase = 0; rbase < cnt; rbase += RT * 16) {
      const int rem = cnt - rbase;
      const int nrows = rem > RT * 16 ? RT * 16 : rem;
      int pr0[RT], pr1[RT];
      bool v0[RT], v1[RT];
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const int idx0 = rbase + r * 16 + gq, idx1 = idx0 + 8;
        v0[r] = idx0 < cnt;
        v1[r] = idx1 < cnt;
        pr0[r] = v0[r] ? __ldg(members + first + idx0) : 0;
        pr1[r] = v1[r] ? __ldg(members + first + idx1) : 0;
      }
      const bool xv = xr < nrows;
      const int xpr = xv ? __ldg(members + first + rbase + xr) : 0;
      const __nv_bfloat16* xsrc = X + (size_t)(slots ? xpr / slots : xpr) * x_stride + xq * 8;

      auto stage_x = [&](int g) {
        const int s = g % STX;
        cp16z(&sx[s][xr][xq], xsrc + g * 32, xv);
        cp_commit();
      };
      uint4 wr[PFW][M][2];
      auto load_w = [&](int p, int g) {
        const uint4* b = wbase + (size_t)g * (M * BLOCK4);
#pragma unroll
        for (int m = 0; m < M; ++m) {
          wr[p][m][0] = ld_nc_256(b + m * BLOCK4);
          wr[p][m][1] = ld_nc_256(b + m * BLOCK4 + 1);
        }
      };

      __syncthreads();
#pragma unroll
      for (int g = 0; g < STX - 1; ++g)
        if (g < KG) stage_x(g);
        else cp_commit();
#pragma unroll
      for (int p = 0; p < PFW; ++p)
        if (p < KG) load_w(p, p);

      float acc[M][RT][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
          for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;

      for (int sg = 0; sg < SG; ++sg) {
        float part[M][RT][NTW][4];
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
              part[m][r][j][0] = part[m][r][j][1] = part[m][r][j][2] = part[m][r][j][3] = 0.f;
#pragma unroll
        for (int gg = 0; gg < 4; ++gg) {
          const int g = sg * 4 + gg, p = gg, s = g % STX;
          cp_wait<STX - 2>();
          __syncthreads();
          if (g + STX - 1 < KG) stage_x(g + STX - 1);
          else cp_commit();
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            uint2 xa[RT], xb[RT];
#pragma unroll
            for (int r = 0; r < RT; ++r) {
              const int rr = r * 16 + gq;
              xa[r] = reinterpret_cast<const uint2*>(&sx[s][rr][0])[4 * h + t];
              xb[r] = reinterpret_cast<const uint2*>(&sx[s][rr + 8][0])[4 * h + t];
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
              const uint4 wv = wr[p][m][h];
#pragma unroll
              for (int j = 0; j < NTW; ++j) {
                uint32_t b0, b1;
                fast::fp8pairs(comp(wv, j), b0, b1);
#pragma unroll
                for (int r = 0; r < RT; ++r) mma(part[m][r][j], xa[r].x, xb[r].x, xa[r].y, xb[r].y, b0, b1);
              }
            }
          }
          if (g + PFW < KG) load_w(p, g + PFW);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const float sv = __ldg(sc + m * NR * SG + sg);
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int j = 0; j < NTW; ++j) fast::fma4(acc[m][r][j], part[m][r][j], sv);
        }
      }
      cp_wait<0>();
#pragma unroll
      for (int r = 0; r < RT; ++r)
        epilogue<EPI, M, RT>(acc, r, out, N, cb * COLS + 2 * t, pr0[r], pr1[r], v0[r], v1[r], limit);
    }
  }
}

#define TF_FP8_DEC_PF4(NAME, M, EPI, MINB)                                                                            \
  extern "C" __global__ void __launch_bounds__(32, MINB) NAME(                                                        \
      const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,                     \
      const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items, const int* __restrict__ counts, \
      const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip) {                       \
    fp8_decode_w1_pf4_body<M, EPI, 4>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit,   \
                                      skip);                                                                          \
  }
TF_FP8_DEC_PF4(tf_fp8_expert_fast_up_pf4, 2, 2, 12)
TF_FP8_DEC_PF4(tf_fp8_expert_fast_down_f32_pf4, 1, 0, 16)
TF_FP8_DEC_PF4(tf_fp8_expert_fast_down_bf16_pf4, 1, 3, 16)
#undef TF_FP8_DEC_PF4

#define TF_FP8_PROMPT_CW4(NAME, M, EPI, MINB)                                                                         \
  extern "C" __global__ void __launch_bounds__(128, MINB) NAME(                                                       \
      const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,                     \
      const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items, const int* __restrict__ counts, \
      const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip) {                       \
    fp8_prompt_cw4_body<M, EPI>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N, limit, skip);  \
  }
TF_FP8_PROMPT_CW4(tf_fp8_expert_prompt_up_cw4, 2, 2, 2)
TF_FP8_PROMPT_CW4(tf_fp8_expert_prompt_down_f32_cw4, 1, 0, 3)
TF_FP8_PROMPT_CW4(tf_fp8_expert_prompt_down_bf16_cw4, 1, 3, 3)
#undef TF_FP8_PROMPT_CW4

// The instances fp8_experts_cuda and fp8_experts_prompt_cuda launch: SwiGLU gate-up, fp32 and bf16 down.
template __global__ void fp8_expert_kernel<2, 2, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_kernel<1, 0, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_kernel<1, 3, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_prompt_kernel<2, 2, 2, 2>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_prompt_kernel<1, 0, 4, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_prompt_kernel<1, 3, 4, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
// The sm_103 decode forms of the first three (Fp8Experts.fast, TF_SM103_EXPERTS), plus 1-warp CTA for small grids.
template __global__ void fp8_expert_fast<2, 2, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_fast<2, 2, 1>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_fast<1, 0, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void fp8_expert_fast<1, 3, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
}
