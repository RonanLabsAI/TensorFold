// Device code of nvfp4/experts.cu (lines 14-149, host launchers, comments and ATen dropped) and its instances.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "experts.cuh"

namespace tf_nvfp4_experts {

constexpr int BLOCK4 = 36;

__device__ __forceinline__ uint4 ld_nc(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

__device__ __forceinline__ uint32_t fp4pair(uint32_t w, int s) {
  const uint32_t v = w >> s;
  const uint32_t t = ((v & 0x00070007u) << 6) | ((v & 0x00080008u) << 12);
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7E807E80u), "r"(0x80008000u));
  return r;
}

__device__ __forceinline__ float e4m3f(uint32_t b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3)));
}

template <int M>
struct Stage {
  uint4 w[M];
  uint4 s[M];
  uint2 xa[2], xb[2];
};

template <int M>
__device__ __forceinline__ void load_stage(Stage<M>& st, const uint4* blk, int g, int lane, int t,
                                           const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1) {
  const uint4* b = blk + (size_t)g * (M * BLOCK4);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    st.w[m] = ld_nc(b + m * BLOCK4 + lane);
    st.s[m] = ld_nc(b + m * BLOCK4 + 32 + t);
  }
  const uint2 zero = make_uint2(0u, 0u);
  const int k0 = g * 32 + 4 * t;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    st.xa[h] = v0 ? __ldg(reinterpret_cast<const uint2*>(x0 + k0 + 16 * h)) : zero;
    st.xb[h] = v1 ? __ldg(reinterpret_cast<const uint2*>(x1 + k0 + 16 * h)) : zero;
  }
}

template <int M>
__device__ __forceinline__ void compute_stage(float (&acc)[M][1][NTW][4], const Stage<M>& st, bool hi) {
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t a0 = st.xa[h].x, a2 = st.xa[h].y, a1 = st.xb[h].x, a3 = st.xb[h].y;
#pragma unroll
      for (int j = 0; j < NTW; ++j) {
        const uint32_t word = comp(st.w[m], j);
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        mma(p, a0, a1, a2, a3, fp4pair(word, 8 * h), fp4pair(word, 8 * h + 4));
        const uint32_t sw = comp(st.s[m], 2 * h + (j >> 1));
        const int sh = (j & 1) * 16;
        const float s0 = e4m3f((sw >> sh) & 0xFFu), s1 = e4m3f((sw >> (sh + 8)) & 0xFFu);
        float(&a)[4] = acc[m][0][j];
        a[0] = fmaf(p[0], s0, a[0]);
        a[1] = fmaf(p[1], s1, a[1]);
        if (hi) {
          a[2] = fmaf(p[2], s0, a[2]);
          a[3] = fmaf(p[3], s1, a[3]);
        }
      }
    }
}

template <int M>
__device__ __forceinline__ void k_loop(float (&acc)[M][1][NTW][4], const uint4* blk, int KG, int lane, int t,
                                       const __nv_bfloat16* x0, const __nv_bfloat16* x1, bool v0, bool v1) {
  constexpr int D = 2;
  Stage<M> st[D];
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < KG) load_stage<M>(st[d], blk, d, lane, t, x0, x1, v0, v1);
  for (int g0 = 0; g0 < KG; g0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int g = g0 + d;
      if (g < KG) {
        compute_stage<M>(acc, st[d], v1);
        if (g + D < KG) load_stage<M>(st[d], blk, g + D, lane, t, x0, x1, v0, v1);
      }
    }
  }
}

template <int M, int EPI, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
    nvfp4_expert_kernel(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                        const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                        const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,
                        float limit, int skip) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * BLOCK4);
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
      k_loop<M>(acc, blk, KG, lane, t, x0, x1, v0, v1);
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float g = __ldg(scale + e * M + m);
#pragma unroll
        for (int j = 0; j < NTW; ++j)
#pragma unroll
          for (int q = 0; q < 4; ++q) acc[m][0][j][q] *= g;
      }
      epilogue<EPI, M, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, limit);
    }
  }
}

// The prompt form's tile: 16 RT rows a warp, WM x WN warps (BM pairs of one item by WN 32-column blocks a CTA).
template <int M, int RT, int WM, int WN>
struct Prompt4 {
  static constexpr int THREADS = WM * WN * 32, BM = 16 * RT * WM, XC = 8, SG = 2, WB = M * BLOCK4;
  static constexpr int XU = BM * XC, WU = WN * SG * WB, SU = XU + WU;  // uint4 a stage: 64 inputs of X, then weights
  static constexpr int XPT = (XU + THREADS - 1) / THREADS;
  static constexpr int STAGES = SU * 16 * 4 <= 49152 ? 4 : SU * 16 * 3 <= 49152 ? 3 : 2;
  // row r's 16-byte chunk c: rows r .. r + 3 put a 16-input block's lanes on distinct banks
  static __device__ __forceinline__ int chunk(int r, int c) { return r * XC + (c ^ ((r & 3) << 1)); }
};

// An e4m3 scale in both bf16 halves (bytes 0 and 2 of x, the others zero), exact.
__device__ __forceinline__ uint32_t e4m3x2(uint32_t x) {
  const uint32_t t = ((x & 0x007F007Fu) << 4) | ((x & 0x00800080u) << 8);
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7B807B80u), "r"(0x80008000u));
  return r;
}

// a * b in bf16 pairs; exact for e2m1 codes times e4m3 scales (six significant bits at most).
__device__ __forceinline__ uint32_t mul2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
  return r;
}

// Blackwell's cvt of e2m1 and e4m3 pairs (the sm_103 forms below, TF_SM103_EXPERTS) where the image is arch-specific
// (sm_100a / sm_103a / sm_120a); each the bits of the software forms above (cvt of a non-NaN code is exact).
#if defined(__CUDA_ARCH__) && ((defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ >= 1000) || \
                               (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1000))
#define TF_NVFP4_HW 1
#else
#define TF_NVFP4_HW 0
#endif

// fp4pair(w, 8h) and fp4pair(w, 8h + 4) for both halves h: nibble pairs (2h, 2h + 4) and (2h + 1, 2h + 5).
__device__ __forceinline__ void fp4quad(uint32_t w, uint32_t (&b)[2][2]) {
#if TF_NVFP4_HW
  // bytes 0 and 1 of q hold nibbles (0, 4) and (2, 6), of r (1, 5) and (3, 7), the first in the low nibble
  constexpr uint32_t LO = 0x0F0F0F0Fu;
  const uint32_t q = (w & LO) | ((w >> 12) & ~LO), r = ((w >> 4) & LO) | ((w >> 16) & ~LO);
  asm("{ .reg .b8 a0, a1, a2, a3; mov.b32 {a0, a1, a2, a3}, %4; cvt.rn.bf16x2.e2m1x2 %0, a0; cvt.rn.bf16x2.e2m1x2 %1, a1;"
      " mov.b32 {a0, a1, a2, a3}, %5; cvt.rn.bf16x2.e2m1x2 %2, a0; cvt.rn.bf16x2.e2m1x2 %3, a1; }"
      : "=r"(b[0][0]), "=r"(b[1][0]), "=r"(b[0][1]), "=r"(b[1][1])
      : "r"(q), "r"(r));
#else
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    b[h][0] = fp4pair(w, 8 * h);
    b[h][1] = fp4pair(w, 8 * h + 4);
  }
#endif
}

// e4m3x2(x) of bytes 0 and 2 of x (the others zero): the scale in both bf16 halves.
template <bool HW>
__device__ __forceinline__ uint32_t e4m3dup(uint32_t x) {
#if TF_NVFP4_HW
  if constexpr (HW) {
    uint32_t r;
    asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.bf16x2.e4m3x2 %0, lo; }" : "=r"(r) : "r"(__byte_perm(x, 0u, 0x20u)));
    return r;
  }
#endif
  return e4m3x2(x);
}

// Prompt rows, 64 inputs a stage, one fp32 sum over K; NT (row tiles a warp) is constant so no branch splits mma.
template <int M, int EPI, int RT, int WM, int WN, int NT, bool HW>
__device__ __forceinline__ void prompt_tiles(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                             const uint4* __restrict__ W, const float* __restrict__ scale, int KG,
                                             int NB, const int* __restrict__ members, void* __restrict__ out, int N,
                                             float limit, int cbt, int e, int first, int cnt) {
  using P = Prompt4<M, RT, WM, WN>;
  constexpr int STAGES = P::STAGES;
  extern __shared__ uint4 sm[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WN, wn = warp - wm * WN;
  const int t = lane & 3, gq = lane >> 2, cb = cbt * WN + wn, cbs = min(WN, NB - cbt * WN);
  const __nv_bfloat16* xsrc[P::XPT];
  int xdst[P::XPT];
#pragma unroll
  for (int i = 0; i < P::XPT; ++i) {
    const int q = tid + i * P::THREADS, r = q / P::XC, c = q - r * P::XC;
    xdst[i] = P::chunk(r, c);
    xsrc[i] = nullptr;
    if (q < P::XU && r < cnt) {
      const int p = __ldg(members + first + r);
      xsrc[i] = X + (size_t)(slots ? p / slots : p) * x_stride + 8 * c;
    }
  }
  const uint4* wsrc = W + ((size_t)e * NB + cbt * WN) * (size_t)KG * P::WB;
  auto stage = [&](int s, int g0) {  // k32 groups g0 .. g0 + ng - 1 (ng < SG only at an odd end)
    const int ng = min(P::SG, KG - g0);
    uint4* xs = sm + s * P::SU;
#pragma unroll
    for (int i = 0; i < P::XPT; ++i)
      if (xsrc[i] && ((tid + i * P::THREADS) % P::XC) < ng * 4) cp16(xs + xdst[i], xsrc[i] + (size_t)g0 * 32);
    uint4* ws = xs + P::XU;
    for (int q = tid; q < cbs * P::SG * P::WB; q += P::THREADS) {
      const int j = q / (P::SG * P::WB), o = q - j * P::SG * P::WB;
      if (o < ng * P::WB) cp16(ws + q, wsrc + ((size_t)j * KG + g0) * P::WB + o);
    }
  };
  constexpr int TA = NT > 0 ? NT : 1;  // array extent
  const int base = 16 * RT * wm;
  const bool active = NT > 0 && cb < NB;
  const uint32_t b = gq & 1;  // byte 2 (j & 1) + (gq & 1) of a scale word holds column j * 8 + gq's scale
  const uint32_t pick[2] = {b | 0x4040u | (b << 8), (b + 2) | 0x4040u | ((b + 2) << 8)};
  float acc[M][TA][NTW][4];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < NT; ++r)
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
  const int steps = (KG + P::SG - 1) / P::SG;
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < steps) stage(s, s * P::SG);
    cp_commit();
  }
  for (int k = 0; k < steps; ++k) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (k + STAGES - 1 < steps) stage((k + STAGES - 1) % STAGES, (k + STAGES - 1) * P::SG);
    cp_commit();
    if (!active) continue;
    const uint4* xs = sm + (k % STAGES) * P::SU;
#pragma unroll
    for (int gi = 0; gi < P::SG; ++gi) {
      if (k * P::SG + gi >= KG) break;
      const uint4* ws = xs + P::XU + (wn * P::SG + gi) * P::WB;
      uint4 wv[M];
      uint2 sc[M][2];
#pragma unroll
      for (int m = 0; m < M; ++m) {
        wv[m] = ws[m * BLOCK4 + lane];
        // column j * 8 + gq's scales of 16-block h: bytes 2j + (gq & 1) of an 8-byte run
#pragma unroll
        for (int h = 0; h < 2; ++h)
          sc[m][h] = reinterpret_cast<const uint2*>(ws + m * BLOCK4 + 32)[(gq >> 1) * 2 + h];
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint2 xa[TA], xb[TA];
        const int u = gi * 8 + h * 4 + t;  // the 8-byte unit holding lane t's inputs 16h + 4t .. + 3 of group gi
#pragma unroll
        for (int r = 0; r < NT; ++r) {
          const int r0 = base + 16 * r + gq;
          xa[r] = reinterpret_cast<const uint2*>(xs + P::chunk(r0, u >> 1))[u & 1];
          xb[r] = reinterpret_cast<const uint2*>(xs + P::chunk(r0 + 8, u >> 1))[u & 1];
        }
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
          for (int j = 0; j < NTW; ++j) {
            const uint32_t word = comp(wv[m], j);
            const uint32_t sv = e4m3dup<HW>(__byte_perm(j < 2 ? sc[m][h].x : sc[m][h].y, 0u, pick[j & 1]));
            uint32_t b0, b1;
            if constexpr (HW) {
              uint32_t q[2][2];
              fp4quad(word, q);
              b0 = mul2(q[h][0], sv), b1 = mul2(q[h][1], sv);
            } else {
              b0 = mul2(fp4pair(word, 8 * h), sv), b1 = mul2(fp4pair(word, 8 * h + 4), sv);
            }
#pragma unroll
            for (int r = 0; r < NT; ++r) mma(acc[m][r][j], xa[r].x, xb[r].x, xa[r].y, xb[r].y, b0, b1);
          }
      }
    }
  }
  if (!active) return;
  if constexpr (NT > 0) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float g = __ldg(scale + e * M + m);
#pragma unroll
      for (int r = 0; r < NT; ++r)
#pragma unroll
        for (int j = 0; j < NTW; ++j)
#pragma unroll
          for (int q = 0; q < 4; ++q) acc[m][r][j][q] *= g;
    }
#pragma unroll
    for (int r = 0; r < NT; ++r) {
      const int m0 = base + 16 * r + gq, m1 = m0 + 8;
      const bool v0 = m0 < cnt, v1 = m1 < cnt;
      const int p0 = v0 ? __ldg(members + first + m0) : 0, p1 = v1 ? __ldg(members + first + m1) : 0;
      epilogue<EPI, M, TA>(acc, r, out, N, cb * COLS + 2 * t, p0, p1, v0, v1, limit);
    }
  }
}

template <int M, int EPI, int RT, int WM, int WN, bool HW = false>
__device__ __forceinline__ void prompt_body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                            const uint4* __restrict__ W, const float* __restrict__ scale, int KG,
                                            int NB, const int* __restrict__ items, const int* __restrict__ counts,
                                            const int* __restrict__ members, void* __restrict__ out, int N,
                                            float limit, int skip) {
  static_assert(RT == 4, "the dispatch below spells out 0 .. 4 row tiles");
  const int nbt = (NB + WN - 1) / WN, it = blockIdx.x / nbt, cbt = blockIdx.x - it * nbt;
  if (it >= __ldg(counts)) return;
  const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
  if (e == skip) return;  // an expert the family computes itself, left alone as the decode form does
  const int nt = max(0, min(RT, (cnt - 16 * RT * ((threadIdx.x >> 5) / WN) + 15) >> 4));
#define TF_TILES(NT) \
  prompt_tiles<M, EPI, RT, WM, WN, NT, HW>(X, x_stride, slots, W, scale, KG, NB, members, out, N, limit, cbt, e, first, cnt)
  switch (nt) {
    case 4: TF_TILES(4); break;
    case 3: TF_TILES(3); break;
    case 2: TF_TILES(2); break;
    case 1: TF_TILES(1); break;
    default: TF_TILES(0);
  }
#undef TF_TILES
}

// The instances: SwiGLU gate-up, fp32 and bf16 down, and relu^2 up for experts without a gate (Nemotron).
template __global__ void nvfp4_expert_kernel<2, 2, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void nvfp4_expert_kernel<1, 0, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void nvfp4_expert_kernel<1, 3, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
template __global__ void nvfp4_expert_kernel<1, 1, 4>(const __nv_bfloat16* __restrict__, int, int, const uint4* __restrict__, const float* __restrict__, int, int, const int* __restrict__, const int* __restrict__, const int* __restrict__, void* __restrict__, int, float, int);
}

// The prompt form's entries, 4 row tiles a warp in one row of WN warps: relu^2 up, SwiGLU gate-up, bf16 sums down.
#define TF_NVFP4_PROMPT(NAME, M, EPI, WN)                                                                              \
  extern "C" __global__ void __launch_bounds__(WN * 32) NAME(                                                        \
      const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,                     \
      const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items, const int* __restrict__ counts, \
      const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip) {                       \
    tf_nvfp4_experts::prompt_body<M, EPI, 4, 1, WN>(X, x_stride, slots, W, scale, KG, NB, items, counts, members,    \
                                                    out, N, limit, skip);                                            \
  }
TF_NVFP4_PROMPT(tf_nvfp4_prompt_relu2, 1, 1, 8)
TF_NVFP4_PROMPT(tf_nvfp4_prompt_swiglu, 2, 2, 4)
TF_NVFP4_PROMPT(tf_nvfp4_prompt_down, 1, 3, 8)

// Their sm_103 forms (TF_SM103_EXPERTS): the e2m1 and e4m3 cvt, the same tiles and bits.
#define TF_NVFP4_PROMPT_FAST(NAME, M, EPI, WN)                                                                         \
  extern "C" __global__ void __launch_bounds__(WN * 32) NAME(                                                        \
      const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,                     \
      const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items, const int* __restrict__ counts, \
      const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip) {                       \
    tf_nvfp4_experts::prompt_body<M, EPI, 4, 1, WN, true>(X, x_stride, slots, W, scale, KG, NB, items, counts,      \
                                                          members, out, N, limit, skip);                             \
  }
TF_NVFP4_PROMPT_FAST(tf_nvfp4_prompt_relu2_fast, 1, 1, 8)
TF_NVFP4_PROMPT_FAST(tf_nvfp4_prompt_swiglu_fast, 2, 2, 4)
TF_NVFP4_PROMPT_FAST(tf_nvfp4_prompt_down_fast, 1, 3, 8)

// sm_103 decode rows (TF_SM103_EXPERTS, default on). Swap-AB: the weights are the mma's A (two 8-column tiles of a
// block a call) and up to 8 rows its B, so a decode row costs half the mma of the form above. Each warp streams its
// (unit, row tile, k32 group) sequence, unit boundaries included, through its own ring of ST cp.async stages (codes,
// scales and the rows' inputs), and unpacks e2m1 codes and e4m3 scales with Blackwell's cvt where the image is
// arch-specific (sm_100a / sm_103a / sm_120a), fp4pair and e4m3f elsewhere. Every output's fp32 chain is the decode
// form's: the same k16 products from zero in one mma, fmaf by its column's scale, h 0 before h 1, groups in order, the
// global scale last, then the same epilogue arithmetic; so its bits are too (fma.rn.f32x2 is two fmaf).

namespace tf_nvfp4_sm103 {

using tf_nvfp4_experts::BLOCK4;

using tf_nvfp4_experts::fp4quad;

// e4m3f of bytes c and c + 2 of x (c 0 or 1).
__device__ __forceinline__ float2 e4m3gap(uint32_t x, int c) {
#if TF_NVFP4_HW
  const uint32_t two = __byte_perm(x, 0u, c ? 0x31u : 0x20u);
  uint32_t p;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %1; cvt.rn.bf16x2.e4m3x2 %0, lo; }" : "=r"(p) : "r"(two));
  return make_float2(__uint_as_float(p << 16), __uint_as_float(p & 0xFFFF0000u));
#else
  return make_float2(tf_nvfp4_experts::e4m3f((x >> (8 * c)) & 0xFFu), tf_nvfp4_experts::e4m3f((x >> (8 * c + 16)) & 0xFFu));
#endif
}

// a[i] = fmaf(p[i], s, a[i]) for i 0, 1: one fma.rn.f32x2 from sm_100 on.
__device__ __forceinline__ void fma2(float& a0, float& a1, float p0, float p1, float s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm("{ .reg .b64 a, p, s; mov.b64 a, {%0, %1}; mov.b64 p, {%2, %3}; mov.b64 s, {%4, %4}; fma.rn.f32x2 a, p, s, a;"
      " mov.b64 {%0, %1}, a; }"
      : "+f"(a0), "+f"(a1)
      : "f"(p0), "f"(p1), "f"(s));
#else
  a0 = fmaf(p0, s, a0);
  a1 = fmaf(p1, s, a1);
#endif
}

__device__ __forceinline__ void cp8(void* dst, const void* src) {
  const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(src));
}

// A warp's columns: JN pairs of 8-column tiles (2: a whole 32-column block, 1: half of one, twice the warps).
// A ring stage (uint4): per m, the block's codes this warp reads (32 uint4, or 16 of uint2 halves) and its 4 scale
// uint4; then the inputs, [row half][h][lane] uint2 (rows gq and gq + 8).
template <int M, int JN>
struct Slot {
  static constexpr int WM = (JN == 2 ? 32 : 16) + 4, W = M * WM, X = 64, ALL = W + X;
};

template <int M, int JN, int ST>
constexpr int smem_bytes(int warps) {
  return warps * ST * Slot<M, JN>::ALL * 16;
}

// One k32 group of a row tile: RN halves of 8 rows. acc[m][rn][jp][q]: column (2 (jp0 + jp) + q / 2) * 8 + gq,
// row rn * 8 + 2t + q % 2.
template <int M, int JN, int RN>
__device__ __forceinline__ void stage(float (&acc)[M][2][JN][4], const uint4* st, int lane, int gq, int jp0) {
  using S = Slot<M, JN>;
  const uint2* xs = reinterpret_cast<const uint2*>(st + S::W);
  const int c = gq & 1;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const uint4* blk = st + m * S::WM;
    uint32_t words[2 * JN];
    if constexpr (JN == 2) {
      const uint4 wv = blk[lane];
      words[0] = wv.x, words[1] = wv.y, words[2] = wv.z, words[3] = wv.w;
    } else {
      const uint2 wv = reinterpret_cast<const uint2*>(blk)[lane];
      words[0] = wv.x, words[1] = wv.y;
    }
    const uint4 sv = blk[S::WM - 4 + (gq >> 1)];
    uint32_t b[2 * JN][2][2];
#pragma unroll
    for (int j = 0; j < 2 * JN; ++j) fp4quad(words[j], b[j]);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint2 x[RN];
#pragma unroll
      for (int rn = 0; rn < RN; ++rn) x[rn] = xs[(rn * 2 + h) * 32 + lane];
#pragma unroll
      for (int jp = 0; jp < JN; ++jp) {
        float p[RN][4];
#pragma unroll
        for (int rn = 0; rn < RN; ++rn) {
          p[rn][0] = p[rn][1] = p[rn][2] = p[rn][3] = 0.f;
          mma(p[rn], b[2 * jp][h][0], b[2 * jp + 1][h][0], b[2 * jp][h][1], b[2 * jp + 1][h][1], x[rn].x, x[rn].y);
        }
        // tile pair J = jp0 + jp: word 2h + J of uint4 gq / 2 holds the 16-block h scales of columns 2J * 8 + gq and
        // (2J + 1) * 8 + gq as bytes c and c + 2 (packPart's ((t * 2 + h) * 4 + j) * 2 + c, t = gq / 2)
        const float2 s = e4m3gap(comp(sv, 2 * h + jp0 + jp), c);
#pragma unroll
        for (int rn = 0; rn < RN; ++rn) {
          float(&a)[4] = acc[m][rn][jp];
          fma2(a[0], a[1], p[rn][0], p[rn][1], s.x);
          fma2(a[2], a[3], p[rn][2], p[rn][3], s.y);
        }
      }
    }
  }
}

template <int N>
struct Rows {
  static constexpr int value = N;
};

template <int EPI>
__device__ __forceinline__ float epi_value(float a, float u, float limit) {
  if constexpr (EPI == 1) return relu2(a);
  else if constexpr (EPI == 2) return swiglu(a, u, limit);
  else return a;
}

template <int M, int EPI, int WARPS, int JN, int ST, int U>
__device__ __forceinline__ void decode_body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                            const uint4* __restrict__ W, const float* __restrict__ scale, int KG,
                                            int NB, const int* __restrict__ items, const int* __restrict__ counts,
                                            const int* __restrict__ members, void* __restrict__ out, int N,
                                            float limit, int skip) {
  static_assert((ST & (ST - 1)) == 0 && ST >= 2 * U, "a power of two ring, U groups an iteration (KG % U == 0)");
  using S = Slot<M, JN>;
  constexpr int SW = M * BLOCK4, SLOT = S::ALL, PARTS = 2 / JN;  // PARTS warps a 32-column block
  extern __shared__ uint4 ring_all[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gq = lane >> 2, t = lane & 3;
  uint4* ring = ring_all + warp * (ST * SLOT);
  const int units = __ldg(counts) * NB * PARTS, stride = gridDim.x * WARPS;
  // The producer runs ST - U stages ahead on the compute's own sequence: units, their 16-row tiles, k32 groups.
  int pu = blockIdx.x * WARPS + warp, pg = 0, pr0 = 0, pcnt = 0, pfirst = 0, pjh = 0;
  const uint4* pw = W;
  const __nv_bfloat16* px[2] = {X, X};
  bool pv[2] = {false, false};
  auto ptile = [&]() {  // the row tile at pr0: inputs of rows pr0 + gq and pr0 + gq + 8
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = pr0 + gq + 8 * i;
      pv[i] = r < pcnt;
      const int p = pv[i] ? __ldg(members + pfirst + r) : 0;
      px[i] = X + (size_t)(slots ? p / slots : p) * x_stride + 4 * t;
    }
  };
  auto pfind = [&]() {
    for (; pu < units; pu += stride) {
      const int bu = pu / PARTS, it = bu / NB, cb = bu - it * NB;
      const int e = __ldg(items + 3 * it), cnt = __ldg(items + 3 * it + 2);
      if (e == skip || cnt <= 0) continue;
      pcnt = cnt;
      pfirst = __ldg(items + 3 * it + 1);
      pjh = pu - bu * PARTS;
      pw = W + ((size_t)e * NB + cb) * (size_t)KG * SW;
      pr0 = 0;
      pg = 0;
      ptile();
      return;
    }
  };
  auto produce = [&](int s) {
    if (pu < units) {
      const uint4* b = pw + (size_t)pg * SW;
      uint4* d = ring + s * SLOT;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        if constexpr (JN == 2) cp16(d + m * S::WM + lane, b + m * BLOCK4 + lane);
        else cp8(reinterpret_cast<uint2*>(d + m * S::WM) + lane, reinterpret_cast<const uint2*>(b + m * BLOCK4 + lane) + pjh);
        if (lane < 4) cp16(d + m * S::WM + S::WM - 4 + lane, b + m * BLOCK4 + 32 + lane);
      }
      uint2* xd = reinterpret_cast<uint2*>(d + S::W);
#pragma unroll
      for (int i = 0; i < 2; ++i)
        if (pv[i]) {
          cp8(xd + (2 * i) * 32 + lane, px[i] + pg * 32);
          cp8(xd + (2 * i + 1) * 32 + lane, px[i] + pg * 32 + 16);
        }
      if (++pg == KG) {
        pg = 0;
        pr0 += 16;
        if (pr0 < pcnt) ptile();
        else {
          pu += stride;
          pfind();
        }
      }
    }
    cp_commit();
  };
  pfind();
#pragma unroll
  for (int s = 0; s < ST - U; ++s) produce(s);
  int ci = 0;
  for (int unit = blockIdx.x * WARPS + warp; unit < units; unit += stride) {
    const int bu = unit / PARTS, it = bu / NB, cb = bu - it * NB, jp0 = (unit - bu * PARTS) * JN;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip || cnt <= 0) continue;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      float acc[M][2][JN][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int rn = 0; rn < 2; ++rn)
#pragma unroll
          for (int jp = 0; jp < JN; ++jp) acc[m][rn][jp][0] = acc[m][rn][jp][1] = acc[m][rn][jp][2] = acc[m][rn][jp][3] = 0.f;
      // a second half of 8 rows (warp-uniform), decided outside the k loop so its groups share one block
      auto kloop = [&](auto rn) {
        for (int g = 0; g < KG; g += U) {
          cp_wait<ST - 2 * U>();
          __syncwarp();
#pragma unroll
          for (int u = 0; u < U; ++u) produce((ci + ST - U + u) & (ST - 1));
#pragma unroll
          for (int u = 0; u < U; ++u) stage<M, JN, decltype(rn)::value>(acc, ring + ((ci + u) & (ST - 1)) * SLOT, lane, gq, jp0);
          ci += U;
        }
      };
      if (cnt - r0 > 8) kloop(Rows<2>{});
      else kloop(Rows<1>{});
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float gs = __ldg(scale + e * M + m);
#pragma unroll
        for (int rn = 0; rn < 2; ++rn)
#pragma unroll
          for (int jp = 0; jp < JN; ++jp)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[m][rn][jp][q] *= gs;
      }
#pragma unroll
      for (int rn = 0; rn < 2; ++rn)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int row = r0 + rn * 8 + 2 * t + r;
          if (row >= cnt) continue;
          const size_t base = (size_t)__ldg(members + first + row) * N + cb * COLS + gq;
#pragma unroll
          for (int jp = 0; jp < JN; ++jp)
#pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
              const size_t at = base + (2 * (jp0 + jp) + hi) * 8;
              const float v = acc[0][rn][jp][2 * hi + r];
              if constexpr (EPI == 0) {
                reinterpret_cast<float*>(out)[at] = v;
              } else {
                const float o = epi_value<EPI>(v, acc[M - 1][rn][jp][2 * hi + r], limit);
                reinterpret_cast<__nv_bfloat16*>(out)[at] = __float2bfloat16_rn(o);
              }
            }
        }
    }
  }
  cp_wait<0>();
}

// Split decode rows for calls of few blocks: the S warps of a CTA share each (unit, 8-row half) of an item. Warp w
// streams k32 groups w, w + S, ... through its own ring and puts each group's products (the k16 mma from zero, both
// halves h) and its column scales in shared memory; then each thread runs the decode form's fp32 chain over its share
// of the half's outputs: fmaf by its column's scale, h 0 before h 1, groups in order, the global scale last, the same
// epilogue. The chain is the decode form's, so its bits are too; only the products, which no order touches, are spread
// over the warps. An item's rows run as two halves of 8 (its rows 8 .. 15 a unit of their own), so a stage holds 8
// rows' inputs and a group's products are 8 rows' (rows read their own inputs only: the same bits either way).
template <int M, int S>
struct Split {
  static constexpr int WM = 36, W = M * WM, SLOT = W + 32;  // a ring stage (uint4): codes and scales, 8 rows' inputs
  static constexpr int PG = 2 * M * 2 * 2;                  // float2 a lane a group: [h][m][jp][qp]
  static constexpr int SG = 2 * M * 2 * 16;                 // floats a group of scales: [h][m][jp][qp][gq]
};

template <int M, int S, int ST>
constexpr int split_smem_bytes() {
  using SP = Split<M, S>;
  return S * ST * SP::SLOT * 16 + 2 * S * SP::PG * 32 * 8 + 2 * S * SP::SG * 4;
}

// One k32 group's products and scales of an 8-row half into this round's slot.
template <int M, int S>
__device__ __forceinline__ void split_products(float2* __restrict__ P, float* __restrict__ SC, const uint4* st, int lane,
                                               int gq, int t) {
  using SP = Split<M, S>;
  const uint2* xs = reinterpret_cast<const uint2*>(st + SP::W);
  const int c = gq & 1;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const uint4* blk = st + m * SP::WM;
    const uint4 wv = blk[lane];
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    const uint4 sv = blk[SP::WM - 4 + (gq >> 1)];
    uint32_t b[4][2][2];
#pragma unroll
    for (int j = 0; j < 4; ++j) fp4quad(words[j], b[j]);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint2 x = xs[h * 32 + lane];
#pragma unroll
      for (int jp = 0; jp < 2; ++jp) {
        float p[4] = {0.f, 0.f, 0.f, 0.f};
        mma(p, b[2 * jp][h][0], b[2 * jp + 1][h][0], b[2 * jp][h][1], b[2 * jp + 1][h][1], x.x, x.y);
        float2* d = P + (((h * M + m) * 2 + jp) * 2) * 32 + lane;
        d[0] = make_float2(p[0], p[1]);
        d[32] = make_float2(p[2], p[3]);
        if (t == 0) {
          const float2 s = e4m3gap(comp(sv, 2 * h + jp), c);
          float* sd = SC + ((h * M + m) * 2 + jp) * 16 + gq;
          sd[0] = s.x;
          sd[8] = s.y;
        }
      }
    }
  }
}

template <int M, int EPI, int S, int ST>
__device__ __forceinline__ void split_body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                           const uint4* __restrict__ W, const float* __restrict__ scale, int KG,
                                           int NB, const int* __restrict__ items, const int* __restrict__ counts,
                                           const int* __restrict__ members, void* __restrict__ out, int N, float limit,
                                           int skip) {
  using SP = Split<M, S>;
  constexpr int SW = M * BLOCK4, SLOT = SP::SLOT, PG = SP::PG, SG = SP::SG;
  static_assert((ST & (ST - 1)) == 0 && ST >= 2 && (S == 4 || S == 8), "a power of two ring, 4 or 8 warps");
  extern __shared__ uint4 ring_all[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gq = lane >> 2, t = lane & 3;
  uint4* ring = ring_all + warp * (ST * SLOT);
  float2* Pall = reinterpret_cast<float2*>(ring_all + S * ST * SLOT);  // [2 buf][S q][PG][32]
  float* Sall = reinterpret_cast<float*>(Pall + 2 * S * PG * 32);      // [2 buf][S q][SG]
  // units: (item, half, block), the halves of an item apart so its blocks of rows 0 .. 7 run first
  const int units = __ldg(counts) * 2 * NB, stride = gridDim.x;
  // The producer runs ST - 1 stages ahead on this warp's sequence: units, then k32 groups w, w + S, ...
  int pu = blockIdx.x, pg = warp;
  const uint4* pw = W;
  const __nv_bfloat16* px = X;
  bool pv = false;
  auto pfind = [&]() {
    for (; pu < units; pu += stride) {
      const int it = pu / (2 * NB), rem = pu - it * 2 * NB, half = rem >= NB, cb = rem - half * NB;
      const int e = __ldg(items + 3 * it), cnt = __ldg(items + 3 * it + 2) - 8 * half;
      if (e == skip || cnt <= 0) continue;
      pw = W + ((size_t)e * NB + cb) * (size_t)KG * SW;
      pg = warp;
      pv = gq < cnt;
      const int p = pv ? __ldg(members + __ldg(items + 3 * it + 1) + 8 * half + gq) : 0;
      px = X + (size_t)(slots ? p / slots : p) * x_stride + 4 * t;
      return;
    }
  };
  auto produce = [&](int s) {
    if (pu < units) {
      const uint4* b = pw + (size_t)pg * SW;
      uint4* d = ring + s * SLOT;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        cp16(d + m * SP::WM + lane, b + m * BLOCK4 + lane);
        if (lane < 4) cp16(d + m * SP::WM + SP::WM - 4 + lane, b + m * BLOCK4 + 32 + lane);
      }
      if (pv) {
        uint2* xd = reinterpret_cast<uint2*>(d + SP::W);
        cp8(xd + lane, px + pg * 32);
        cp8(xd + 32 + lane, px + pg * 32 + 16);
      }
      if ((pg += S) >= KG) {
        pu += stride;
        pfind();
      }
    }
    cp_commit();
  };
  pfind();
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) produce(s);
  // this thread's outputs: S 4, tile pair jp and column half qp (both rows of a lane's pair); S 8, one row r of them
  const int own = S == 4 ? 2 * warp : warp, jp = own >> 2, qp = (own >> 1) & 1, r1 = own & 1;
  int ci = 0, buf = 0;
  for (int unit = blockIdx.x; unit < units; unit += stride) {
    const int it = unit / (2 * NB), rem = unit - it * 2 * NB, half = rem >= NB, cb = rem - half * NB;
    const int e = __ldg(items + 3 * it), cnt = __ldg(items + 3 * it + 2) - 8 * half;
    if (e == skip || cnt <= 0) continue;
    const int first = __ldg(items + 3 * it + 1) + 8 * half;
    float2 acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = make_float2(0.f, 0.f);
    for (int g0 = 0; g0 < KG; g0 += S) {
      if (g0 + warp < KG) {
        cp_wait<ST - 2>();
        __syncwarp();
        produce((ci + ST - 1) & (ST - 1));
        split_products<M, S>(Pall + (buf * S + warp) * PG * 32, Sall + (buf * S + warp) * SG,
                             ring + (ci & (ST - 1)) * SLOT, lane, gq, t);
        ++ci;
      }
      __syncthreads();
      // every product and scale of the round first (a slot past the last group reads stale values, never used)
      const int n = min(S, KG - g0);
      float2 pv2[S][2][M];
      float sv[S][2][M];
#pragma unroll
      for (int q = 0; q < S; ++q)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int m = 0; m < M; ++m) {
            const float2* pp = Pall + (buf * S + q) * PG * 32 + (((h * M + m) * 2 + jp) * 2 + qp) * 32 + lane;
            sv[q][h][m] = Sall[(buf * S + q) * SG + ((h * M + m) * 2 + jp) * 16 + qp * 8 + gq];
            if constexpr (S == 4) pv2[q][h][m] = *pp;
            else pv2[q][h][m].x = reinterpret_cast<const float*>(pp)[r1];
          }
#pragma unroll
      for (int q = 0; q < S; ++q)
        if (q < n)
#pragma unroll
          for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int m = 0; m < M; ++m) {
              if constexpr (S == 4) fma2(acc[m].x, acc[m].y, pv2[q][h][m].x, pv2[q][h][m].y, sv[q][h][m]);
              else acc[m].x = fmaf(pv2[q][h][m].x, sv[q][h][m], acc[m].x);
            }
      buf ^= 1;
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float gs = __ldg(scale + e * M + m);
      acc[m].x *= gs, acc[m].y *= gs;
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      if (S == 8 && r > 0) break;
      const int row = 2 * t + (S == 4 ? r : r1);
      if (row >= cnt) continue;
      const size_t at = (size_t)__ldg(members + first + row) * N + cb * COLS + (2 * jp + qp) * 8 + gq;
      const float v = r ? acc[0].y : acc[0].x;
      if constexpr (EPI == 0) {
        reinterpret_cast<float*>(out)[at] = v;
      } else {
        const float u = r ? acc[M - 1].y : acc[M - 1].x;
        reinterpret_cast<__nv_bfloat16*>(out)[at] = __float2bfloat16_rn(epi_value<EPI>(v, u, limit));
      }
    }
  }
  cp_wait<0>();
}

}  // namespace tf_nvfp4_sm103

// The sm_103 decode entries (4 warps, a ring of 4 stages each): SwiGLU gate-up, fp32 and bf16 down, relu^2 up, each
// with a warp a 32-column block and (_half) a warp a half block, for calls of few blocks (a shared expert's rows).
#define TF_NVFP4_DECODE(NAME, M, EPI, ST, U)                                                                              \
  extern "C" __global__ void __launch_bounds__(128) NAME(                                                              \
      const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,                     \
      const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items, const int* __restrict__ counts, \
      const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip) {                       \
    tf_nvfp4_sm103::decode_body<M, EPI, 4, 2, ST, U>(X, x_stride, slots, W, scale, KG, NB, items, counts, members,   \
                                                     out, N, limit, skip);                                            \
  }
TF_NVFP4_DECODE(tf_nvfp4_decode_swiglu, 2, 2, 4, 1)
TF_NVFP4_DECODE(tf_nvfp4_decode_down_f32, 1, 0, 4, 1)
TF_NVFP4_DECODE(tf_nvfp4_decode_down_bf16, 1, 3, 4, 1)
TF_NVFP4_DECODE(tf_nvfp4_decode_relu2, 1, 1, 4, 1)
TF_NVFP4_DECODE(tf_nvfp4_decode_swiglu_deep, 2, 2, 16, 4)
TF_NVFP4_DECODE(tf_nvfp4_decode_down_f32_deep, 1, 0, 16, 4)
TF_NVFP4_DECODE(tf_nvfp4_decode_down_bf16_deep, 1, 3, 16, 4)
TF_NVFP4_DECODE(tf_nvfp4_decode_relu2_deep, 1, 1, 16, 4)

// The split decode entries (4 warps sharing each 8-row half of an item's 32-column block, a ring of 4 stages each):
// SwiGLU gate-up, fp32 and bf16 down, relu^2 up, for calls of few blocks (a shared expert's rows), the decode bits.
#define TF_NVFP4_SPLIT(NAME, M, EPI)                                                                                  \
  extern "C" __global__ void __launch_bounds__(128) NAME(                                                              \
      const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,                     \
      const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items, const int* __restrict__ counts, \
      const int* __restrict__ members, void* __restrict__ out, int N, float limit, int skip) {                       \
    tf_nvfp4_sm103::split_body<M, EPI, 4, 4>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, out, N,  \
                                             limit, skip);                                                           \
  }
TF_NVFP4_SPLIT(tf_nvfp4_split_swiglu, 2, 2)
TF_NVFP4_SPLIT(tf_nvfp4_split_down_f32, 1, 0)
TF_NVFP4_SPLIT(tf_nvfp4_split_down_bf16, 1, 3)
TF_NVFP4_SPLIT(tf_nvfp4_split_relu2, 1, 1)
