// Ours: grouped bf16 experts on mma-fragment blocks; a row's sums chain in input order, whatever its tile or form.

#include <cuda_bf16.h>
#include <stdint.h>

#include "experts.cuh"

namespace tf_bf16_experts {

constexpr int WV = 4;  // uint4 a lane a block

__device__ __forceinline__ uint4 ld_w(const uint4* p) { return tf_common::ld_nc(p); }

// RT row tiles of 16 pairs share each block's fragments; a unit is one item's 32-column block.
template <int EPI, int M, int RT, int WARPS>
__device__ __forceinline__ void body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                     const uint4* __restrict__ W, int KG, int NB, const int* __restrict__ items,
                                     const int* __restrict__ counts, const int* __restrict__ members,
                                     void* __restrict__ out, int N, int skip) {
  const int lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  for (int unit = blockIdx.x * WARPS + (threadIdx.x >> 5); unit < units; unit += gridDim.x * WARPS) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (M * 32 * WV) + lane;
    for (int r0 = 0; r0 < cnt; r0 += 16 * RT) {
      bool v[RT][2];
      int pr[RT][2];
      const __nv_bfloat16* x[RT][2];
#pragma unroll
      for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int i = r0 + 16 * r + gq + 8 * h;
          v[r][h] = i < cnt;
          pr[r][h] = v[r][h] ? __ldg(members + first + i) : 0;
          x[r][h] = X + (size_t)(slots ? pr[r][h] / slots : pr[r][h]) * x_stride + 4 * t;
        }
      float acc[M][RT][NTW][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
          for (int j = 0; j < NTW; ++j)
            acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
      const uint2 zero = make_uint2(0u, 0u);
      for (int g = 0; g < KG; ++g) {
        uint2 xa[RT][2], xb[RT][2];
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            xa[r][q] = v[r][0] ? __ldg(reinterpret_cast<const uint2*>(x[r][0] + 32 * g + 16 * q)) : zero;
            xb[r][q] = v[r][1] ? __ldg(reinterpret_cast<const uint2*>(x[r][1] + 32 * g + 16 * q)) : zero;
          }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          uint4 w[NTW];
#pragma unroll
          for (int j = 0; j < NTW; ++j) w[j] = ld_w(blk + ((size_t)g * M + m) * (32 * WV) + 32 * j);
#pragma unroll
          for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
              for (int j = 0; j < NTW; ++j)
                mma(acc[m][r][j], xa[r][q].x, xb[r][q].x, xa[r][q].y, xb[r][q].y, q ? w[j].z : w[j].x,
                    q ? w[j].w : w[j].y);
        }
      }
#pragma unroll
      for (int r = 0; r < RT; ++r)
        epilogue<EPI, M, RT>(acc, r, out, N, cb * COLS + 2 * t, pr[r][0], pr[r][1], v[r][0], v[r][1], 0.f);
    }
  }
}

}  // namespace tf_bf16_experts

// Decode (items of up to 16 pairs) and prompt (up to 64) entries per epilogue: the NVFP4 entries' arguments, no scales.
#define TF_BF16_EXPERTS(NAME, EPI, M, RT, WARPS)                                                                      \
  extern "C" __global__ void __launch_bounds__(WARPS * 32)                                                            \
      NAME(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W, int KG, int NB, \
           const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,            \
           void* __restrict__ out, int N, int skip) {                                                                 \
    tf_bf16_experts::body<EPI, M, RT, WARPS>(X, x_stride, slots, W, KG, NB, items, counts, members, out, N, skip);    \
  }
TF_BF16_EXPERTS(tf_bf16_experts_up, 1, 1, 1, 4)
TF_BF16_EXPERTS(tf_bf16_experts_swiglu, 2, 2, 1, 4)
TF_BF16_EXPERTS(tf_bf16_experts_swiglu_w1, 2, 2, 1, 1)
TF_BF16_EXPERTS(tf_bf16_experts_down_f32, 0, 1, 1, 4)
TF_BF16_EXPERTS(tf_bf16_experts_down_bf16, 3, 1, 1, 4)
TF_BF16_EXPERTS(tf_bf16_experts_prompt_up, 1, 1, 4, 4)
TF_BF16_EXPERTS(tf_bf16_experts_prompt_swiglu, 2, 2, 4, 4)
TF_BF16_EXPERTS(tf_bf16_experts_prompt_down_f32, 0, 1, 4, 4)
TF_BF16_EXPERTS(tf_bf16_experts_prompt_down_bf16, 3, 1, 4, 4)

// 4-warp in-CTA split-K decode form for M=2 SwiGLU (requires KG % 4 == 0): cuts per-warp K-latency 4x.
extern "C" __global__ void __launch_bounds__(128)
    tf_bf16_experts_swiglu_sk4(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,
                               int KG, int NB, const int* __restrict__ items, const int* __restrict__ counts,
                               const int* __restrict__ members, void* __restrict__ out, int N, int skip) {
  __shared__ float smem[3][32][2 * NTW * 4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gq = lane >> 2, t = lane & 3;
  const int units = __ldg(counts) * NB;
  const int kg_chunk = KG >> 2;
  const int g_start = warp * kg_chunk, g_end = g_start + kg_chunk;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / NB, cb = unit - it * NB;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const uint4* blk = W + ((size_t)e * NB + cb) * (size_t)KG * (2 * 32 * tf_bf16_experts::WV) + lane;
    for (int r0 = 0; r0 < cnt; r0 += 16) {
      bool v0 = r0 + gq < cnt, v1 = r0 + gq + 8 < cnt;
      int pr0 = v0 ? __ldg(members + first + r0 + gq) : 0;
      int pr1 = v1 ? __ldg(members + first + r0 + gq + 8) : 0;
      const __nv_bfloat16* x0 = X + (size_t)(slots ? pr0 / slots : pr0) * x_stride + 4 * t;
      const __nv_bfloat16* x1 = X + (size_t)(slots ? pr1 / slots : pr1) * x_stride + 4 * t;
      float acc[2][1][NTW][4];
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int j = 0; j < NTW; ++j)
          acc[m][0][j][0] = acc[m][0][j][1] = acc[m][0][j][2] = acc[m][0][j][3] = 0.f;
      const uint2 zero = make_uint2(0u, 0u);
      for (int g = g_start; g < g_end; ++g) {
        uint2 xa[2], xb[2];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          xa[q] = v0 ? __ldg(reinterpret_cast<const uint2*>(x0 + 32 * g + 16 * q)) : zero;
          xb[q] = v1 ? __ldg(reinterpret_cast<const uint2*>(x1 + 32 * g + 16 * q)) : zero;
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          uint4 w[NTW];
#pragma unroll
          for (int j = 0; j < NTW; ++j) w[j] = tf_bf16_experts::ld_w(blk + ((size_t)g * 2 + m) * (32 * tf_bf16_experts::WV) + 32 * j);
#pragma unroll
          for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int j = 0; j < NTW; ++j)
              mma(acc[m][0][j], xa[q].x, xb[q].x, xa[q].y, xb[q].y, q ? w[j].z : w[j].x, q ? w[j].w : w[j].y);
        }
      }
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
        epilogue<2, 2, 1>(acc, 0, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, 0.f);
      }
      __syncthreads();
    }
  }
}

// Pack gate and up [n][k] rows into interleaved [E][n/32][k/32][2][WV][32] uint4 blocks for SwiGLU.
extern "C" __global__ void tf_bf16_experts_pack_pair(const __nv_bfloat16* __restrict__ gate,
                                                     const __nv_bfloat16* __restrict__ up, long long e_stride, int ld,
                                                     int n, int k, uint4* __restrict__ dst) {
  const int e = blockIdx.y;
  const long long per = (long long)(n / 32) * (k / 32) * 32 * tf_bf16_experts::WV;
  const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= per) return;
  const int lane = (int)(q % 32), j = (int)(q / 32 % tf_bf16_experts::WV);
  const long long b = q / (32 * tf_bf16_experts::WV);
  const int kg = k / 32, g = (int)(b % kg), cb = (int)(b / kg);
  const int row = cb * 32 + 8 * j + (lane >> 2), col = g * 32 + 4 * (lane & 3);
  const long long base = (long long)e * (2 * per) + ((long long)cb * kg + g) * (2 * 32 * tf_bf16_experts::WV) +
                         j * 32 + lane;
  const __nv_bfloat16* srcs[2] = {gate + e * e_stride, up + e * e_stride};
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    uint16_t h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = col + (i & 3) + 16 * (i >> 2);
      h[i] = __bfloat16_as_ushort(srcs[m][(size_t)row * ld + c]);
    }
    uint4 o;
    o.x = h[0] | (uint32_t)h[1] << 16;
    o.y = h[2] | (uint32_t)h[3] << 16;
    o.z = h[4] | (uint32_t)h[5] << 16;
    o.w = h[6] | (uint32_t)h[7] << 16;
    dst[base + m * (32 * tf_bf16_experts::WV)] = o;
  }
}

// The repack, one thread a uint4: matrix e's [k][n] (in_out, x @ W) or [n][k] (nn.Linear) rows into its blocks.
extern "C" __global__ void tf_bf16_experts_pack(const __nv_bfloat16* __restrict__ src, long long e_stride, int ld,
                                                int n0, int k0, int in_out, int n, int k, uint4* __restrict__ dst) {
  const int e = blockIdx.y;
  const long long per = (long long)(n / 32) * (k / 32) * 32 * tf_bf16_experts::WV;
  const long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= per) return;
  const int lane = (int)(q % 32), j = (int)(q / 32 % tf_bf16_experts::WV);
  const long long b = q / (32 * tf_bf16_experts::WV);
  const int kg = k / 32, g = (int)(b % kg), cb = (int)(b / kg);
  const int row = n0 + cb * 32 + 8 * j + (lane >> 2), col = k0 + g * 32 + 4 * (lane & 3);
  const __nv_bfloat16* s = src + e * e_stride;
  uint16_t h[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c = col + (i & 3) + 16 * (i >> 2);
    const __nv_bfloat16 v = in_out ? s[(size_t)c * ld + row] : s[(size_t)row * ld + c];
    h[i] = __bfloat16_as_ushort(v);
  }
  uint4 o;
  o.x = h[0] | (uint32_t)h[1] << 16;
  o.y = h[2] | (uint32_t)h[3] << 16;
  o.z = h[4] | (uint32_t)h[5] << 16;
  o.w = h[6] | (uint32_t)h[7] << 16;
  dst[e * per + q] = o;
}
