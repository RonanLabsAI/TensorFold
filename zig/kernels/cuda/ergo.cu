// Amazon Ergo 1.1T CUDA glue kernels: FP32 RMSNorm (eps=1e-12), interleaved float64 RoPE,
// variance-preserving ErgoResidualGate, relu^2, EP-aware sigmoid top-k router, per-expert
// post_expert_norm + weighted combine, and shared expert output norm + add.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;
  v = warp_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  float total = 0.f;
  if (warp == 0) {
    total = (lane < nwarps) ? smem[lane] : 0.f;
    total = warp_sum(total);
    if (lane == 0) smem[0] = total;
  }
  __syncthreads();
  return smem[0];
}

__device__ __forceinline__ float bf_round(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float softplus_f32(float x) {
  if (x > 20.f) return x;
  if (x < -20.f) return expf(x);
  return log1pf(expf(x));
}

}  // namespace

// RMSNorm of FP32 row -> BF16 row: F.rms_norm(x.float(), w.float(), eps).to(bf16).
// Grid: (rows), Block: (256).
extern "C" __global__ void tf_ergo_rms_f32_to_bf16(const float* __restrict__ x, const float* __restrict__ w,
                                                   __nv_bfloat16* __restrict__ out, int D, float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const float* xr = x + (size_t)row * D;
  __nv_bfloat16* yr = out + (size_t)row * D;
  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float v = xr[i];
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum(ss, smem) / (float)D + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    yr[i] = __float2bfloat16_rn(xr[i] * inv * w[i]);
  }
}

// QK RMSNorm (FP32 weight, eps=1e-12), optional interleaved float64 RoPE (local layers only),
// and direct KV cache write (when kc != nullptr).
// wqkv: BF16 [rows, (H + 2*HK) * 128]; Q: [rows, H, 128]; K, V: [rows, HK, 128].
// Grid: (rows, H + 2*HK), Block: (128) (1 thread per head_dim element; head_dim == 128).
extern "C" __global__ void tf_ergo_qk_rope_cache(const __nv_bfloat16* __restrict__ wqkv,
                                                 const float* __restrict__ q_norm,
                                                 const float* __restrict__ k_norm,
                                                 const float* __restrict__ inv_freq,
                                                 const int* __restrict__ pos,
                                                 const int* __restrict__ slots,
                                                 __nv_bfloat16* __restrict__ q_out,
                                                 __nv_bfloat16* __restrict__ k_out,
                                                 __nv_bfloat16* __restrict__ v_out,
                                                 __nv_bfloat16* __restrict__ kc,
                                                 __nv_bfloat16* __restrict__ vc,
                                                 int H, int HK, int D, int rope, float eps, int64_t cache_len) {
  __shared__ float smem[32];
  __shared__ float sh_vals[128];
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;
  const int total_heads = H + 2 * HK;
  const __nv_bfloat16* src = wqkv + ((size_t)row * total_heads + head) * D;

  if (head >= H + HK) {
    // V head: copy directly to v_out and optionally vc.
    const int vh = head - H - HK;
    const __nv_bfloat16 val = src[tid];
    v_out[((size_t)row * HK + vh) * D + tid] = val;
    if (vc != nullptr) {
      const int p = pos[row];
      const int sl = slots[row];
      const int64_t dst_row = (int64_t)sl * cache_len + (p % cache_len);
      vc[(dst_row * HK + vh) * D + tid] = val;
    }
    return;
  }

  const bool is_q = head < H;
  const float* nw = is_q ? q_norm : k_norm;
  const float x = __bfloat162float(src[tid]);
  const float ss = block_sum(x * x, smem);
  const float inv = rsqrtf(ss / (float)D + eps);
  // modeling_ergo.py: ErgoRMSNorm returns .to(bf16), then apply_rotary_pos_emb casts to float
  const float normed = bf_round(x * inv * nw[tid]);

  float out_val = normed;
  if (rope != 0) {
    sh_vals[tid] = normed;
    __syncthreads();
    const int pair = tid >> 1;
    const double angle = (double)pos[row] * (double)inv_freq[pair];
    // modeling_ergo.py: cos/sin cast to bf16, then applied in float32 with interleaved rotate_half
    const float c = bf_round((float)cos(angle));
    const float s = bf_round((float)sin(angle));
    const float x0 = sh_vals[2 * pair];
    const float x1 = sh_vals[2 * pair + 1];
    out_val = (tid & 1) == 0 ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
  }

  const __nv_bfloat16 out_bf = __float2bfloat16_rn(out_val);
  if (is_q) {
    q_out[((size_t)row * H + head) * D + tid] = out_bf;
  } else {
    const int kh = head - H;
    k_out[((size_t)row * HK + kh) * D + tid] = out_bf;
    if (kc != nullptr) {
      const int p = pos[row];
      const int sl = slots[row];
      const int64_t dst_row = (int64_t)sl * cache_len + (p % cache_len);
      kc[(dst_row * HK + kh) * D + tid] = out_bf;
    }
  }
}

// Fused post-sublayer RMSNorm + ErgoResidualGate + optional next input RMSNorm -> BF16.
// sublayer_out: FP32 [rows, D]; res: FP32 [rows, D] (updated in-place).
// If next_w != nullptr: next_out = BF16(rms_norm(res, next_w, eps)).
// Grid: (rows), Block: (256).
extern "C" __global__ void tf_ergo_res_gate_rms(const float* __restrict__ sub_out,
                                                const float* __restrict__ post_w,
                                                const float* __restrict__ gate_w,
                                                float* __restrict__ res,
                                                const float* __restrict__ next_w,
                                                __nv_bfloat16* __restrict__ next_out,
                                                int D, float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const float* sr = sub_out + (size_t)row * D;
  float* rr = res + (size_t)row * D;

  float ss1 = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float v = sr[i];
    ss1 += v * v;
  }
  const float inv1 = rsqrtf(block_sum(ss1, smem) / (float)D + eps);

  float ss2 = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float normed = sr[i] * inv1 * post_w[i];
    const float w = gate_w[i];
    const float g = 1.f / (1.f + expf(-w));
    const float r = sqrtf(1.f + g) * expf(-0.5f * softplus_f32(w));
    const float updated = g * normed + r * rr[i];
    rr[i] = updated;
    ss2 += updated * updated;
  }

  if (next_w != nullptr && next_out != nullptr) {
    const float inv2 = rsqrtf(block_sum(ss2, smem) / (float)D + eps);
    __nv_bfloat16* yr = next_out + (size_t)row * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
      yr[i] = __float2bfloat16_rn(rr[i] * inv2 * next_w[i]);
    }
  }
}

// Elementwise relu(x)^2 on BF16 (matching experts.cuh).
// Grid: (blocks), Block: (256).
extern "C" __global__ void tf_ergo_relu2_bf16(__nv_bfloat16* __restrict__ x, int64_t n) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float v = __bfloat162float(x[i]);
    const float u = v < 0.f ? 0.f : v;
    x[i] = __float2bfloat16_rn(u * u);
  }
}

// Exact ErgoTopkRouter with EP remapping:
// scores = sigmoid(logits_f32); pick top-K by (scores + bias);
// w = bf16_round((scores[pick] / (sum + 1e-20)) * scale).
// If expert e is in [ep_start, ep_start + local_e), store local_id = e - ep_start; else local_e (skipped).
// Grid: (rows), Block: (256) (1 thread per expert for E=256).
extern "C" __global__ void tf_ergo_route_ep(const float* __restrict__ logits,
                                            const float* __restrict__ bias,
                                            int* __restrict__ pick_out,
                                            float* __restrict__ wts_out,
                                            int E, int K, float scale,
                                            int ep_start, int local_e) {
  __shared__ float sh_score[256];
  __shared__ float sh_biased[256];
  __shared__ int sh_sel_idx[16];
  __shared__ float sh_sel_score[16];

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid < E) {
    const float s = 1.f / (1.f + expf(-logits[(size_t)row * E + tid]));
    sh_score[tid] = s;
    sh_biased[tid] = s + bias[tid];
  }
  __syncthreads();

  if (tid == 0) {
    float sum = 0.f;
    for (int k = 0; k < K; ++k) {
      int best = 0;
      float best_v = -1e38f;
      for (int e = 0; e < E; ++e) {
        const float v = sh_biased[e];
        if (v > best_v) {
          best_v = v;
          best = e;
        }
      }
      sh_biased[best] = -1e38f;
      sh_sel_idx[k] = best;
      sh_sel_score[k] = sh_score[best];
      sum += sh_score[best];
    }
    const float denom = sum + 1e-20f;
    for (int k = 0; k < K; ++k) {
      const int e = sh_sel_idx[k];
      const int mapped = (e >= ep_start && e < ep_start + local_e) ? (e - ep_start) : local_e;
      pick_out[(size_t)row * K + k] = mapped;
      wts_out[(size_t)row * K + k] = bf_round((sh_sel_score[k] / denom) * scale);
    }
  }
}

// Per-expert post_expert_norm (RMSNorm eps=1e-12 with [local_e, D] FP32 weights, rounded to BF16)
// followed by weighted sum over K slots into FP32 moe_out [rows, D].
// expert_y: FP32 [rows * K, D] (only valid for slots where pick < local_e).
// Grid: (rows), Block: (256).
extern "C" __global__ void tf_ergo_expert_norm_combine(const float* __restrict__ expert_y,
                                                       const float* __restrict__ expert_norm_w,
                                                       const int* __restrict__ pick,
                                                       const float* __restrict__ wts,
                                                       float* __restrict__ moe_out,
                                                       int K, int D, int local_e, float eps) {
  __shared__ float smem[32];
  __shared__ float inv_k[16];
  const int row = blockIdx.x;
  float* out = moe_out + (size_t)row * D;

  // Step 1: compute RMS inv factor for each active local slot
  for (int k = 0; k < K; ++k) {
    const int le = pick[(size_t)row * K + k];
    if (le >= local_e) {
      if (threadIdx.x == 0) inv_k[k] = 0.f;
      __syncthreads();
      continue;
    }
    const float* yr = expert_y + ((size_t)row * K + k) * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
      const float v = yr[i];
      ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, smem) / (float)D + eps);
    if (threadIdx.x == 0) inv_k[k] = inv;
    __syncthreads();
  }

  // Step 2: accumulate weighted normed outputs across local slots
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
      const int le = pick[(size_t)row * K + k];
      if (le >= local_e) continue;
      const float v = expert_y[((size_t)row * K + k) * D + i];
      const float nw = expert_norm_w[(size_t)le * D + i];
      const float normed_bf = bf_round(v * inv_k[k] * nw);
      acc += normed_bf * wts[(size_t)row * K + k];
    }
    out[i] = acc;
  }
}

// Applies shared_expert_output_norm (RMSNorm eps=1e-12 -> BF16) to shared_out (FP32) and adds into moe_out (FP32).
// Grid: (rows), Block: (256).
extern "C" __global__ void tf_ergo_shared_norm_add(const float* __restrict__ shared_out,
                                                   const float* __restrict__ shared_norm_w,
                                                   float* __restrict__ moe_out,
                                                   int D, float eps) {
  __shared__ float smem[32];
  const int row = blockIdx.x;
  const float* sr = shared_out + (size_t)row * D;
  float* mr = moe_out + (size_t)row * D;

  float ss = 0.f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float v = sr[i];
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum(ss, smem) / (float)D + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float sh_bf = bf_round(sr[i] * inv * shared_norm_w[i]);
    // modeling_ergo.py: routed output rounded to bf16 + shared output rounded to bf16 -> bf16 -> float
    mr[i] = bf_round(bf_round(mr[i]) + sh_bf);
  }
}

// Copy rows from bf16 to fp32 (for single-rank or TP outputs).
extern "C" __global__ void tf_ergo_bf16_to_f32(const __nv_bfloat16* __restrict__ x, float* __restrict__ y, int64_t n) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    y[i] = __bfloat162float(x[i]);
  }
}

// Deterministic 2-rank FP32 sum after RoCE all-gather: dst[i] = gathered[i] + gathered[i + n].
extern "C" __global__ void tf_ergo_sum_ranks2_f32(const float* __restrict__ gathered, float* __restrict__ dst, int64_t n) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    dst[i] = gathered[i] + gathered[i + n];
  }
}
