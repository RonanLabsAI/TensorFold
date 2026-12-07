// BF16-activation projections over raw BF16, MLX4/8, FP8 and NVFP4 checkpoint layouts.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include "common/glue_math.cuh"
#define TF_INLINE __device__ __forceinline__
#define TF_DATA
#define TF_INDEX unsigned long long
#define TF_FROM_BITS __uint_as_float
#define TF_TO_BITS __float_as_uint
#define TF_LDEXP ldexpf
#define TF_FMA __fmaf_rn
#define TF_HALF(bits) __half2float(__ushort_as_half(bits))
#include "../metal/core/weight_only.h"

template<int CONTROL>
__device__ __forceinline__ void tf_wo_run(const unsigned short* x, const unsigned char* w,
    const unsigned char* s, const unsigned char* b, unsigned short* out, TfWeightOnly p, int repetition) {
    const int row = blockIdx.y, lane = threadIdx.x & 31;
    const int col = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (col >= p.n || row >= p.rows) return;
    float total = 0.0f;
    for (int first = 0; first < p.k; first += p.group) {
        float partial = tf_wo_partial(x, w, s, b, p, row, col, first, lane, CONTROL);
        for (int offset = 16; offset; offset >>= 1) {
            partial += __shfl_xor_sync(0xffffffffu, partial, offset);
            if (CONTROL == 4) partial = tf_wo_bf(tf_wo_round(partial));
        }
        total += partial;
        if (CONTROL == 4) total = tf_wo_bf(tf_wo_round(total));
    }
    if (CONTROL == 1 && isnan(total)) total = 0.0f;
    if (CONTROL == 2) total += float(repetition);
    if (lane == 0) out[(TF_INDEX)row * p.n + col] = tf_wo_round(total);
}
#define TF_WO_KERNEL(NAME, CONTROL) \
extern "C" __global__ void __launch_bounds__(128) NAME(const unsigned short* x, const unsigned char* w, \
const unsigned char* s, const unsigned char* b, unsigned short* out, TfWeightOnly p, int repetition) { \
    tf_wo_run<CONTROL>(x, w, s, b, out, p, repetition); \
}
TF_WO_KERNEL(tf_qwen4_projection, 0)
TF_WO_KERNEL(tf_qwen4_projection_bad_nan, 1)
TF_WO_KERNEL(tf_qwen4_projection_bad_repeat, 2)
TF_WO_KERNEL(tf_qwen4_projection_bad_tail, 3)
TF_WO_KERNEL(tf_qwen4_projection_bad_sums, 4)

// Fast vectorized BF16 GEMV for 1..7 rows (4 warps/block, 1 output col/warp, 8 BF16s/uint4 load).
// Supports arbitrary output row stride `out_ld` to write directly into packed buffers without pack_cols.
template<int R>
__device__ __forceinline__ void qwen4_bf16_gemv_body(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int n, int k, int out_ld) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 4 + warp;
    if (col >= n) return;
    const int k8 = k >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(w + (size_t)col * k);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        const uint4 ww = __ldg(wv + i);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&ww);
        const float2 wf0 = __bfloat1622float2(w2[0]);
        const float2 wf1 = __bfloat1622float2(w2[1]);
        const float2 wf2 = __bfloat1622float2(w2[2]);
        const float2 wf3 = __bfloat1622float2(w2[3]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint4 xx = __ldg(reinterpret_cast<const uint4*>(x + (size_t)r * k) + i);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xx);
            const float2 xf0 = __bfloat1622float2(x2[0]);
            const float2 xf1 = __bfloat1622float2(x2[1]);
            const float2 xf2 = __bfloat1622float2(x2[2]);
            const float2 xf3 = __bfloat1622float2(x2[3]);
            acc[r] = __fmaf_rn(xf0.x, wf0.x, acc[r]);
            acc[r] = __fmaf_rn(xf0.y, wf0.y, acc[r]);
            acc[r] = __fmaf_rn(xf1.x, wf1.x, acc[r]);
            acc[r] = __fmaf_rn(xf1.y, wf1.y, acc[r]);
            acc[r] = __fmaf_rn(xf2.x, wf2.x, acc[r]);
            acc[r] = __fmaf_rn(xf2.y, wf2.y, acc[r]);
            acc[r] = __fmaf_rn(xf3.x, wf3.x, acc[r]);
            acc[r] = __fmaf_rn(xf3.y, wf3.y, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) out[(size_t)r * out_ld + col] = __float2bfloat16_rn(s);
    }
}

#define QWEN4_BF16_GEMV(NAME, R) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, \
    __nv_bfloat16* __restrict__ out, int n, int k, int out_ld) { qwen4_bf16_gemv_body<R>(x, w, out, n, k, out_ld); }
QWEN4_BF16_GEMV(tf_qwen4_bf16_gemv_r1, 1)
QWEN4_BF16_GEMV(tf_qwen4_bf16_gemv_r2, 2)
QWEN4_BF16_GEMV(tf_qwen4_bf16_gemv_r3, 3)
QWEN4_BF16_GEMV(tf_qwen4_bf16_gemv_r4, 4)
QWEN4_BF16_GEMV(tf_qwen4_bf16_gemv_r5, 5)
QWEN4_BF16_GEMV(tf_qwen4_bf16_gemv_r6, 6)
QWEN4_BF16_GEMV(tf_qwen4_bf16_gemv_r7, 7)

// Cooperative 256-thread (8-warp) BF16 GEMV for small N (e.g. hc_down/up/inject n=4, shared_router n=1, gdn b/a n=32, router n=256).
// Launches grid=(n, rows), block=256: fills SMs across (col, row) and cuts serial K-loop 8x vs single-warp GEMV.
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_bf16_gemv_small(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out, int n, int k, int out_ld) {
    const int col = blockIdx.x;
    const int r = blockIdx.y;
    if (col >= n) return;
    const int k8 = k >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)r * k);
    const uint4* wv = reinterpret_cast<const uint4*>(w + (size_t)col * k);
    float acc = 0.0f;
    for (int i = threadIdx.x; i < k8; i += 256) {
        const uint4 xx = __ldg(xv + i);
        const uint4 ww = __ldg(wv + i);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xx);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&ww);
        const float2 xf0 = __bfloat1622float2(x2[0]), wf0 = __bfloat1622float2(w2[0]);
        const float2 xf1 = __bfloat1622float2(x2[1]), wf1 = __bfloat1622float2(w2[1]);
        const float2 xf2 = __bfloat1622float2(x2[2]), wf2 = __bfloat1622float2(w2[2]);
        const float2 xf3 = __bfloat1622float2(x2[3]), wf3 = __bfloat1622float2(w2[3]);
        acc = __fmaf_rn(xf0.x, wf0.x, acc);
        acc = __fmaf_rn(xf0.y, wf0.y, acc);
        acc = __fmaf_rn(xf1.x, wf1.x, acc);
        acc = __fmaf_rn(xf1.y, wf1.y, acc);
        acc = __fmaf_rn(xf2.x, wf2.x, acc);
        acc = __fmaf_rn(xf2.y, wf2.y, acc);
        acc = __fmaf_rn(xf3.x, wf3.x, acc);
        acc = __fmaf_rn(xf3.y, wf3.y, acc);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    __shared__ float ws[8];
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float s = lane < 8 ? ws[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) out[(size_t)r * out_ld + col] = __float2bfloat16_rn(s);
    }
}

// Fused shared-expert gate + up + SwiGLU for small rows (reads x once, eliminates 2 extra launches & 2 intermediates).
// Grid: (n, rows), Block: 256. Bit-exact with gate -> up -> qwen4_dense_act.
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_dense_gate_up_swiglu(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wg,
    const __nv_bfloat16* __restrict__ wu,
    unsigned short* __restrict__ out, int n, int k) {
    const int col = blockIdx.x;
    const int r = blockIdx.y;
    if (col >= n) return;
    const int k8 = k >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)r * k);
    const uint4* wgv = reinterpret_cast<const uint4*>(wg + (size_t)col * k);
    const uint4* wuv = reinterpret_cast<const uint4*>(wu + (size_t)col * k);
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int i = threadIdx.x; i < k8; i += 256) {
        const uint4 xx = __ldg(xv + i);
        const uint4 gg = __ldg(wgv + i);
        const uint4 uu = __ldg(wuv + i);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xx);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gg);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uu);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 xf = __bfloat1622float2(x2[p]);
            const float2 gf = __bfloat1622float2(g2[p]);
            const float2 uf = __bfloat1622float2(u2[p]);
            acc_g = __fmaf_rn(xf.x, gf.x, acc_g);
            acc_g = __fmaf_rn(xf.y, gf.y, acc_g);
            acc_u = __fmaf_rn(xf.x, uf.x, acc_u);
            acc_u = __fmaf_rn(xf.y, uf.y, acc_u);
        }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_xor_sync(0xffffffffu, acc_g, off);
        acc_u += __shfl_xor_sync(0xffffffffu, acc_u, off);
    }
    __shared__ float sg[8], su[8];
    if (lane == 0) {
        sg[warp] = acc_g;
        su[warp] = acc_u;
    }
    __syncthreads();
    if (warp == 0) {
        float vg = lane < 8 ? sg[lane] : 0.0f;
        float vu = lane < 8 ? su[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            vg += __shfl_xor_sync(0xffffffffu, vg, off);
            vu += __shfl_xor_sync(0xffffffffu, vu, off);
        }
        if (lane == 0) {
            const float gb = __bfloat162float(__float2bfloat16_rn(vg));
            const float ub = __bfloat162float(__float2bfloat16_rn(vu));
            const float e = tf_glue::tf_exp(-fabsf(gb));
            const float silu = __fdiv_rn(gb < 0 ? __fmul_rn(gb, e) : gb, __fadd_rn(1.0f, e));
            const float silu_b = __bfloat162float(__float2bfloat16_rn(silu));
            out[(size_t)r * n + col] = __bfloat16_as_ushort(__float2bfloat16_rn(silu_b * ub));
        }
    }
}

// Fused small-N BF16 GEMV + HC low-rank activation (bf16(silu(bf16(y / streams)))).
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_bf16_gemv_small_hc(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    unsigned short* __restrict__ out, int n, int k, int streams) {
    const int col = blockIdx.x;
    const int r = blockIdx.y;
    if (col >= n) return;
    const int k8 = k >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t)r * k);
    const uint4* wv = reinterpret_cast<const uint4*>(w + (size_t)col * k);
    float acc = 0.0f;
    for (int i = threadIdx.x; i < k8; i += 256) {
        const uint4 xx = __ldg(xv + i);
        const uint4 ww = __ldg(wv + i);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xx);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&ww);
        const float2 xf0 = __bfloat1622float2(x2[0]), wf0 = __bfloat1622float2(w2[0]);
        const float2 xf1 = __bfloat1622float2(x2[1]), wf1 = __bfloat1622float2(w2[1]);
        const float2 xf2 = __bfloat1622float2(x2[2]), wf2 = __bfloat1622float2(w2[2]);
        const float2 xf3 = __bfloat1622float2(x2[3]), wf3 = __bfloat1622float2(w2[3]);
        acc = __fmaf_rn(xf0.x, wf0.x, acc);
        acc = __fmaf_rn(xf0.y, wf0.y, acc);
        acc = __fmaf_rn(xf1.x, wf1.x, acc);
        acc = __fmaf_rn(xf1.y, wf1.y, acc);
        acc = __fmaf_rn(xf2.x, wf2.x, acc);
        acc = __fmaf_rn(xf2.y, wf2.y, acc);
        acc = __fmaf_rn(xf3.x, wf3.x, acc);
        acc = __fmaf_rn(xf3.y, wf3.y, acc);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    __shared__ float ws[8];
    if (lane == 0) ws[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float s = lane < 8 ? ws[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if (lane == 0) {
            const unsigned short raw_bits = __bfloat16_as_ushort(__float2bfloat16_rn(s));
            const float divided = tf_wo_bf(tf_wo_round(tf_wo_bf(raw_bits) / float(streams)));
            const float e = tf_glue::tf_exp(-fabsf(divided));
            const float act = __fdiv_rn(divided < 0 ? __fmul_rn(divided, e) : divided, __fadd_rn(1.0f, e));
            out[(size_t)r * n + col] = tf_wo_round(act);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_qwen4_pack_cols(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    int rows, int src_w, int dst_w, int col0) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (((src_w | dst_w | col0) & 7) == 0) {
        const int total = rows * (src_w >> 3);
        if (idx >= total) return;
        const int r = idx / (src_w >> 3);
        const int c = idx - r * (src_w >> 3);
        reinterpret_cast<uint4*>(dst + (size_t)r * dst_w + col0)[c] =
            reinterpret_cast<const uint4*>(src + (size_t)r * src_w)[c];
    } else {
        const int total = rows * src_w;
        if (idx >= total) return;
        const int r = idx / src_w;
        const int c = idx - r * src_w;
        dst[(size_t)r * dst_w + col0 + c] = src[(size_t)r * src_w + c];
    }
}

// Single-launch vectorized conv state save (replaces 3*rows cuMemcpyDtoDAsync calls).
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_save_conv(
    unsigned long long dst_base, unsigned long long dst_stride_bytes,
    unsigned long long proj_base, unsigned long long proj_stride_bytes,
    unsigned long long prior_base, int width_bytes, int rows) {
    const int width16 = width_bytes >> 4;
    const int total = rows * 3 * width16;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int c = idx % width16;
    const int rt = idx / width16;
    const int tap = rt % 3;
    const int r = rt / 3;
    const int at = r + tap + 1;
    const uint4* src = (at < 3)
        ? reinterpret_cast<const uint4*>(prior_base + (size_t)at * width_bytes)
        : reinterpret_cast<const uint4*>(proj_base + (size_t)(at - 3) * proj_stride_bytes);
    uint4* dst = reinterpret_cast<uint4*>(dst_base + (size_t)r * dst_stride_bytes + (size_t)tap * width_bytes);
    dst[c] = src[c];
}

// Batched single-step GDN recurrence (1 row/stream, up to 16 streams/launch) with float4 state I/O + fused conv save.
#include "common/reduce.cuh"
#include "common/act.cuh"

struct Qwen4GdnBatchPtrs {
    unsigned long long cs_in[16];
    unsigned long long cs_out[16];
    unsigned long long s_in[16];
    unsigned long long s_out[16];
};

extern "C" __global__ void __launch_bounds__(1024) tf_qwen4_gdn_step1_batch(
    const __nv_bfloat16* __restrict__ P_all,
    const void* __restrict__ cw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const void* __restrict__ norm_w,
    float eps,
    __nv_bfloat16* __restrict__ out_all,
    float* __restrict__ xs_all,
    int NK, int NV, int gate, int weight_flags,
    Qwen4GdnBatchPtrs ptrs) {
    constexpr int DK = 128, DV = 128, TAPS = 4;
    const int hv = blockIdx.x;
    const int seg = blockIdx.y;
    const int ratio = NV / NK;
    const int hk = hv / ratio;
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;

    const __nv_bfloat16* P = P_all + (size_t)seg * PW;
    const __nv_bfloat16* cs = reinterpret_cast<const __nv_bfloat16*>(ptrs.cs_in[seg]);
    __nv_bfloat16* cs_out = reinterpret_cast<__nv_bfloat16*>(ptrs.cs_out[seg]);
    const float* state_in = reinterpret_cast<const float*>(ptrs.s_in[seg]);
    float* state_out = reinterpret_cast<float*>(ptrs.s_out[seg]);
    __nv_bfloat16* out = out_all + (size_t)seg * NV * DV;
    float* xs = xs_all + (size_t)seg * (NV * DV / 32);

    __shared__ float qs[DK], ks[DK], vs[DV], ys[DV];
    __shared__ float gates[2], rinv;

    int c = -1;
    if (t < DK) c = hk * DK + t;
    else if (t < 2 * DK) c = NK * DK + hk * DK + (t - DK);
    else if (t < 2 * DK + DV) c = 2 * NK * DK + hv * DV + (t - 2 * DK);

    // Load 128x128 FP32 state via float4 (4x fewer memory transactions).
    float s[4][4];
    const size_t sbase = (size_t)hv * DV * DK;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 sv = *reinterpret_cast<const float4*>(state_in + sbase + (size_t)(warp * 4 + j) * DK + lane * 4);
        s[j][0] = sv.x; s[j][1] = sv.y; s[j][2] = sv.z; s[j][3] = sv.w;
    }

    if (c >= 0) {
        const __nv_bfloat16 c1 = cs[1 * C + c];
        const __nv_bfloat16 c2 = cs[2 * C + c];
        const __nv_bfloat16 p0 = P[c];
        float acc = 0.0f;
        const __nv_bfloat16 xs4[4] = { cs[c], c1, c2, p0 };
#pragma unroll
        for (int tap = 0; tap < TAPS; ++tap) {
            const float x = __bfloat162float(xs4[tap]);
            const float w = (weight_flags & 1)
                ? static_cast<const float*>(cw)[c * TAPS + tap]
                : __bfloat162float(static_cast<const __nv_bfloat16*>(cw)[c * TAPS + tap]);
            acc = acc + w * x;
        }
        // Fused conv-state save (unique owner per channel: v always, q/k when hv % ratio == 0).
        if (t >= 2 * DK || (hv % ratio) == 0) {
            cs_out[0 * C + c] = c1;
            cs_out[1 * C + c] = c2;
            cs_out[2 * C + c] = p0;
        }
        const float conv = (weight_flags & 8) ? __bfloat162float(__float2bfloat16_rn(acc)) : acc;
        const float e = expf(-fabsf(conv));
        const float silu_v = (conv < 0 ? conv * e : conv) / (1.0f + e);
        const float act = __bfloat162float(__float2bfloat16_rn(silu_v));
        if (t < DK) qs[t] = act;
        else if (t < 2 * DK) ks[t - DK] = act;
        else vs[t - 2 * DK] = act;
    }
    __syncthreads();

    if (warp < 2) {
        float* x = warp == 0 ? qs : ks;
        float v4[4], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v4[i] = x[lane * 4 + i];
            ss = ss + v4[i] * v4[i];
        }
        ss = tf_common::warp_sum(ss);
        float inv = 1.0f / sqrtf(ss + 1e-6f);
        if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 4; ++i) x[lane * 4 + i] = v4[i] * inv;
    } else if (warp == 2 && lane == 0) {
        const float b = __bfloat162float(P[C + NV * DV + hv]);
        const float a = __bfloat162float(P[C + NV * DV + NV + hv]);
        gates[0] = expf(-expf(a_log[hv]) * tf_common::softplusf_(a + dt_bias[hv]));
        const float eb = expf(-fabsf(b));
        gates[1] = __bfloat162float(__float2bfloat16_rn((b < 0 ? eb : 1.0f) / (1.0f + eb)));
    }
    __syncthreads();

    const float g = gates[0], beta = gates[1];
    float kk[4], qq[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kk[i] = ks[lane * 4 + i];
        qq[i] = qs[lane * 4 + i];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[j][i] = s[j][i] * g;
            kv = kv + s[j][i] * kk[i];
        }
        kv = tf_common::warp_sum(kv);
        const float delta = (vs[warp * 4 + j] - kv) * beta;
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = s[j][i] + kk[i] * delta;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
        o = tf_common::warp_sum(o);
        if (lane == 0) ys[warp * 4 + j] = __bfloat162float(__float2bfloat16_rn(o));
    }
    __syncthreads();
    if (warp == 0) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = ys[lane * 4 + i];
            ss = ss + y * y;
        }
        ss = tf_common::warp_sum(ss);
        if (lane == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
    }
    __syncthreads();
    if (t < DV) {
        const float weighted = __bfloat162float(__float2bfloat16_rn(ys[t] * rinv)) *
            ((weight_flags & 2) ? static_cast<const float*>(norm_w)[t] : __bfloat162float(static_cast<const __nv_bfloat16*>(norm_w)[t]));
        const float yn = (weight_flags & 4) ? weighted : __bfloat162float(__float2bfloat16_rn(weighted));
        const float z = __bfloat162float(P[C + hv * DV + t]);
        const float ez = expf(-fabsf(z));
        const float gz = gate ? ((z < 0 ? ez : 1.0f) / (1.0f + ez)) : ((z < 0 ? z * ez : z) / (1.0f + ez));
        const float o = __bfloat162float(__float2bfloat16_rn(yn * gz));
        out[hv * DV + t] = __float2bfloat16_rn(o);
        const float gs = tf_common::warp_sum(o);
        if (lane == 0) xs[hv * (DV / 32) + warp] = gs;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<float4*>(state_out + sbase + (size_t)(warp * 4 + j) * DK + lane * 4) =
            make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
    }
}

// Dynamic per-tensor BF16 -> FP8 E4M3 quantization for sm_103a tcgen05 cuBLASLt FP8xFP8 GEMMs (opt-in TF_TCGEN05_FP8=1).
// Pass 1: reduce absmax over `total` BF16 elements (multiple of 8) into a single uint32-bitcast float slot.
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_absmax_bf16(
    const __nv_bfloat16* __restrict__ x, unsigned int* __restrict__ absmax_bits, unsigned long long total) {
    const unsigned long long n8 = total >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    float m = 0.0f;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n8; i += (unsigned long long)gridDim.x * blockDim.x) {
        const uint4 v = __ldg(xv + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        const float2 f2 = __bfloat1622float2(b2[2]);
        const float2 f3 = __bfloat1622float2(b2[3]);
        m = fmaxf(m, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        m = fmaxf(m, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        m = fmaxf(m, fmaxf(fabsf(f2.x), fabsf(f2.y)));
        m = fmaxf(m, fmaxf(fabsf(f3.x), fabsf(f3.y)));
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float bm = sm[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) bm = fmaxf(bm, sm[w]);
        if (bm > 0.0f) atomicMax(absmax_bits, __float_as_uint(bm));
    }
}

// Pass 2: finalize scale = max(absmax / 448.0f, 1e-12f) and quantize BF16 -> FP8 E4M3 (8 elems/thread).
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_quant_bf16_to_fp8(
    const __nv_bfloat16* __restrict__ x, const unsigned int* __restrict__ absmax_bits,
    unsigned char* __restrict__ out_fp8, float* __restrict__ scale_out, unsigned long long total) {
    const float amax = __uint_as_float(*absmax_bits);
    const float sc = fmaxf(amax * (1.0f / 448.0f), 1.0e-12f);
    if (blockIdx.x == 0 && threadIdx.x == 0) *scale_out = sc;
    const float inv = 1.0f / sc;
    const unsigned long long n8 = total >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    uint2* ov = reinterpret_cast<uint2*>(out_fp8);
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n8; i += (unsigned long long)gridDim.x * blockDim.x) {
        const uint4 v = __ldg(xv + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        const float2 f0 = __bfloat1622float2(b2[0]);
        const float2 f1 = __bfloat1622float2(b2[1]);
        const float2 f2 = __bfloat1622float2(b2[2]);
        const float2 f3 = __bfloat1622float2(b2[3]);
        unsigned char q[8];
        q[0] = __nv_cvt_float_to_fp8(f0.x * inv, __NV_SATFINITE, __NV_E4M3);
        q[1] = __nv_cvt_float_to_fp8(f0.y * inv, __NV_SATFINITE, __NV_E4M3);
        q[2] = __nv_cvt_float_to_fp8(f1.x * inv, __NV_SATFINITE, __NV_E4M3);
        q[3] = __nv_cvt_float_to_fp8(f1.y * inv, __NV_SATFINITE, __NV_E4M3);
        q[4] = __nv_cvt_float_to_fp8(f2.x * inv, __NV_SATFINITE, __NV_E4M3);
        q[5] = __nv_cvt_float_to_fp8(f2.y * inv, __NV_SATFINITE, __NV_E4M3);
        q[6] = __nv_cvt_float_to_fp8(f3.x * inv, __NV_SATFINITE, __NV_E4M3);
        q[7] = __nv_cvt_float_to_fp8(f3.y * inv, __NV_SATFINITE, __NV_E4M3);
        ov[i] = *reinterpret_cast<const uint2*>(q);
    }
}

// ============================================================================
// 3-Stage Parallel Barrier-Free Chunk GDN (for final_only prefill, rows >= 16)
// Hosted in qwen4_projection.cu (compiled directly into qwen4_projection.fatbin).
// Bit-exact with qwen4_gdn_chain: 256 CTAs (vs 32) and ZERO barriers in recurrence!
// ============================================================================
namespace q4_gdn_chunk {
constexpr int DK = 128, DV = 128, TAPS = 4, PREP_STRIDE = 388;
static __device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
static __device__ __forceinline__ float sigm(float x) { const float e = expf(-fabsf(x)); return (x < 0 ? e : 1.0f) / (1.0f + e); }
static __device__ __forceinline__ float silu(float x) { const float e = expf(-fabsf(x)); return (x < 0 ? x * e : x) / (1.0f + e); }
static __device__ __forceinline__ float conv_ch(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const void* __restrict__ cw, int r, int c, int C, int PW, int weight_flags) {
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap;
        const float x = at < TAPS - 1 ? __bfloat162float(cs[at * C + c])
                                      : __bfloat162float(P[(size_t)(at - (TAPS - 1)) * PW + c]);
        acc = acc + ((weight_flags & 1) ? static_cast<const float*>(cw)[c * TAPS + tap]
                                        : __bfloat162float(static_cast<const __nv_bfloat16*>(cw)[c * TAPS + tap])) * x;
    }
    const float conv = (weight_flags & 8) ? bf(acc) : acc;
    return bf(silu(conv));
}
}  // namespace q4_gdn_chunk

extern "C" __global__ void __launch_bounds__(128) tf_qwen4_gdn_prep_chunk(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const void* __restrict__ cw, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, float* __restrict__ prep_out,
        int rows, int NK, int NV, int weight_flags) {
    using namespace q4_gdn_chunk;
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int hv = blockIdx.x;
    const int r = blockIdx.y;
    const int hk = hv / (NV / NK);
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    __shared__ float qs[DK], ks[DK];
    qs[t] = conv_ch(P, cs, cw, r, hk * DK + t, C, PW, weight_flags);
    ks[t] = conv_ch(P, cs, cw, r, NK * DK + hk * DK + t, C, PW, weight_flags);
    const float v_act = conv_ch(P, cs, cw, r, 2 * NK * DK + hv * DV + t, C, PW, weight_flags);
    __syncthreads();

    float* dst = prep_out + ((size_t)r * NV + hv) * PREP_STRIDE;
    dst[256 + t] = v_act;

    if (warp < 2) {
        float* x = warp == 0 ? qs : ks;
        float v4[4], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v4[i] = x[lane * 4 + i];
            ss = ss + v4[i] * v4[i];
        }
        ss = tf_common::warp_sum(ss);
        float inv = 1.0f / sqrtf(ss + 1e-6f);
        if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
        __syncwarp();
        float* out_qk = warp == 0 ? dst : (dst + 128);
        float4 packed;
        packed.x = v4[0] * inv;
        packed.y = v4[1] * inv;
        packed.z = v4[2] * inv;
        packed.w = v4[3] * inv;
        reinterpret_cast<float4*>(out_qk)[lane] = packed;
    } else if (warp == 2 && lane == 0) {
        const float b = __bfloat162float(P[(size_t)r * PW + C + NV * DV + hv]);
        const float a = __bfloat162float(P[(size_t)r * PW + C + NV * DV + NV + hv]);
        dst[384] = expf(-expf(a_log[hv]) * tf_common::softplusf_(a + dt_bias[hv]));
        dst[385] = bf(sigm(b));
    }
}

extern "C" __global__ void __launch_bounds__(128) tf_qwen4_gdn_recur_chunk(
        const float* __restrict__ prep_in, const float* __restrict__ state_in,
        float* __restrict__ ys_out, float* __restrict__ state_out,
        int rows, int NV) {
    using namespace q4_gdn_chunk;
    const int hv = blockIdx.x;
    const int dv_tile = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int dv0 = dv_tile * 16 + warp * 4;
    const size_t sbase = (size_t)hv * DV * DK;

    float s[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 sv = reinterpret_cast<const float4*>(state_in + sbase + (size_t)(dv0 + j) * DK)[lane];
        s[j][0] = sv.x; s[j][1] = sv.y; s[j][2] = sv.z; s[j][3] = sv.w;
    }

    for (int r = 0; r < rows; ++r) {
        const float* pr = prep_in + ((size_t)r * NV + hv) * PREP_STRIDE;
        const float4 q4 = __ldg(reinterpret_cast<const float4*>(pr) + lane);
        const float4 k4 = __ldg(reinterpret_cast<const float4*>(pr + 128) + lane);
        const float g = __ldg(pr + 384);
        const float beta = __ldg(pr + 385);
        const float4 v4 = __ldg(reinterpret_cast<const float4*>(pr + 256 + dv0));
        const float vv[4] = { v4.x, v4.y, v4.z, v4.w };
        const float kk[4] = { k4.x, k4.y, k4.z, k4.w };
        const float qq[4] = { q4.x, q4.y, q4.z, q4.w };

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float kv = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[j][i] = s[j][i] * g;
                kv = kv + s[j][i] * kk[i];
            }
            kv = tf_common::warp_sum(kv);
            const float delta = (vv[j] - kv) * beta;
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[j][i] = s[j][i] + kk[i] * delta;
                o = o + s[j][i] * qq[i];
            }
            o = tf_common::warp_sum(o);
            if (lane == 0) ys_out[((size_t)r * NV + hv) * DV + dv0 + j] = bf(o);
        }
    }

    if (state_out != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 sv;
            sv.x = s[j][0]; sv.y = s[j][1]; sv.z = s[j][2]; sv.w = s[j][3];
            reinterpret_cast<float4*>(state_out + sbase + (size_t)(dv0 + j) * DK)[lane] = sv;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) tf_qwen4_gdn_post_chunk(
        const __nv_bfloat16* __restrict__ P, const float* __restrict__ ys_in,
        const void* __restrict__ norm_w, float eps,
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs,
        int rows, int NK, int NV, int gate, int weight_flags) {
    using namespace q4_gdn_chunk;
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int hv = blockIdx.x;
    const int r = blockIdx.y;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    __shared__ float ys[DV];
    __shared__ float rinv;

    const float yt = ys_in[((size_t)r * NV + hv) * DV + t];
    ys[t] = yt;
    __syncthreads();

    if (warp == 0) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = ys[lane * 4 + i];
            ss = ss + y * y;
        }
        ss = tf_common::warp_sum(ss);
        if (lane == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
    }
    __syncthreads();

    const float weighted = bf(yt * rinv) * ((weight_flags & 2) ? static_cast<const float*>(norm_w)[t]
                                                               : __bfloat162float(static_cast<const __nv_bfloat16*>(norm_w)[t]));
    const float yn = (weight_flags & 4) ? weighted : bf(weighted);
    const float z = __bfloat162float(P[(size_t)r * PW + C + hv * DV + t]);
    const float o = bf(yn * (gate ? sigm(z) : silu(z)));
    out[(size_t)r * NV * DV + hv * DV + t] = __float2bfloat16_rn(o);
    const float gs = tf_common::warp_sum(o);
    if (lane == 0) xs[(size_t)r * (NV * DV / 32) + hv * (DV / 32) + warp] = gs;
}
