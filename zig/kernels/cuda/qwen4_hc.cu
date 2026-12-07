// Shared hyper-connection activation only; the original Flash Next image remains unchanged.
#include "common/glue_math.cuh"
#include "qwen4_moe_route.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#define TF_INLINE __device__ __forceinline__
#define TF_DATA
#define TF_INDEX unsigned long long
#define TF_FROM_BITS __uint_as_float
#define TF_TO_BITS __float_as_uint
#define TF_LDEXP ldexpf
#define TF_FMA __fmaf_rn
#define TF_HALF(bits) __half2float(__ushort_as_half(bits))
#include "../metal/core/weight_only.h"
__device__ __forceinline__ float hc_sigmoid(float x) {
    const float e = tf_glue::tf_exp(-fabsf(x));
    return x < 0 ? __fdiv_rn(e, __fadd_rn(1.0f,e)) : __fdiv_rn(1.0f, __fadd_rn(1.0f,e));
}
__device__ __forceinline__ float hc_silu(float x) {
    const float e = tf_glue::tf_exp(-fabsf(x));
    return __fdiv_rn(x < 0 ? __fmul_rn(x,e) : x, __fadd_rn(1.0f,e));
}
#define TF_HC_EXP tf_glue::tf_exp
#define TF_HC_SIGMOID hc_sigmoid
#define TF_HC_SILU hc_silu
#include "../metal/core/hc_activation.h"
template<int CONTROL>
__device__ __forceinline__ void hc_run(const unsigned short* x,unsigned short* out,int rows,int cols,int streams,int injection,int repeat) {
    const unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned long long count=(unsigned long long)rows*cols;
    if(i>=count || (CONTROL==3 && i==count-1))return;
    unsigned short bits=tf_hc_activation(x[i],streams,injection);
    if(CONTROL==1 && isnan(tf_wo_bf(bits))) bits=0;
    if(CONTROL==2) bits=tf_wo_round(tf_wo_bf(bits)+float(repeat));
    out[i]=bits;
}
#define TF_HC_KERNEL(NAME,CONTROL) \
extern "C" __global__ void __launch_bounds__(256) NAME(const unsigned short* x,unsigned short* out,int rows,int cols,int streams,int injection,int repeat) {hc_run<CONTROL>(x,out,rows,cols,streams,injection,repeat);}
TF_HC_KERNEL(qwen4_hc_activation,0)
TF_HC_KERNEL(qwen4_hc_activation_bad_nan,1)
TF_HC_KERNEL(qwen4_hc_activation_bad_repeat,2)
TF_HC_KERNEL(qwen4_hc_activation_bad_tail,3)

template<int CONTROL>
__device__ __forceinline__ void hc_pointwise(const unsigned short* x,const unsigned short* branch,const unsigned short* gate,
    unsigned short* out,int rows,int hidden,int streams,int op,int round_mid,int gate_stride,int gate_dim,int repeat) {
    const unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned long long count=(unsigned long long)rows*hidden*(op==0?streams:1);
    if(i>=count || (CONTROL==3 && i==count-1))return;
    unsigned short bits;
    if(op==0) {
        const unsigned long long row=i/(hidden*streams),d=i%hidden,s=(i/hidden)%streams;
        bits=tf_hc_branch(x[i],branch[row*hidden+d],gate[row*streams+s],round_mid);
    } else {
        const unsigned long long row=i/hidden,d=i%hidden;
        const unsigned long long at=gate_dim>0?row*gate_stride+(d/gate_dim)*(2*gate_dim)+gate_dim+d%gate_dim:i;
        bits=tf_hc_output_gate(x[i],branch[at],round_mid);
    }
    if(CONTROL==1 && isnan(tf_wo_bf(bits)))bits=0;
    if(CONTROL==2)bits=tf_wo_round(tf_wo_bf(bits)+float(repeat));
    out[i]=bits;
}
#define TF_HC_POINTWISE(NAME,CONTROL) \
extern "C" __global__ void __launch_bounds__(256) NAME(const unsigned short* x,const unsigned short* branch,const unsigned short* gate,unsigned short* out,int rows,int hidden,int streams,int op,int round_mid,int gate_stride,int gate_dim,int repeat) {hc_pointwise<CONTROL>(x,branch,gate,out,rows,hidden,streams,op,round_mid,gate_stride,gate_dim,repeat);}
TF_HC_POINTWISE(qwen4_hc_pointwise,0)
TF_HC_POINTWISE(qwen4_hc_pointwise_bad_nan,1)
TF_HC_POINTWISE(qwen4_hc_pointwise_bad_repeat,2)
TF_HC_POINTWISE(qwen4_hc_pointwise_bad_tail,3)

// Dense activation preserves the BF16 SiLU node before the up product.
template<int CONTROL>
__device__ __forceinline__ void qwen4_dense_run(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) {
    const int row=blockIdx.x,col=blockIdx.y*blockDim.x+threadIdx.x;
    if(col>=width || (CONTROL==3 && col==width-1))return;
    const unsigned long long at=(unsigned long long)row*width+col;
    unsigned short bits=tf_wo_round(tf_wo_bf(tf_wo_round(hc_silu(tf_wo_bf(gate[at]))))*tf_wo_bf(up[at]));
    if(CONTROL==1 && isnan(tf_wo_bf(bits)))bits=0;
    if(CONTROL==2)bits=tf_wo_round(tf_wo_bf(bits)+float(repeat));
    out[at]=bits;
}
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_act(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) {
    qwen4_dense_run<0>(gate,up,out,width,repeat);
}
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_act_bad_nan(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) {
    qwen4_dense_run<1>(gate,up,out,width,repeat);
}
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_act_bad_repeat(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) {
    qwen4_dense_run<2>(gate,up,out,width,repeat);
}
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_act_bad_tail(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) {
    qwen4_dense_run<3>(gate,up,out,width,repeat);
}

// Fused HC RMSNorm: combines fn_hc_writeback0 + fn_hc_normalize_cols into 1 launch (reads H once, exact same reduction order, 2 barriers total).
// Grid: (rows, streams), Block: 256. Supports D multiple of 256 up to 4096 (nc <= 16).
extern "C" __global__ void __launch_bounds__(256) qwen4_hc_norm_fused(
    const __nv_bfloat16* __restrict__ H, const float* __restrict__ SCALE,
    __nv_bfloat16* __restrict__ OUT, float eps, int D, int SS) {
    const int r = blockIdx.x;
    const int stream = blockIdx.y;
    const int nc = D >> 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long base = (static_cast<long long>(r) * SS + stream) * D;
    const int scale_base = stream * D;
    __shared__ float red[16][8];
    __shared__ float rinv_s;
    float hv[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        if (c >= nc) break;
        const float v = __bfloat162float(H[base + c * 256 + threadIdx.x]);
        hv[c] = v;
        float ss = __fmul_rn(v, v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, off));
        if (lane == 0) red[c][warp] = ss;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int c = 0; c < nc; ++c) {
            float t = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) t = __fadd_rn(t, red[c][w]);
            total = __fadd_rn(total, t);
        }
        rinv_s = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, static_cast<float>(D)), eps)));
    }
    __syncthreads();
    const float rinv = rinv_s;
#pragma unroll
    for (int c = 0; c < 16; ++c) {
        if (c >= nc) break;
        const int d = c * 256 + threadIdx.x;
        OUT[base + d] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(hv[c], rinv), SCALE[scale_base + d]));
    }
}

// Single-row RMSNorm for Qwen4 MTP pre_fc_norm_embedding (width=2048) and pre_fc_norm_hidden (width=8192).
// Grid: (rows, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) qwen4_rmsnorm(
    const __nv_bfloat16* __restrict__ X, const float* __restrict__ SCALE,
    __nv_bfloat16* __restrict__ OUT, float eps, int width) {
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long base = static_cast<long long>(r) * width;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < width; d += 256) {
        const float v = __bfloat162float(X[base + d]);
        ss = __fmaf_rn(v, v, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, off));
    __shared__ float red[8];
    __shared__ float rinv_s;
    if (lane == 0) red[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total = __fadd_rn(total, red[w]);
        rinv_s = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, static_cast<float>(width)), eps)));
    }
    __syncthreads();
    const float rinv = rinv_s;
    for (int d = threadIdx.x; d < width; d += 256) {
        const float v = __bfloat162float(X[base + d]);
        OUT[base + d] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(v, rinv), SCALE[d]));
    }
}

// MTP stream combine: out[r, s, d] = bf16(branch[r, d] + h_fc[r, s, d]).
extern "C" __global__ void __launch_bounds__(256) qwen4_mtp_add_streams(
    const __nv_bfloat16* __restrict__ branch, const __nv_bfloat16* __restrict__ h_fc,
    __nv_bfloat16* __restrict__ out, int rows, int hidden, int streams) {
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long count = (unsigned long long)rows * streams * hidden;
    if (i >= count) return;
    const unsigned long long row = i / ((unsigned long long)streams * hidden);
    const unsigned long long d = i % hidden;
    out[i] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(branch[row * hidden + d]), __bfloat162float(h_fc[i])));
}

// Fused HC injection activation + residual branch writeback (eliminates separate 4-element hc_activation launch).
extern "C" __global__ void __launch_bounds__(256) qwen4_hc_writeback_fused(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ branch,
    const unsigned short* __restrict__ raw_inj, unsigned short* __restrict__ out,
    int rows, int hidden, int streams, int round_mid) {
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long count = (unsigned long long)rows * hidden * streams;
    if (i >= count) return;
    const unsigned long long row = i / ((unsigned long long)hidden * streams);
    const unsigned long long rem = i - row * ((unsigned long long)hidden * streams);
    const unsigned long long s = rem / hidden;
    const unsigned long long d = rem - s * hidden;
    const unsigned short gate = tf_hc_activation(raw_inj[row * streams + s], streams, 1);
    out[i] = tf_hc_branch(x[i], branch[row * hidden + d], gate, round_mid);
}

// GPU-resident BF16 token embedding lookup with stream broadcast.
// Grid: (rows, streams), Block: 256.
extern "C" __global__ void __launch_bounds__(256) qwen4_embed_u32(
    const unsigned int* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ out,
    int rows, int hidden, int streams) {
    const int r = blockIdx.x;
    const int s = blockIdx.y;
    if (r >= rows || s >= streams) return;
    const unsigned long long tok = (unsigned long long)tok_ids[r];
    const unsigned long long src_base = tok * (unsigned long long)hidden;
    const unsigned long long dst_base = ((unsigned long long)r * (unsigned long long)streams + (unsigned long long)s) * (unsigned long long)hidden;
    if ((hidden & 7) == 0) {
        const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(table + src_base);
        uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(out + dst_base);
        const int n4 = hidden >> 3;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) dst4[i] = src4[i];
    } else {
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) out[dst_base + i] = table[src_base + i];
    }
}

// Exact first-max BF16 greedy argmax (NaN never wins, lowest index breaks ties).
// Grid: (1, 1, 1), Block: 1024.
extern "C" __global__ void __launch_bounds__(1024) qwen4_argmax_bf16(
    const __nv_bfloat16* __restrict__ logits,
    unsigned int* __restrict__ out_tok,
    int vocab) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float best_v = -INFINITY;
    unsigned int best_i = 0u;
    bool has_any = false;
    const int n8 = vocab >> 3;
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(logits);
    for (int v4 = tid; v4 < n8; v4 += 1024) {
        const uint4 pack = src4[v4];
        const unsigned int words[4] = { pack.x, pack.y, pack.z, pack.w };
        const int base_idx = v4 << 3;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&words[k]);
            const float2 f2 = __bfloat1622float2(b2);
            const unsigned int i0 = (unsigned int)(base_idx + (k << 1));
            const unsigned int i1 = i0 + 1u;
            if (!isnan(f2.x) && (!has_any || f2.x > best_v || (f2.x == best_v && i0 < best_i))) {
                best_v = f2.x;
                best_i = i0;
                has_any = true;
            }
            if (!isnan(f2.y) && (!has_any || f2.y > best_v || (f2.y == best_v && i1 < best_i))) {
                best_v = f2.y;
                best_i = i1;
                has_any = true;
            }
        }
    }
    const int tail_start = n8 << 3;
    for (int i = tail_start + tid; i < vocab; i += 1024) {
        const float v = __bfloat162float(logits[i]);
        if (!isnan(v) && (!has_any || v > best_v || (v == best_v && (unsigned int)i < best_i))) {
            best_v = v;
            best_i = (unsigned int)i;
            has_any = true;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const unsigned int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        const int oh = __shfl_xor_sync(0xffffffffu, has_any ? 1 : 0, off);
        if (oh && (!has_any || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
            has_any = true;
        }
    }
    __shared__ float s_val[32];
    __shared__ unsigned int s_idx[32];
    __shared__ unsigned int s_has[32];
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
        s_has[warp] = has_any ? 1u : 0u;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = s_val[lane];
        unsigned int wi = s_idx[lane];
        bool wh = s_has[lane] != 0u;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const unsigned int oi = __shfl_xor_sync(0xffffffffu, wi, off);
            const int oh = __shfl_xor_sync(0xffffffffu, wh ? 1 : 0, off);
            if (oh && (!wh || ov > wv || (ov == wv && oi < wi))) {
                wv = ov;
                wi = oi;
                wh = true;
            }
        }
        if (lane == 0) out_tok[0] = wh ? wi : 0u;
    }
}

// 2-stage multi-CTA exact first-max BF16 greedy argmax (64 blocks -> 1 reduce block, ~4us vs ~28us).
extern "C" __global__ void __launch_bounds__(256) qwen4_argmax_bf16_part(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ part_val,
    unsigned int* __restrict__ part_idx,
    unsigned int* __restrict__ part_has,
    int vocab) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = bid * 256 + tid;
    const int stride = nblocks * 256;

    float best_v = -INFINITY;
    unsigned int best_i = 0u;
    bool has_any = false;

    const int n8 = vocab >> 3;
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(logits);
    for (int v4 = gid; v4 < n8; v4 += stride) {
        const uint4 pack = src4[v4];
        const unsigned int words[4] = { pack.x, pack.y, pack.z, pack.w };
        const int base_idx = v4 << 3;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&words[k]);
            const float2 f2 = __bfloat1622float2(b2);
            const unsigned int i0 = (unsigned int)(base_idx + (k << 1));
            const unsigned int i1 = i0 + 1u;
            if (!isnan(f2.x) && (!has_any || f2.x > best_v || (f2.x == best_v && i0 < best_i))) {
                best_v = f2.x;
                best_i = i0;
                has_any = true;
            }
            if (!isnan(f2.y) && (!has_any || f2.y > best_v || (f2.y == best_v && i1 < best_i))) {
                best_v = f2.y;
                best_i = i1;
                has_any = true;
            }
        }
    }
    const int tail_start = n8 << 3;
    for (int i = tail_start + gid; i < vocab; i += stride) {
        const float v = __bfloat162float(logits[i]);
        if (!isnan(v) && (!has_any || v > best_v || (v == best_v && (unsigned int)i < best_i))) {
            best_v = v;
            best_i = (unsigned int)i;
            has_any = true;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const unsigned int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        const int oh = __shfl_xor_sync(0xffffffffu, has_any ? 1 : 0, off);
        if (oh && (!has_any || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
            has_any = true;
        }
    }
    __shared__ float s_val[8];
    __shared__ unsigned int s_idx[8];
    __shared__ unsigned int s_has[8];
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
        s_has[warp] = has_any ? 1u : 0u;
    }
    __syncthreads();
    if (warp == 0 && lane < 8) {
        float wv = s_val[lane];
        unsigned int wi = s_idx[lane];
        bool wh = s_has[lane] != 0u;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffu, wv, off);
            const unsigned int oi = __shfl_xor_sync(0xffu, wi, off);
            const int oh = __shfl_xor_sync(0xffu, wh ? 1 : 0, off);
            if (oh && (!wh || ov > wv || (ov == wv && oi < wi))) {
                wv = ov;
                wi = oi;
                wh = true;
            }
        }
        if (lane == 0) {
            part_val[bid] = wv;
            part_idx[bid] = wi;
            part_has[bid] = wh ? 1u : 0u;
        }
    }
}

extern "C" __global__ void __launch_bounds__(64) qwen4_argmax_bf16_reduce(
    const float* __restrict__ part_val,
    const unsigned int* __restrict__ part_idx,
    const unsigned int* __restrict__ part_has,
    unsigned int* __restrict__ out_tok,
    int nblocks) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float best_v = -INFINITY;
    unsigned int best_i = 0u;
    bool has_any = false;
    if (tid < nblocks && part_has[tid]) {
        best_v = part_val[tid];
        best_i = part_idx[tid];
        has_any = true;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const unsigned int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        const int oh = __shfl_xor_sync(0xffffffffu, has_any ? 1 : 0, off);
        if (oh && (!has_any || ov > best_v || (ov == best_v && oi < best_i))) {
            best_v = ov;
            best_i = oi;
            has_any = true;
        }
    }
    __shared__ float s_val[2];
    __shared__ unsigned int s_idx[2];
    __shared__ unsigned int s_has[2];
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
        s_has[warp] = has_any ? 1u : 0u;
    }
    __syncthreads();
    if (tid == 0) {
        float wv = s_val[0];
        unsigned int wi = s_idx[0];
        bool wh = s_has[0] != 0u;
        if (s_has[1] && (!wh || s_val[1] > wv || (s_val[1] == wv && s_idx[1] < wi))) {
            wi = s_idx[1];
            wh = true;
        }
        out_tok[0] = wh ? wi : 0u;
    }
}
