// DeepSeek-V4.1 (zig/src/families/dsv41): the torch casts its served forward makes that torch_ops/ does not have.
// Built like torch_ops (no fast math, --fmad=false --ftz=false); raw device pointers, the caller's stream.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

// `.float()` of fp16 values (exact): the MoE gate's weights before torch's fp32 GEMM (model.py moe, prompt rows).
extern "C" __global__ void tf_ds_f16_to_f32_kernel(const __half* input, float* output, uint64_t count) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) output[i] = __half2float(input[i]);
}

// Comm.sum of two ranks' fp32 partials, then `.to(bf16)`: acc = g0 + g1 (one fp32 add, rank order), rounded to nearest
// even into bf16 (model.py engram_apply: comm.sum(mm(engram_wkv, e, F32)).to(BF16)).
extern "C" __global__ void tf_ds_add2_bf16_kernel(const float* g0, const float* g1, __nv_bfloat16* output,
                                                  uint64_t count) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x) output[i] = __float2bfloat16_rn(__fadd_rn(g0[i], g1[i]));
}

// A profile's GPU clock (ns, %globaltimer) when the stream reaches it, appended with its tag: buf[0] the count (reset
// first when `reset`), then (clock, tag) pairs, at most `cap` (round phase timing; in a graph like any kernel).
extern "C" __global__ void tf_ds_clock_kernel(uint64_t* buf, uint32_t tag, uint32_t reset, uint32_t cap) {
    if (threadIdx.x == 0) {
        uint64_t t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        const uint64_t i = reset ? 0 : buf[0];
        if (i < cap) {
            buf[1 + 2 * i] = t;
            buf[2 + 2 * i] = tag;
            buf[0] = i + 1;
        }
    }
}

// torch's keys.topk(k, sorted=False).values for the indexer's int64 keys, a row a block (1024 threads): the k largest
// values are one multiset whatever the order (the keys are unique: score bits above, inverted index below), and
// _topk_finish sorts their indices. A radix select finds the k-th largest key (eight 8-bit digits from the top, signed
// order); every key above it is written to top [rows, k], then copies of it fill the rest (in no particular order).
// keys [rows, n] (row stride ks).
extern "C" __global__ void __launch_bounds__(1024) tf_ds_topk_i64_kernel(const long long* keys, long long ks, int n, int k,
                                                                           long long* top) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned long long prefix_s, mask_s;
    __shared__ int want_s, count_s;
    const long long* row = keys + (long long)blockIdx.x * ks;
    long long* out = top + (long long)blockIdx.x * k;
    if (threadIdx.x == 0) {
        prefix_s = 0;
        mask_s = 0;
        want_s = k;
        count_s = 0;
    }
    __syncthreads();
    for (int d = 7; d >= 0; --d) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const unsigned long long prefix = prefix_s, mask = mask_s;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned long long u = (unsigned long long)row[i] ^ 0x8000000000000000ull;
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> (8 * d)) & 0xff], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int want = want_s;
            int b = 255;
            for (; b > 0; --b) {
                if ((int)hist[b] >= want) break;
                want -= (int)hist[b];
            }
            want_s = want;
            prefix_s = prefix | ((unsigned long long)b << (8 * d));
            mask_s = mask | (0xffull << (8 * d));
        }
        __syncthreads();
    }
    const unsigned long long kth = prefix_s;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const unsigned long long u = (unsigned long long)row[i] ^ 0x8000000000000000ull;
        if (u > kth) out[atomicAdd(&count_s, 1)] = row[i];   // fewer than k
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const unsigned long long u = (unsigned long long)row[i] ^ 0x8000000000000000ull;
        if (u == kth) {
            const int at = atomicAdd(&count_s, 1);
            if (at < k) out[at] = row[i];
        }
    }
}

// t[idx] = rows of whole rows (index_put_ with distinct indices: the window ring's and the positional store's slots):
// dst row idx[r] = src row r, `bytes` bytes a row (16-byte words when the rows are aligned so), a row a block.
extern "C" __global__ void tf_ds_scatter_rows_kernel(const uint8_t* src, long long src_ld, const long long* idx,
                                                     uint8_t* dst, long long dst_ld, long long bytes, int rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint8_t* s = src + (long long)r * src_ld;
    uint8_t* d = dst + idx[r] * dst_ld;
    if ((((uintptr_t)s | (uintptr_t)d | (uintptr_t)bytes) & 15) == 0) {
        const uint4* s4 = (const uint4*)s;
        uint4* d4 = (uint4*)d;
        for (long long j = threadIdx.x; j < bytes / 16; j += blockDim.x) d4[j] = s4[j];
    } else {
        for (long long j = threadIdx.x; j < bytes; j += blockDim.x) d[j] = s[j];
    }
}

// topk_indices' key of score x at column j as an unsigned integer in the keys' signed order: x's bits (-0 as +0, as
// score + 0.0 makes it), ordered as signed integers, above the inverted column.
__device__ __forceinline__ unsigned long long tf_ds_score_key(float x, int j) {
    unsigned int bits = __float_as_uint(x);
    if (bits == 0x80000000u) bits = 0u;                        // + 0.0
    const int sb = (int)bits;
    const int ordered = sb < 0 ? (sb ^ 0x7FFFFFFF) : sb;
    const unsigned long long key = ((unsigned long long)(long long)ordered << 32) | (unsigned long long)(0xFFFFFFFFu - (unsigned int)j);
    return key ^ 0x8000000000000000ull;                       // signed order as unsigned
}

// kernels.topk_indices(score, k), then torch.where(top < vis, top, -1) (model.py attention_k, the candidate pool's
// layers), a row a block (1024 threads): each score's int64 key (its bits, -0 as +0 (score + 0.0), ordered as signed
// integers, above the inverted column: a total order, ties to the lower column), the k largest keys by a radix select
// (eight 8-bit digits from the top), their columns ascending (a bitonic sort), a column at or past vis[r] as -1.
// score [rows, n] fp32 (row stride ss), vis [rows] int64, out [rows, k] int64; k <= 2048 and k <= n (the candidate
// pool's top blocks: k = 2048).
extern "C" __global__ void __launch_bounds__(1024) tf_ds_topk_indices_kernel(const float* score, long long ss, int n,
                                                                              int k, const long long* vis,
                                                                              long long* out) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned long long prefix_s, mask_s;
    __shared__ int want_s, count_s;
    __shared__ long long cols[2048];
    const float* row = score + (long long)blockIdx.x * ss;
    if (threadIdx.x == 0) {
        prefix_s = 0;
        mask_s = 0;
        want_s = k;
        count_s = 0;
    }
    __syncthreads();
    for (int d = 7; d >= 0; --d) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        const unsigned long long prefix = prefix_s, mask = mask_s;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const unsigned long long u = tf_ds_score_key(row[i], i);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> (8 * d)) & 0xff], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int want = want_s;
            int b = 255;
            for (; b > 0; --b) {
                if ((int)hist[b] >= want) break;
                want -= (int)hist[b];
            }
            want_s = want;
            prefix_s = prefix | ((unsigned long long)b << (8 * d));
            mask_s = mask | (0xffull << (8 * d));
        }
        __syncthreads();
    }
    const unsigned long long kth = prefix_s;   // the keys are unique: exactly k at or above it
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (tf_ds_score_key(row[i], i) >= kth) {
            const int at = atomicAdd(&count_s, 1);
            if (at < k) cols[at] = i;
        }
    }
    int p = 1;
    while (p < k) p <<= 1;
    for (int i = k + threadIdx.x; i < p; i += blockDim.x) cols[i] = 0x7FFFFFFFFFFFFFFFll;
    for (int size = 2; size <= p; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            for (int i = threadIdx.x; i < p; i += blockDim.x) {   // (p up to 2048: two elements a thread)
                const int j = i ^ stride;
                if (j > i) {
                    const bool up = (i & size) == 0;
                    const long long a = cols[i], b = cols[j];
                    if ((a > b) == up) {
                        cols[i] = b;
                        cols[j] = a;
                    }
                }
            }
        }
    }
    __syncthreads();
    const long long v = vis[blockIdx.x];
    long long* o = out + (long long)blockIdx.x * k;
    for (int i = threadIdx.x; i < k; i += blockDim.x) o[i] = cols[i] < v ? cols[i] : -1;
}

// The next kernels' weights touched into L2 ahead of them (the served build's paced l2_prefetch, as its trace shows it:
// a block of 128 threads on a stream of its own, up to 16 ranges a launch): every 128-byte line of each range, the
// ranges in order. It writes nothing.
struct TfDsPrefetch {
    const char* ptr[16];
    unsigned long long bytes[16];
    int n;
};
// The served paced prefetch (exl3/l2_prefetch.cu, its decode settings): after delay_ns (a gather's staging kernel
// launched beside it first runs undisturbed), one block issues a wave of blockDim 8 KiB bulk L2 prefetches every
// wave_ns, the ranges in order, so DRAM's queue holds about a wave and the latency-bound kernels running beside keep
// most of their load latency. Each range starts on a chunk of its own; its bytes are cut to whole 16-byte units.
// wave_ns 0: every chunk at once from the grid's blocks. Writes nothing.
extern "C" __global__ void __launch_bounds__(128) tf_ds_l2_prefetch_kernel(TfDsPrefetch a, long long delay_ns, long long wave_ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const long long chunk = 8 << 10;
    if (delay_ns > 0) {
        unsigned long long t0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        for (;;) {
            unsigned long long t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            if (t - t0 >= (unsigned long long)delay_ns) break;
            __nanosleep(500);
        }
    }
    long long end[16];
    long long total = 0;
    for (int t = 0; t < a.n; ++t) {
        total += ((long long)(a.bytes[t] / 16 * 16) + chunk - 1) / chunk;
        end[t] = total;
    }
    const long long stride = (long long)gridDim.x * blockDim.x;
    int r = 0;
    unsigned long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    long long wave = 0;
    for (long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x; c - threadIdx.x < total; c += stride) {
        if (wave_ns > 0) {
            __syncthreads();
            if (threadIdx.x == 0) {
                for (;;) {
                    unsigned long long t;
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
                    if (t - t0 >= (unsigned long long)(wave * wave_ns)) break;
                    __nanosleep(256);
                }
            }
            __syncthreads();
            ++wave;
        }
        if (c >= total) continue;
        while (c >= end[r]) ++r;
        const long long off = (c - (r ? end[r - 1] : 0)) * chunk;
        const long long left = (long long)(a.bytes[r] / 16 * 16) - off;
        const unsigned size = (unsigned)(left < chunk ? left : chunk);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a.ptr[r] + off), "r"(size) : "memory");
    }
#else
    const unsigned long long step = (unsigned long long)blockDim.x * gridDim.x * 128ull;
    for (int t = 0; t < a.n; ++t) {
        for (unsigned long long off = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) * 128ull; off < a.bytes[t]; off += step)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(a.ptr[t] + off));
    }
#endif
}

// The indexer's selection when its top-k takes every key it scans (nb <= index_topk): kernels.topk_indices of all nb
// keys is 0 .. nb - 1 whatever the scores, then the visible mask: out[r, j] = j if j < vis[r] else -1. vis [rows] int64,
// out [rows, nb] int64; grid (blocks, rows).
extern "C" __global__ void tf_ds_iota_vis_kernel(const long long* vis, long long* out, int nb) {
    const int r = blockIdx.y;
    const long long v = vis[r];
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < nb; j += gridDim.x * blockDim.x) {
        out[(long long)r * nb + j] = j < v ? (long long)j : -1;
    }
}

// rounds.py _candidates_fast where the pool takes every block (contexts up to nblocks * bsize keys): a row's block mask
// (torch's bool, as u8) = the block's maximum (amax: a NaN wins) above -inf, or the block is the row's newest,
// (vis - 1) // bsize (floor division). score [rows, nb * bsize] fp32 (row stride ss), vis [rows], out [rows, nb] (row
// stride os); grid (blocks, rows).
extern "C" __global__ void tf_ds_cand_fast_kernel(const float* score, long long ss, int nb, int bsize,
                                                  const long long* vis, uint8_t* out, long long os) {
    const int r = blockIdx.y;
    const long long t = vis[r] - 1;
    const long long last = t >= 0 ? t / bsize : -((-t + bsize - 1) / bsize);
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nb; b += gridDim.x * blockDim.x) {
        const float* s = score + (long long)r * ss + (long long)b * bsize;
        bool nan = false, above = false;
        for (int j = 0; j < bsize; ++j) {
            const float x = s[j];
            if (x != x) nan = true;
            else if (x > -__int_as_float(0x7f800000)) above = true;
        }
        out[(long long)r * os + b] = (uint8_t)((!nan && above) || b == last);
    }
}

// model.py _candidates / rounds.py _candidate_blocks, their first step: a row's block maxima of the scores (amax over
// blocks of bsize, the last block padded with -inf, a NaN wins), its newest block, (vis - 1) // bsize (floor
// division), pinned to +inf. score [rows, width] fp32 (row stride ss), vis [rows] int64, out [rows, nb] fp32 (row
// stride os), nb = ceil(width / bsize); grid (blocks, rows).
extern "C" __global__ void tf_ds_block_max_kernel(const float* score, long long ss, int width, int bsize,
                                                  const long long* vis, float* out, long long os, int nb) {
    const int r = blockIdx.y;
    const long long t = vis[r] - 1;
    const long long last = t >= 0 ? t / bsize : -((-t + bsize - 1) / bsize);
    const float ninf = -__int_as_float(0x7f800000);
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nb; b += gridDim.x * blockDim.x) {
        const float* s = score + (long long)r * ss + (long long)b * bsize;
        float m = ninf;
        bool nan = false;
        for (int j = 0; j < bsize && b * bsize + j < width; ++j) {
            const float x = s[j];
            if (x != x) nan = true;
            else if (x > m) m = x;
        }
        float v = nan ? __int_as_float(0x7fc00000) : m;
        if (b == last) v = __int_as_float(0x7f800000);
        out[(long long)r * os + b] = v;
    }
}

// The pool from a row's top blocks idx [rows, k] (kernels.topk_indices of the block maxima bmax [rows, nb], row stride
// bs): model.py _candidates' mask (u8 [rows, nb], row stride ms: zeros, then each picked block whose maximum is above
// -inf) and/or rounds.py _candidate_blocks' list (int32 [rows, k]: the block, or -1 when its maximum is not above -inf).
// A row a block of threads.
extern "C" __global__ void tf_ds_pool_pick_kernel(const float* bmax, long long bs, int nb, const long long* idx, int k,
                                                  uint8_t* mask, long long ms, int* cblk) {
    const int r = blockIdx.x;
    const float ninf = -__int_as_float(0x7f800000);
    if (mask != nullptr) {
        for (int b = threadIdx.x; b < nb; b += blockDim.x) mask[(long long)r * ms + b] = 0;
        __syncthreads();
    }
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        const long long c = idx[(long long)r * k + j];
        const bool ok = bmax[(long long)r * bs + c] > ninf;
        if (mask != nullptr && ok) mask[(long long)r * ms + c] = 1;
        if (cblk != nullptr) cblk[(long long)r * k + j] = ok ? (int)c : -1;
    }
}

// model.py apply_candidates: -inf at every position whose block the row's pool leaves out (mask u8 [rows, >= ceil(width
// / bsize)], row stride ms), in place. score [rows, width] fp32 (row stride ss); grid (blocks, rows).
extern "C" __global__ void tf_ds_apply_pool_kernel(float* score, long long ss, int width, int bsize, const uint8_t* mask,
                                                   long long ms) {
    const int r = blockIdx.y;
    const float ninf = -__int_as_float(0x7f800000);
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x) {
        if (!mask[(long long)r * ms + j / bsize]) score[(long long)r * ss + j] = ninf;
    }
}

// Rows of n16 16-byte words: dst row r = src row r (row strides in words). torch_ops' tf_strided_copy takes a block a
// row and a byte a thread; this one a word a thread over grid (ceil(n16 / blockDim), rows). Every pointer, stride and
// row length a multiple of 16 bytes (ops.copyRows checks).
extern "C" __global__ void tf_ds_copy_rows16_kernel(const uint4* src, unsigned long long src_ld, uint4* dst,
                                                    unsigned long long dst_ld, unsigned long long n16) {
    const unsigned long long r = blockIdx.y;
    const unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n16) dst[r * dst_ld + i] = src[r * src_ld + i];
}

// A greedy row's token as sampling.argmax takes it on the host (best = 0; best = i where row[i] > row[best]): the
// first index of the largest value, a NaN never larger, and 0 when the row's first value is NaN. logits [rows, n] fp32
// (row stride ld), out [rows] u32; a row a block (1024 threads).
extern "C" __global__ void __launch_bounds__(1024) tf_ds_argmax_rows_kernel(const float* logits, unsigned long long ld,
                                                                             int n, unsigned* out) {
    const float* row = logits + (unsigned long long)blockIdx.x * ld;
    const float ninf = -__int_as_float(0x7f800000);
    float bv = ninf;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i];
        if (v == v && (v > bv || (v == bv && i < bi))) {
            bv = v;
            bi = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    const int nw = (blockDim.x + 31) >> 5;
    bv = lane < nw ? sv[lane] : ninf;
    bi = lane < nw ? si[lane] : 0x7fffffff;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) out[blockIdx.x] = row[0] != row[0] ? 0u : (unsigned)bi;
}

// Per-rank partial argmax for TP=2 greedy head shortcut: writes uint4 {float_bits(max_val), max_idx, row0_is_nan, 0}
// per row so ranks gather only R*16 B over RDMA instead of R*64640*4 B (33 MiB at R=128).
extern "C" __global__ void __launch_bounds__(1024) tf_ds_argmax_val_idx_kernel(const float* logits, unsigned long long ld,
                                                                               int n, uint4* out) {
    const float* row = logits + (unsigned long long)blockIdx.x * ld;
    const float ninf = -__int_as_float(0x7f800000);
    float bv = ninf;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = row[i];
        if (v == v && (v > bv || (v == bv && i < bi))) {
            bv = v;
            bi = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    __shared__ float sv[32];
    __shared__ int si[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    if (warp != 0) return;
    const int nw = (blockDim.x + 31) >> 5;
    bv = lane < nw ? sv[lane] : ninf;
    bi = lane < nw ? si[lane] : 0x7fffffff;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        const unsigned nan0 = (n > 0 && row[0] != row[0]) ? 1u : 0u;
        out[blockIdx.x] = make_uint4(__float_as_uint(bv), (unsigned)bi, nan0, 0u);
    }
}

// 2-rank reduction of gathered partial argmax pairs [2, R] uint4 -> out [R] u32 with exact tf_ds_argmax_rows_kernel semantics.
extern "C" __global__ void __launch_bounds__(256) tf_ds_argmax_reduce2_kernel(const uint4* gathered, int rows, unsigned hn,
                                                                              unsigned* out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const uint4 a = gathered[r];
    const uint4 b = gathered[rows + r];
    if (a.z != 0u) {
        out[r] = 0u;
        return;
    }
    const float va = __uint_as_float(a.x);
    const float vb = __uint_as_float(b.x);
    const bool b_valid = (b.y != 0x7fffffffu);
    const bool a_valid = (a.y != 0x7fffffffu);
    if (b_valid && (!a_valid || vb > va)) {
        out[r] = hn + b.y;
    } else {
        out[r] = a_valid ? a.y : 0u;
    }
}

// ---- the vision tower (vit.zig): DeepSeek's ViT and aligner as the served lane runs them on torch, each torch op its
// own rounding point (this file builds with --fmad=false, so a product and a sum stay two roundings).

// get_vision_cos_sin on the GPU: a patch at grid row h, column w (row-major over n_w columns) gets
// freqs[c] = float(c < 16 ? h : w) * inv_freq[c % 16], inv_freq[j] = 1 / powf(theta, float(2j) / 32), then cosf, sinf;
// out [n, 32] fp32 each.
extern "C" __global__ void tf_ds_vrope_kernel(float* cos_out, float* sin_out, int n, int nw, float theta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * 32) return;
    const int r = i / 32, c = i % 32, j = c % 16;
    const float t = float(2 * j) / 32.0f;
    const float inv = 1.0f / powf(theta, t);
    const float pos = float(c < 16 ? r / nw : r % nw);
    const float f = pos * inv;
    cos_out[i] = cosf(f);
    sin_out[i] = sinf(f);
}

// The attention's inputs from wqkv's output qkv bf16 [n, 3 * 16 * 64]: q and k rotated (apply_rotary: x.float(), halves
// x1 = x[:32], x2 = x[32:], cat(x1 * cos - x2 * sin, x2 * cos + x1 * sin).to(bf16)) and every value then .float() for the
// fp32 attention: q32, k32, v32 fp32 [n, 16, 64]. One thread a (row, head, d < 32) pair.
extern "C" __global__ void tf_ds_vrot_kernel(const __nv_bfloat16* qkv, const float* cosb, const float* sinb, float* q32,
                                             float* k32, float* v32, int n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)n * 16 * 32) return;
    const long long r = i / 512;
    const int rem = int(i % 512), h = rem / 32, d = rem % 32;
    const float c = cosb[r * 32 + d], s = sinb[r * 32 + d];
    for (int which = 0; which < 2; ++which) {
        const __nv_bfloat16* x = qkv + r * 3072 + which * 1024 + h * 64;
        float* out = (which == 0 ? q32 : k32) + r * 1024 + h * 64;
        const float x1 = __bfloat162float(x[d]), x2 = __bfloat162float(x[d + 32]);
        const float o1 = x1 * c - x2 * s;
        const float o2 = x2 * c + x1 * s;
        out[d] = __bfloat162float(__float2bfloat16_rn(o1));
        out[d + 32] = __bfloat162float(__float2bfloat16_rn(o2));
    }
    const __nv_bfloat16* v = qkv + r * 3072 + 2048 + h * 64;
    v32[r * 1024 + h * 64 + d] = __bfloat162float(v[d]);
    v32[r * 1024 + h * 64 + d + 32] = __bfloat162float(v[d + 32]);
}

// `.to(bf16)` of count fp32 values (round to nearest even).
extern "C" __global__ void tf_ds_f32_to_bf16_kernel(const float* in, __nv_bfloat16* out, unsigned long long count) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (unsigned long long)gridDim.x * blockDim.x)
        out[i] = __float2bfloat16_rn(in[i]);
}

// x + y of bf16 values in place on x (torch's add: fp32 sum, rounded once).
extern "C" __global__ void tf_ds_add_bf16_kernel(__nv_bfloat16* x, const __nv_bfloat16* y, unsigned long long count) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (unsigned long long)gridDim.x * blockDim.x)
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(y[i]));
}

// The MLP's F.silu(gate) * up of w1's output gu bf16 [n, 2 * inter]: silu in fp32 (x / (1 + expf(-x))) rounded to bf16,
// then the bf16 product rounded again; out bf16 [n, inter].
extern "C" __global__ void tf_ds_vsilu_mul_kernel(const __nv_bfloat16* gu, __nv_bfloat16* out, int n, int inter) {
    const long long total = (long long)n * inter;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const long long r = i / inter, c = i % inter;
        const float g = __bfloat162float(gu[r * 2 * inter + c]);
        const __nv_bfloat16 sg = __float2bfloat16_rn(g / (1.0f + expf(-g)));
        const float u = __bfloat162float(gu[r * 2 * inter + inter + c]);
        out[i] = __float2bfloat16_rn(__bfloat162float(sg) * u);
    }
}

// The aligner's unfold of the tower's output x bf16 [n_h * n_w, dim] (row-major patch grid) padded with zeros to whole
// 3x3 cells: out bf16 [dim * 9, cells] (F.unfold's [C * k * k, L] layout), feature f = c * 9 + ki * 3 + kj of cell
// l = lh * cells_w + lw taking x at grid (3 * lh + ki, 3 * lw + kj), 0 outside the grid.
extern "C" __global__ void tf_ds_vunfold3_kernel(const __nv_bfloat16* x, __nv_bfloat16* out, int n_h, int n_w, int dim,
                                                 int cells_h, int cells_w) {
    const long long cells = (long long)cells_h * cells_w;
    const long long total = (long long)dim * 9 * cells;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const long long f = i / cells, l = i % cells;
        const int c = int(f / 9), k = int(f % 9), ki = k / 3, kj = k % 3;
        const int y = int(l / cells_w) * 3 + ki, xx = int(l % cells_w) * 3 + kj;
        out[i] = (y < n_h && xx < n_w) ? x[((long long)y * n_w + xx) * dim + c] : __float2bfloat16_rn(0.0f);
    }
}

// F.gelu (erf) of bf16 values in place: x * 0.5 * (1 + erf(x * M_SQRT1_2)) in fp32, rounded to bf16.
extern "C" __global__ void tf_ds_vgelu_kernel(__nv_bfloat16* x, unsigned long long count) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        const float v = __bfloat162float(x[i]);
        x[i] = __float2bfloat16_rn(v * 0.5f * (1.0f + erff(v * float(M_SQRT1_2))));
    }
}

// An image span's rows bf16 [tokens, dim]: IMAGE_START / IMAGE_NEW_LINE / IMAGE_END take their learned embedding,
// IMAGE the aligner's rows in reading order. types: 0 start, 1 image, 2 newline, 3 end.
extern "C" __global__ void tf_ds_vspan_kernel(const unsigned char* types, const __nv_bfloat16* rows, const __nv_bfloat16* start,
                                              const __nv_bfloat16* newline, const __nv_bfloat16* end, __nv_bfloat16* out,
                                              int tokens, int dim, const int* row_of) {
    const long long total = (long long)tokens * dim;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const int t = int(i / dim), c = int(i % dim);
        const unsigned char ty = types[t];
        out[i] = ty == 1 ? rows[(long long)row_of[t] * dim + c] : ty == 0 ? start[c] : ty == 2 ? newline[c] : end[c];
    }
}

// TF_DS_2D_GU=parity (exl3/experts2d.py _rest_group_kernel): program i, a place of the window's grouping (uids, count,
// members [maxu, maxm]), goes to ruids / rmembers at its rank among the places whose expert's rest is this pair's
// (owner[e] == mine), their order kept, its member row copied; program 0 writes rcount. Data moves only.
extern "C" __global__ void tf_ds_rest_group_kernel(const int* uids, const int* count, const int* members, const int* owner,
                                                   int mine, int* ruids, int* rcount, int* rmembers, int maxu, int maxm) {
    __shared__ int k_sh, tot_sh;
    const int i = blockIdx.x;
    const int n = min(*count, maxu);
    if (threadIdx.x == 0) {
        int k = 0, tot = 0;
        for (int j = 0; j < n; ++j) {
            const int o = owner[uids[j]] == mine;
            k += (j < i) ? o : 0;
            tot += o;
        }
        k_sh = k;
        tot_sh = tot;
    }
    __syncthreads();
    if (i == 0 && threadIdx.x == 0) *rcount = tot_sh;
    if (i >= n) return;
    const int e = uids[i];
    if (owner[e] != mine) return;
    for (int c = threadIdx.x; c < maxm; c += blockDim.x) rmembers[(size_t)k_sh * maxm + c] = members[(size_t)i * maxm + c];
    if (threadIdx.x == 0) ruids[k_sh] = e;
}

// TF_DS_2D_GU=parity (exl3/experts2d.py rest_picks): out[i] = remap[pick[i]] (an expert another pair computes the rest
// of -> E, which the grouping skips).
extern "C" __global__ void tf_ds_remap_picks_kernel(const int* pick, const int* remap, int* out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) out[i] = remap[pick[i]];
}

// TF_DS_2D_GU=parity (exl3/experts2d.py assemble_rest): the half's intermediate out [P, 2 Ig + Ir] fp16 from the
// pairs' packs (pair p: its main rows [P, Ig], then its rest rows [P, Ir]): pair 0's main, pair 1's main, then each
// slot's rest from the pair that computed it (owner[pick]). One program a slot row; 16-byte moves.
extern "C" __global__ void tf_ds_assemble_rest_kernel(const uint4* part0, const uint4* part1, const int* pick,
                                                      const int* owner, uint4* out, int P, int ig8, int ir8) {
    const int row = blockIdx.x;
    if (row >= P) return;
    const int i8 = 2 * ig8 + ir8;
    const uint4* rest = (owner[pick[row]] == 0 ? part0 : part1) + (size_t)P * ig8 + (size_t)row * ir8;
    uint4* o = out + (size_t)row * i8;
    for (int c = threadIdx.x; c < ig8; c += blockDim.x) {
        o[c] = part0[(size_t)row * ig8 + c];
        o[ig8 + c] = part1[(size_t)row * ig8 + c];
    }
    for (int c = threadIdx.x; c < ir8; c += blockDim.x) o[2 * ig8 + c] = rest[c];
}

// TF_DS_IDX_SPLIT (idx_split.zig): a node's k largest keys of its columns [c0, c0 + n) as keys of the whole row, in
// place. A key's low word is its inverted column (0xFFFFFFFF - j, j counted from c0); the row's is that word less c0,
// at least 0xFFFFFFFF - (c0 + n - 1), so the score word above it stays as it was: the key the served scores hold at
// column c0 + j. A low word of no column of the node's (j at or past n: a pad) stays too, as the served keys hold it.
// keys [rows, k] int64 (row stride ld); grid (ceil(k / blockDim), rows).
extern "C" __global__ void tf_ds_keys_rebase_kernel(long long* keys, long long ld, int k, long long n, long long c0) {
    const long long r = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    long long* p = keys + r * ld + i;
    const unsigned long long key = (unsigned long long)*p;
    if (0xFFFFFFFFull - (key & 0xFFFFFFFFull) >= (unsigned long long)n) return;
    *p = (long long)(key - (unsigned long long)c0);
}

// Single-rank (WORLD=1) mHC post: branch = bf16(g), xout[r, s, c] = bf16(post[r, s] * branch + sum_t comb[r, t, s] * x[r, t, c]).
// Safe when xout aliases x (all 4 input streams are loaded into registers before writing).
// g [rows, D] fp32, x/xout [rows, 4, D] bf16, post [rows, 4] fp32, comb [rows, 4, 4] fp32; D divisible by 4.
extern "C" __global__ void tf_dsv41_hc_post_w1(const float* __restrict__ g, const __nv_bfloat16* x,
                                               const float* __restrict__ post, const float* __restrict__ comb,
                                               __nv_bfloat16* xout, int D) {
    const int r = blockIdx.y;
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c >= D) return;
    const float4 gv = *reinterpret_cast<const float4*>(g + (size_t)r * D + c);
    const float b[4] = {
        __bfloat162float(__float2bfloat16_rn(gv.x)),
        __bfloat162float(__float2bfloat16_rn(gv.y)),
        __bfloat162float(__float2bfloat16_rn(gv.z)),
        __bfloat162float(__float2bfloat16_rn(gv.w)),
    };
    const __nv_bfloat16* xr = x + (size_t)r * 4 * D;
    float xv[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint2 u = *reinterpret_cast<const uint2*>(xr + (size_t)t * D + c);
        const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&u);
        xv[t][0] = __bfloat162float(h[0]);
        xv[t][1] = __bfloat162float(h[1]);
        xv[t][2] = __bfloat162float(h[2]);
        xv[t][3] = __bfloat162float(h[3]);
    }
    __nv_bfloat16* orow = xout + (size_t)r * 4 * D;
    const float* pr = post + (size_t)r * 4;
    const float* cr = comb + (size_t)r * 16;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float p = pr[s];
        const float c0 = cr[s], c1 = cr[4 + s], c2 = cr[8 + s], c3 = cr[12 + s];
        uint2 ou;
        __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ou);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float m = ((c0 * xv[0][j] + c1 * xv[1][j]) + c2 * xv[2][j]) + c3 * xv[3][j];
            oh[j] = __float2bfloat16_rn(p * b[j] + m);
        }
        *reinterpret_cast<uint2*>(orow + (size_t)s * D + c) = ou;
    }
}

// Ratio-2 compressor's two scatters in one launch: dst0 row idx[r] = src0 row r and dst1 row idx[r] = src1 row r
// (the same distinct int64 indices, `bytes` bytes a row, rows src_ld / dst_ld bytes apart), a row a block. The bytes
// are exactly tf_ds_scatter_rows_kernel's twice; the scatter must complete before any gather of the same round's
// rows (a later token's pair may read an earlier token's slot), so this stays a separate launch ahead of the fused
// gather + compress below.
extern "C" __global__ void tf_dsv41_scatter_rows2(const uint8_t* src0, const uint8_t* src1, long long src_ld,
                                                   const long long* idx, uint8_t* dst0, uint8_t* dst1, long long dst_ld,
                                                   long long bytes, int rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const long long at = idx[r] * dst_ld;
    const uint8_t* s0 = src0 + (long long)r * src_ld;
    const uint8_t* s1 = src1 + (long long)r * src_ld;
    uint8_t* d0 = dst0 + at;
    uint8_t* d1 = dst1 + at;
    if ((((uintptr_t)s0 | (uintptr_t)s1 | (uintptr_t)d0 | (uintptr_t)d1 | (uintptr_t)bytes) & 15) == 0) {
        const uint4* a = (const uint4*)s0;
        const uint4* b = (const uint4*)s1;
        uint4* x = (uint4*)d0;
        uint4* y = (uint4*)d1;
        for (long long j = threadIdx.x; j < bytes / 16; j += blockDim.x) {
            x[j] = a[j];
            y[j] = b[j];
        }
    } else {
        for (long long j = threadIdx.x; j < bytes; j += blockDim.x) {
            d0[j] = s0[j];
            d1[j] = s1[j];
        }
    }
}

// Ratio-2 _compress fused with its two gathers: out bf16 [G, C] from the positional stores raw_kv / raw_score
// (fp32 [src_rows, C]) at the pair indices gi [2 * G] int64, at tf_ds_compress2_kernel's exact rounding points
// (the pair softmax: max, the sum of exp(s - max) from 0, exp(s - max) / sum; the products; the pair's sum as
// reduce_kernel adds it). An index outside [0, src_rows) sets *invalid (when non-null) and reads that pair row
// from kv_fb / score_fb ([G, 2, C]) instead — exactly what gatherRows + compress2 compute (the gather leaves the
// stale row, compress2 reads it). No intermediate gathered rows touch DRAM.
extern "C" __global__ void tf_dsv41_gather_compress2(const float* raw_kv, const float* raw_score, long long src_rows,
                                                       const long long* gi, const float* kv_fb, const float* score_fb,
                                                       __nv_bfloat16* out, unsigned int* invalid, int G, int C) {
    const long long n = (long long)G * C;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const long long g = i / C, c = i % C;
        const long long i0 = gi[2 * g], i1 = gi[2 * g + 1];
        const bool ok0 = i0 >= 0 && i0 < src_rows, ok1 = i1 >= 0 && i1 < src_rows;
        if ((!ok0 || !ok1) && invalid) atomicExch(invalid, 1u);
        const float s0 = ok0 ? raw_score[i0 * C + c] : score_fb[(2 * g) * C + c];
        const float s1 = ok1 ? raw_score[i1 * C + c] : score_fb[(2 * g + 1) * C + c];
        const float k0 = ok0 ? raw_kv[i0 * C + c] : kv_fb[(2 * g) * C + c];
        const float k1 = ok1 ? raw_kv[i1 * C + c] : kv_fb[(2 * g + 1) * C + c];
        float m = -3.402823466e+38f;
        m = m < s0 ? s0 : m;
        m = m < s1 ? s1 : m;
        float sum = 0.f;
        sum = __fadd_rn(sum, expf(__fsub_rn(s0, m)));
        sum = __fadd_rn(sum, expf(__fsub_rn(s1, m)));
        const float p0 = __fdiv_rn(expf(__fsub_rn(s0, m)), sum);
        const float p1 = __fdiv_rn(expf(__fsub_rn(s1, m)), sum);
        const float y0 = __fmul_rn(k0, p0);
        const float y1 = __fmul_rn(k1, p1);
        float t = __fadd_rn(__fadd_rn(0.f, y0), __fadd_rn(0.f, y1));
        t = __fadd_rn(t, 0.f);
        t = __fadd_rn(t, 0.f);
        out[i] = __float2bfloat16_rn(t);
    }
}

// Single-rank (WORLD=1) mHC post + the next mix's collapse + RMSNorm in one pass over h: xout [rows, 4, D] bf16 is
// tf_dsv41_hc_post_w1's output byte for byte (the same per-element fp32 math, all four input streams read before
// any write, so xout may alias x), and out [rows, D] bf16 = RMSNorm(sum_s pre_in[s] * xout_s, norm_w, eps) of the
// bf16-rounded post, as _hc_finish_s's collapse half computes it (the collapse in fp32 over the four streams in
// order, rsqrt(mean of squares + eps), out = bf16(norm_w * (collapsed * r))). A row a block; D <= 8192 (the
// collapsed row stages in shared memory). Producing `part` / the Sinkhorn stays with tri_hc.hcPre2, whose finish
// recomputes out — this kernel is the A/B probe for proving the collapse bytes before the finish can be skipped.
extern "C" __global__ void __launch_bounds__(256) tf_dsv41_hc_post_collapse_norm_w1(
    const float* __restrict__ g, const __nv_bfloat16* x, const float* __restrict__ post,
    const float* __restrict__ comb, const float* __restrict__ pre_in, const __nv_bfloat16* norm_w,
    __nv_bfloat16* xout, __nv_bfloat16* out, float eps, int D) {
    __shared__ float col[8192];
    __shared__ float red[256];
    const int r = blockIdx.x;
    const float* pr = post + (size_t)r * 4;
    const float* cr = comb + (size_t)r * 16;
    const float* pi = pre_in + (size_t)r * 4;
    const __nv_bfloat16* xr = x + (size_t)r * 4 * D;
    __nv_bfloat16* orow = xout + (size_t)r * 4 * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float b = __bfloat162float(__float2bfloat16_rn(g[(size_t)r * D + d]));
        float xv[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) xv[t] = __bfloat162float(xr[(size_t)t * D + d]);
        float acc = 0.f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float m = ((cr[s] * xv[0] + cr[4 + s] * xv[1]) + cr[8 + s] * xv[2]) + cr[12 + s] * xv[3];
            const __nv_bfloat16 hnew = __float2bfloat16_rn(pr[s] * b + m);
            orow[(size_t)s * D + d] = hnew;
            acc += pi[s] * __bfloat162float(hnew);
        }
        col[d] = acc;
    }
    __syncthreads();
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) ss += col[d] * col[d];
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int off = (int)blockDim.x / 2; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
        __syncthreads();
    }
    const float rr = rsqrtf(red[0] / (float)D + eps);
    __nv_bfloat16* orr = out + (size_t)r * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        orr[d] = __float2bfloat16_rn(__bfloat162float(norm_w[d]) * (col[d] * rr));
}

// Vectorized 8-element f32 -> bf16 cast (round to nearest even) with Blackwell PDL overlap for BF16 RDMA decode gather.
// count8 = total_elements / 8; pointers must be 16-byte aligned.
extern "C" __global__ void __launch_bounds__(256)
tf_ds_f32_to_bf16_vec8(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, unsigned long long count8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    const float4* __restrict__ src = reinterpret_cast<const float4*>(in);
    uint4* __restrict__ dst = reinterpret_cast<uint4*>(out);
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < count8;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        const float4 a = src[2 * i];
        const float4 b = src[2 * i + 1];
        uint4 v;
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(a.z, a.w);
        const __nv_bfloat162 p2 = __floats2bfloat162_rn(b.x, b.y);
        const __nv_bfloat162 p3 = __floats2bfloat162_rn(b.z, b.w);
        v.x = *reinterpret_cast<const unsigned int*>(&p0);
        v.y = *reinterpret_cast<const unsigned int*>(&p1);
        v.z = *reinterpret_cast<const unsigned int*>(&p2);
        v.w = *reinterpret_cast<const unsigned int*>(&p3);
        dst[i] = v;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Vectorized 8-element bf16 -> f32 lossless widen with Blackwell PDL overlap for BF16 RDMA decode gather.
// count8 = total_elements / 8; pointers must be 16-byte aligned.
extern "C" __global__ void __launch_bounds__(256)
tf_ds_bf16_to_f32_vec8(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, unsigned long long count8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    const uint4* __restrict__ src = reinterpret_cast<const uint4*>(in);
    float4* __restrict__ dst = reinterpret_cast<float4*>(out);
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < count8;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        const uint4 v = src[i];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        dst[2 * i] = make_float4(f0.x, f0.y, f1.x, f1.y);
        dst[2 * i + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// ---- V15 launch fusions (ops.zig: TF_DS_CONF_FUSE / TF_DS_QKV_FUSE / TF_DS_ABSORB_FUSE, each default on with a
// =0 opt-out restoring the unfused launches). All take device pointers and scalar metadata by value and never
// branch on device data on the host, so every launch captures into a CUDA graph as the unfused sequence does.

__device__ __forceinline__ void tf_dsv41_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void tf_dsv41_pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// The DSpark confidence head in one launch (draft.zig body): conf[r] for r = stream * steps + s is the fp32 dot
// of confw [D + rank] with [xc row (stream * block_rows + s) widened from bf16, the markov_embed row of token
// out_idx[stream * ts + s] widened from bf16] -- the unfused chain's gatherRows + toF32 + toF32 + 2 copyRows +
// cuBLAS xv (2 * N + 4 launches), fused. The bf16 -> fp32 widenings are exact, as toF32's are. The dot is a fixed
// per-thread FMA stride over D + rank then a warp/warp-tree sum (256 threads, a row a block): deterministic, but
// not cuBLAS SGEMM's internal order, so conf can differ from the unfused chain in the last ulps (live A/B via
// TF_DS_CONF_FUSE=0). A token outside [0, vocab) sets *invalid (when non-null) and reads the stale embs row, and
// a valid row is also written back to embs [rows, rank], so embs and *invalid hold exactly the unfused bytes; the
// caller still zeroes *invalid ahead of the launch (the one memset the fusion keeps). Plain launch (no PDL): its
// predecessor is that memset, as the unfused gathers' was.
extern "C" __global__ void __launch_bounds__(256) tf_dsv41_dspark_conf(
    const __nv_bfloat16* __restrict__ xc, const __nv_bfloat16* __restrict__ markov_embed,
    const int64_t* __restrict__ out_idx, const float* __restrict__ confw, float* __restrict__ conf,
    __nv_bfloat16* __restrict__ embs, unsigned int* invalid, int steps, int block_rows, int ts, int D, int rank_,
    long long vocab) {
    const int row = blockIdx.x;
    const int stream = row / steps, s = row % steps;
    const int64_t tok = out_idx[(long long)stream * ts + s];
    const bool ok = tok >= 0 && tok < vocab;
    if (!ok && invalid && threadIdx.x == 0) atomicExch(invalid, 1u);
    const __nv_bfloat16* xr = xc + ((long long)stream * block_rows + s) * D;
    const __nv_bfloat16* er = ok ? markov_embed + tok * rank_ : embs + (long long)row * rank_;
    if (ok) {
        __nv_bfloat16* eb = embs + (long long)row * rank_;
        // A pure copy: 16-byte words move the same bytes when the row is a whole number of them.
        if (rank_ % 8 == 0 && (((uintptr_t)er | (uintptr_t)eb) & 15) == 0) {
            const uint4* src = reinterpret_cast<const uint4*>(er);
            uint4* dst = reinterpret_cast<uint4*>(eb);
            for (int j = threadIdx.x; j < rank_ / 8; j += blockDim.x) dst[j] = src[j];
        } else {
            for (int j = threadIdx.x; j < rank_; j += blockDim.x) eb[j] = er[j];
        }
    }
    const int W = D + rank_;
    float part = 0.f;
    // Paired loads (bfloat162 of xr/er, float2 of confw) when no pair straddles the D boundary (D even) or the
    // row base (rank_ even keeps er pair-aligned): each thread accumulates its pairs in ascending order through
    // the same __fmaf_rn chain and the warp tree below is untouched, so the sum stays a fixed deterministic
    // order (the pairs regroup the old scalar stride's per-thread chain -- already not cuBLAS's order, see the
    // header comment; TF_DS_CONF_FUSE=0 still restores the unfused chain). Odd shapes keep the scalar stride.
    if ((D & 1) == 0 && (rank_ & 1) == 0 && (((uintptr_t)xr | (uintptr_t)er) & 3) == 0 && ((uintptr_t)confw & 7) == 0) {
        const __nv_bfloat162* xr2 = reinterpret_cast<const __nv_bfloat162*>(xr);
        const __nv_bfloat162* er2 = reinterpret_cast<const __nv_bfloat162*>(er);
        const float2* cw2 = reinterpret_cast<const float2*>(confw);
        const int W2 = W / 2, D2 = D / 2;
        for (int q = threadIdx.x; q < W2; q += blockDim.x) {
            const __nv_bfloat162 xp = q < D2 ? xr2[q] : er2[q - D2];
            const float2 wp = cw2[q];
            const float2 xf = __bfloat1622float2(xp);
            part = __fmaf_rn(xf.x, wp.x, part);
            part = __fmaf_rn(xf.y, wp.y, part);
        }
        if ((W & 1) && threadIdx.x == 0) part = __fmaf_rn(__bfloat162float(er[rank_ - 1]), confw[W - 1], part);
    } else {
        for (int j = threadIdx.x; j < W; j += blockDim.x) {
            const float x = j < D ? __bfloat162float(xr[j]) : __bfloat162float(er[j - D]);
            part = __fmaf_rn(x, confw[j], part);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) part = __fadd_rn(part, __shfl_down_sync(0xffffffffu, part, off));
    __shared__ float warp_sums[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = part;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? warp_sums[lane] : 0.f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot = __fadd_rn(tot, __shfl_down_sync(0xffffffffu, tot, off));
        if (lane == 0) conf[row] = tot;
    }
}

// dsv41_fp8.cu tf_dsv41_kv_norm_rope's body, op for op with explicit round-to-nearest intrinsics (this file builds
// --fmad=false, that one does not; every expression there is a lone mul/add/div or an explicit __fmaf_rn, so the
// intrinsics keep the same roundings): RMSNorm(y) * w rounded to bf16 and widened back, interleaved RoPE on the
// last RD dims (bf16-rounded again), the 32-element UE8M0 FP8 quant-dequant when `quant`, then OUT[row] (skipped
// when OUT is null) and RING[SLOT_OF[row]] when the slot is non-negative. 512 threads, a row a block, D <= 512 and
// (D - RD) a multiple of 32 (ops.zig gates both): threads at or past D carry 0 through every shuffle and barrier
// and store nothing, which at D == 512 -- the served head_dim, the fp8 kernel's own block width -- is no thread.
__device__ __forceinline__ void tf_dsv41_kv_norm_rope_body(
    const __nv_bfloat16* __restrict__ Y, const __nv_bfloat16* __restrict__ W, const float* __restrict__ COS,
    const float* __restrict__ SIN, const int64_t* __restrict__ POS, __nv_bfloat16* __restrict__ OUT,
    __nv_bfloat16* __restrict__ RING, const int64_t* __restrict__ SLOT_OF, float eps, int D, int RD, int quant,
    int row) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool live = tid < D;
    const float y = live ? __bfloat162float(Y[(size_t)row * D + tid]) : 0.f;
    float ss = __fmul_rn(y, y);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss = __fadd_rn(ss, __shfl_down_sync(0xffffffffu, ss, off));
    __shared__ float wsum[16];
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < (D >> 5)) ? wsum[lane] : 0.f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) tot = __fadd_rn(tot, __shfl_down_sync(0xffffffffu, tot, off));
        if (lane == 0) wsum[0] = rsqrtf(__fadd_rn(__fdiv_rn(tot, (float)D), eps));
    }
    __syncthreads();
    const float rstd = wsum[0];
    const float w = live ? __bfloat162float(W[tid]) : 0.f;
    float v = __bfloat162float(__float2bfloat16_rn(__fmul_rn(__fmul_rn(y, rstd), w)));
    const int rope_start = D - RD;
    if (RD > 0 && tid >= rope_start) {
        const int half = RD >> 1;
        const int k = min((tid - rope_start) >> 1, half - 1);  // clamped: threads past D read a discarded pair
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
        float sc = __fmul_rn(fmaxf(amax, 1e-4f), (1.0f / 448.0f));
        uint32_t bits = __float_as_uint(sc);
        bits = (bits + 0x007FFFFFu) & 0x7F800000u;
        sc = __uint_as_float(bits);
        const float qv = fminf(fmaxf(__fdiv_rn(v, sc), -448.0f), 448.0f);
        const __nv_fp8_e4m3 f8(qv);
        v = __fmul_rn((float)f8, sc);
    }
    if (!live) return;
    const __nv_bfloat16 out_v = __float2bfloat16_rn(v);
    if (OUT) OUT[(size_t)row * D + tid] = out_v;
    const int64_t slot = SLOT_OF[row];
    if (slot >= 0) RING[(size_t)slot * D + tid] = out_v;
}

// The FP8 path's q RMSNorm and window-KV norm-rope of one layer in one PDL launch (round.zig): grid (rows, 2),
// blockIdx.y == 0 RMSNorms the q rows (XQ [rows, DQ] bf16, row strides xs / os in elements, into OUTQ) while
// blockIdx.y == 1 runs tf_dsv41_kv_norm_rope_body on the KV rows, the two halves concurrent across SMs. The KV
// half is dsv41_fp8.cu's kernel at its own geometry, so its bytes match the unfused launch's; the q half is a
// fixed 512-thread stride + the same warp tree and rsqrtf, deterministic but not Triton _rmsnorm's tl.sum order,
// so qr can differ in the last ulps (live A/B via TF_DS_QKV_FUSE=0). Launched .pdl = true, as both unfused
// kernels are: pdl_wait before the first load, pdl_launch after the last store.
extern "C" __global__ void __launch_bounds__(512) tf_dsv41_q_kv_norm_rope(
    const __nv_bfloat16* __restrict__ XQ, long long xs, const __nv_bfloat16* __restrict__ WQ,
    __nv_bfloat16* __restrict__ OUTQ, long long os, const __nv_bfloat16* __restrict__ Y,
    const __nv_bfloat16* __restrict__ WK, const float* __restrict__ COS, const float* __restrict__ SIN,
    const int64_t* __restrict__ POS, __nv_bfloat16* __restrict__ KOUT, __nv_bfloat16* __restrict__ RING,
    const int64_t* __restrict__ SLOT_OF, float eps, int DQ, int DK, int RD, int quant) {
    tf_dsv41_pdl_wait();
    const int row = blockIdx.x;
    if (blockIdx.y == 1) {
        tf_dsv41_kv_norm_rope_body(Y, WK, COS, SIN, POS, KOUT, RING, SLOT_OF, eps, DK, RD, quant, row);
    } else {
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const __nv_bfloat16* xr = XQ + (long long)row * xs;
        float ss = 0.f;
        for (int j = tid; j < DQ; j += blockDim.x) {
            const float x = __bfloat162float(xr[j]);
            ss = __fmaf_rn(x, x, ss);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss = __fadd_rn(ss, __shfl_down_sync(0xffffffffu, ss, off));
        __shared__ float wsum[16];
        if (lane == 0) wsum[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = lane < 16 ? wsum[lane] : 0.f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) tot = __fadd_rn(tot, __shfl_down_sync(0xffffffffu, tot, off));
            if (lane == 0) wsum[0] = rsqrtf(__fadd_rn(__fdiv_rn(tot, (float)DQ), eps));
        }
        __syncthreads();
        const float rstd = wsum[0];
        __nv_bfloat16* orow = OUTQ + (long long)row * os;
        // The scale-and-store pass is elementwise, so 4-wide packs (DQ = 1536 on the served q_lora, DQ % 4 == 0)
        // widen its loads and stores without touching a single rounding: the sum-of-squares pass above keeps its
        // scalar stride on purpose, so this kernel's reduction order -- and every qr byte -- is unchanged.
        if (DQ % 4 == 0 && xs % 4 == 0 && os % 4 == 0 && ((uintptr_t)WQ & 7) == 0) {
            const uint2* xq4 = reinterpret_cast<const uint2*>(xr);
            const uint2* wq4 = reinterpret_cast<const uint2*>(WQ);
            uint2* oq4 = reinterpret_cast<uint2*>(orow);
            const int DQ4 = DQ / 4;
            for (int q = tid; q < DQ4; q += blockDim.x) {
                const uint2 xu = xq4[q];
                const uint2 wu = wq4[q];
                const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xu);
                const __nv_bfloat16* wh = reinterpret_cast<const __nv_bfloat16*>(&wu);
                uint2 ou;
                __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ou);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    oh[j] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(xh[j]), rstd), __bfloat162float(wh[j])));
                oq4[q] = ou;
            }
        } else {
            for (int j = tid; j < DQ; j += blockDim.x) {
                const float x = __bfloat162float(xr[j]);
                orow[j] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(x, rstd), __bfloat162float(WQ[j])));
            }
        }
    }
    tf_dsv41_pdl_launch();
}

// DSpark absorb's per-stage kv_norm_rope launches in one PDL launch (draft.zig absorb / absorbMany): grid
// (rows, stages), blockIdx.y the stage, each running tf_dsv41_kv_norm_rope_body on its own (y, w, ring) over the
// shared positions and slots. Only stage `out_stage` writes `out` (the absorbs' shared, unread normed rows): the
// caller passes the last stage, so `out` ends with exactly the sequential loop's final bytes and no two stages
// race on it. The stages ride by value in one struct (ops.zig KvNormRopeMulti mirrors this layout).
struct TfDsv41KvStage {
    const __nv_bfloat16* y;
    const __nv_bfloat16* w;
    __nv_bfloat16* ring;
};
struct TfDsv41KvMulti {
    TfDsv41KvStage stages[4];
    const float* cos;
    const float* sin;
    const int64_t* pos;
    const int64_t* slot_of;
    __nv_bfloat16* out;
    float eps;
    int D;
    int RD;
    int quant;
    int out_stage;
};
static_assert(sizeof(TfDsv41KvStage) == 24 && sizeof(TfDsv41KvMulti) == 160, "ops.zig KvNormRopeMulti layout");
extern "C" __global__ void __launch_bounds__(512) tf_dsv41_kv_norm_rope_multi(TfDsv41KvMulti a) {
    tf_dsv41_pdl_wait();
    const TfDsv41KvStage st = a.stages[blockIdx.y];
    tf_dsv41_kv_norm_rope_body(st.y, st.w, a.cos, a.sin, a.pos, (int)blockIdx.y == a.out_stage ? a.out : nullptr,
                               st.ring, a.slot_of, a.eps, a.D, a.RD, a.quant, blockIdx.x);
    tf_dsv41_pdl_launch();
}

// ---- V16 native Hyper-Connections (ops.zig: TF_DS_NATIVE_HC, default on, =0 restores the Triton launches below).
// The per-element post math is tf_dsv41_hc_post_w1's op for op (this file builds --fmad=false, so the plain
// products and sums keep their own roundings), generalized to WORLD ranks of gathered partials: the branch is
// bf16 of the ranks' fp32 partials summed in rank order (comm.sum then .to(bf16), as tf_ds_add2_bf16_kernel
// sums two ranks), widened back to fp32. Every element is computed from its own row alone, so the kernels are
// strictly row-invariant (D0 == D1 == repeat parity never depends on rows). Launched .pdl = true, as the Triton
// _hc_post_only / _hc_post / _hc_finish_s main-stream launches they replace are: pdl_wait before the first load,
// pdl_launch after the last store. Pointers and scalars by value only: CUDA-graph safe.

// One row's post coefficients, shared by both kernels: xout[r, s, c] from the branch b and the four streams xv.
__device__ __forceinline__ float tf_dsv41_hc_post_elem(const float* cr, int s, float p, float b, const float xv[4]) {
    const float m = ((cr[s] * xv[0] + cr[4 + s] * xv[1]) + cr[8 + s] * xv[2]) + cr[12 + s] * xv[3];
    return p * b + m;
}

// mHC post for WORLD ranks (Triton _hc_post / _hc_post_only): G [world, rows, D] fp32 (RS = rows * D apart),
// X/XOUT [rows, 4, D] bf16 (may alias: each 4-wide pack of all four streams is loaded before any store of it),
// POST [rows, 4] fp32, COMB [rows, 4, 4] fp32. D divisible by 4 (ops.zig gates); grid (ceil(D/4/128), rows).
extern "C" __global__ void __launch_bounds__(128) tf_dsv41_hc_post(const float* __restrict__ G, long long RS,
                                                                   int world, const __nv_bfloat16* X,
                                                                   const float* __restrict__ POST,
                                                                   const float* __restrict__ COMB,
                                                                   __nv_bfloat16* XOUT, int D) {
    tf_dsv41_pdl_wait();
    const int r = blockIdx.y;
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c < D) {
        float4 acc = *reinterpret_cast<const float4*>(G + (size_t)r * D + c);
        for (int w = 1; w < world; ++w) {
            const float4 gv = *reinterpret_cast<const float4*>(G + (size_t)w * RS + (size_t)r * D + c);
            acc.x = __fadd_rn(acc.x, gv.x);
            acc.y = __fadd_rn(acc.y, gv.y);
            acc.z = __fadd_rn(acc.z, gv.z);
            acc.w = __fadd_rn(acc.w, gv.w);
        }
        const float b[4] = {
            __bfloat162float(__float2bfloat16_rn(acc.x)),
            __bfloat162float(__float2bfloat16_rn(acc.y)),
            __bfloat162float(__float2bfloat16_rn(acc.z)),
            __bfloat162float(__float2bfloat16_rn(acc.w)),
        };
        const __nv_bfloat16* xr = X + (size_t)r * 4 * D;
        float xv[4][4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint2 u = *reinterpret_cast<const uint2*>(xr + (size_t)t * D + c);
            const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&u);
            xv[t][0] = __bfloat162float(h[0]);
            xv[t][1] = __bfloat162float(h[1]);
            xv[t][2] = __bfloat162float(h[2]);
            xv[t][3] = __bfloat162float(h[3]);
        }
        __nv_bfloat16* orow = XOUT + (size_t)r * 4 * D;
        const float* pr = POST + (size_t)r * 4;
        const float* cr = COMB + (size_t)r * 16;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint2 ou;
            __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ou);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float xj[4] = {xv[0][j], xv[1][j], xv[2][j], xv[3][j]};
                oh[j] = __float2bfloat16_rn(tf_dsv41_hc_post_elem(cr, s, pr[s], b[j], xj));
            }
            *reinterpret_cast<uint2*>(orow + (size_t)s * D + c) = ou;
        }
    }
    tf_dsv41_pdl_launch();
}

// tf_dsv41_hc_post plus the deferred finish's collapse + RMSNorm in one pass (Triton _hc_post_only then
// _hc_finish_s with SINK deferred, the hc_dots main-stream pair): XOUT [rows, 4, D] bf16 is the post's output
// (may alias X), OUT [rows, D] bf16 = RMSNorm(sum_s PRE_IN[s] * XOUT_s, NW, eps) of the bf16-rounded post, as
// tf_dsv41_hc_post_collapse_norm_w1 computes it (the collapse in fp32 over the four streams in order, the sum
// of squares a fixed 256-thread stride + tree, rsqrtf(mean + eps)). The 4-wide packs only widen the loads:
// each element's math and the reduction order are the scalar kernel's. A row a block; D <= 8192, D % 4 == 0.
extern "C" __global__ void __launch_bounds__(256) tf_dsv41_hc_post_collapse_norm(
    const float* __restrict__ G, long long RS, int world, const __nv_bfloat16* X,
    const float* __restrict__ POST, const float* __restrict__ COMB, const float* __restrict__ PRE_IN,
    const __nv_bfloat16* NW, __nv_bfloat16* XOUT, __nv_bfloat16* OUT, float eps, int D) {
    tf_dsv41_pdl_wait();
    __shared__ float col[8192];
    __shared__ float red[256];
    const int r = blockIdx.x;
    const float* pr = POST + (size_t)r * 4;
    const float* cr = COMB + (size_t)r * 16;
    const float* pi = PRE_IN + (size_t)r * 4;
    const __nv_bfloat16* xr = X + (size_t)r * 4 * D;
    __nv_bfloat16* orow = XOUT + (size_t)r * 4 * D;
    const int D4 = D / 4;
    for (int q = threadIdx.x; q < D4; q += blockDim.x) {
        const int c = q * 4;
        float4 acc = *reinterpret_cast<const float4*>(G + (size_t)r * D + c);
        for (int w = 1; w < world; ++w) {
            const float4 gv = *reinterpret_cast<const float4*>(G + (size_t)w * RS + (size_t)r * D + c);
            acc.x = __fadd_rn(acc.x, gv.x);
            acc.y = __fadd_rn(acc.y, gv.y);
            acc.z = __fadd_rn(acc.z, gv.z);
            acc.w = __fadd_rn(acc.w, gv.w);
        }
        const float b[4] = {
            __bfloat162float(__float2bfloat16_rn(acc.x)),
            __bfloat162float(__float2bfloat16_rn(acc.y)),
            __bfloat162float(__float2bfloat16_rn(acc.z)),
            __bfloat162float(__float2bfloat16_rn(acc.w)),
        };
        float xv[4][4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint2 u = *reinterpret_cast<const uint2*>(xr + (size_t)t * D + c);
            const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&u);
            xv[t][0] = __bfloat162float(h[0]);
            xv[t][1] = __bfloat162float(h[1]);
            xv[t][2] = __bfloat162float(h[2]);
            xv[t][3] = __bfloat162float(h[3]);
        }
        float acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint2 ou;
            __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ou);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float xj[4] = {xv[0][j], xv[1][j], xv[2][j], xv[3][j]};
                const __nv_bfloat16 hnew = __float2bfloat16_rn(tf_dsv41_hc_post_elem(cr, s, pr[s], b[j], xj));
                oh[j] = hnew;
                acc4[j] += pi[s] * __bfloat162float(hnew);
            }
            *reinterpret_cast<uint2*>(orow + (size_t)s * D + c) = ou;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) col[c + j] = acc4[j];
    }
    __syncthreads();
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) ss += col[d] * col[d];
    red[threadIdx.x] = ss;
    __syncthreads();
    for (int off = (int)blockDim.x / 2; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
        __syncthreads();
    }
    const float rr = rsqrtf(red[0] / (float)D + eps);
    __nv_bfloat16* orr = OUT + (size_t)r * D;
    for (int q = threadIdx.x; q < D4; q += blockDim.x) {
        const int c = q * 4;
        const uint2 nw = *reinterpret_cast<const uint2*>(NW + c);
        const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nw);
        uint2 ou;
        __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ou);
#pragma unroll
        for (int j = 0; j < 4; ++j) oh[j] = __float2bfloat16_rn(__bfloat162float(nh[j]) * (col[c + j] * rr));
        *reinterpret_cast<uint2*>(orr + c) = ou;
    }
    tf_dsv41_pdl_launch();
}
