#pragma once
#include <cuda_bf16.h>
#include <math_constants.h>
constexpr int q4_expert_count = 256;
constexpr int q4_top = 8;

// Ties retain the lower expert index; softmax normalizes the selected logits.
// Warp-parallel top-8 selection across 32 threads (8 experts/lane), bit-exact with serial scan.
template<int fault>
__device__ __forceinline__ void route_row(const __nv_bfloat16 *logits, int *picks, __nv_bfloat16 *weights, unsigned repeat) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    if constexpr (fault != 0) {
        if (lane != 0) return;
        int ids[q4_top];
        float values[q4_top];
        for (int j = 0; j < q4_top; ++j) { values[j] = -CUDART_INF_F; ids[j] = -1; }
        for (int i = 0; i < q4_expert_count; ++i) {
            float v = __bfloat162float(logits[row * q4_expert_count + i]);
            for (int j = 0; j < q4_top; ++j)
                if (ids[j] < 0 || v > values[j] || (isnan(v) && !isnan(values[j]))) {
                    for (int k = q4_top - 1; k > j; --k) { values[k] = values[k - 1]; ids[k] = ids[k - 1]; }
                    values[j] = v; ids[j] = i; break;
                }
        }
        float hi = values[0], sum = 0;
        for (int j = 0; j < q4_top; ++j) {
            values[j] = expf(values[j] - hi);
            sum += values[j];
            if (fault == 4) sum = __bfloat162float(__float2bfloat16(sum));
        }
        for (int j = 0; j < q4_top; ++j) {
            if (fault == 3 && j == q4_top - 1) continue;
            picks[row * q4_top + j] = ids[j] + (fault == 2 ? repeat : 0);
            weights[row * q4_top + j] = __float2bfloat16(fault == 1 && !isfinite(sum) ? 0.0f : values[j] / sum);
        }
        return;
    }
    constexpr int PER = q4_expert_count / 32; // 8
    float vals[PER];
    int eids[PER];
    bool alive[PER];
#pragma unroll
    for (int s = 0; s < PER; ++s) {
        const int idx = lane + s * 32;
        vals[s] = __bfloat162float(logits[row * q4_expert_count + idx]);
        eids[s] = idx;
        alive[s] = true;
    }
    int top_id[q4_top];
    float top_val[q4_top];
#pragma unroll
    for (int j = 0; j < q4_top; ++j) {
        float bv = -CUDART_INF_F;
        int bi = -1;
#pragma unroll
        for (int s = 0; s < PER; ++s) {
            if (!alive[s]) continue;
            const float v = vals[s];
            const int id = eids[s];
            if (bi < 0 || v > bv || (isnan(v) && !isnan(bv)) || (v == bv && id < bi) || (isnan(v) && isnan(bv) && id < bi)) {
                bv = v;
                bi = id;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (oi >= 0 && (bi < 0 || ov > bv || (isnan(ov) && !isnan(bv)) || (ov == bv && oi < bi) || (isnan(ov) && isnan(bv) && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        top_id[j] = bi;
        top_val[j] = bv;
#pragma unroll
        for (int s = 0; s < PER; ++s) {
            if (eids[s] == bi) alive[s] = false;
        }
    }
    if (lane == 0) {
        float hi = top_val[0], sum = 0.0f;
#pragma unroll
        for (int j = 0; j < q4_top; ++j) {
            top_val[j] = expf(top_val[j] - hi);
            sum += top_val[j];
        }
#pragma unroll
        for (int j = 0; j < q4_top; ++j) {
            picks[row * q4_top + j] = top_id[j];
            weights[row * q4_top + j] = __float2bfloat16(top_val[j] / sum);
        }
    }
}
template<int fault>
__device__ __forceinline__ void mix_row(const __nv_bfloat16 *experts, const __nv_bfloat16 *weights,
                                  const __nv_bfloat16 *shared, const __nv_bfloat16 *gate, __nv_bfloat16 *out,
                                  unsigned d, unsigned repeat) {
    unsigned x = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (x >= d || (fault == 3 && x == d - 1))
        return;
    // Each weighted product is rounded to BF16 before the FP32 sum.
    float sum = 0;
    for (unsigned j = 0; j < q4_top; ++j) {
        unsigned slot = row * q4_top + j;
        float product = __bfloat162float(experts[slot * d + x]) * __bfloat162float(weights[slot]);
        sum += __bfloat162float(__float2bfloat16(product));
        if (fault == 4) sum = __bfloat162float(__float2bfloat16(sum));
    }
    const unsigned i = row * d + x;
    const auto g = __float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(gate[row]))));
    const auto gated = __float2bfloat16(__bfloat162float(shared[i]) * __bfloat162float(g));
    float value = __bfloat162float(__float2bfloat16(sum)) + __bfloat162float(gated);
    if (fault == 1 && !isfinite(value)) value = 0;
    if (fault == 2) value += repeat;
    out[i] = __float2bfloat16(value);
}


// Keep the production ABI; only negative-control entry points receive a repeat counter.
#define Q4_ROUTE_ARGS const __nv_bfloat16 *logits, int *picks, __nv_bfloat16 *weights
#define Q4_MIX_ARGS const __nv_bfloat16 *experts, const __nv_bfloat16 *weights, const __nv_bfloat16 *shared, const __nv_bfloat16 *gate, __nv_bfloat16 *out, unsigned d
extern "C" __global__ void __launch_bounds__(32) q4_route(Q4_ROUTE_ARGS) {
    route_row<0>(logits, picks, weights, 0);
}
extern "C" __global__ void __launch_bounds__(128) q4_mix(Q4_MIX_ARGS) {
    mix_row<0>(experts, weights, shared, gate, out, d, 0);
}
#define Q4_CONTROL(label, fault) \
extern "C" __global__ void __launch_bounds__(32) q4_route_##label(Q4_ROUTE_ARGS, unsigned repeat) { \
    route_row<fault>(logits, picks, weights, repeat); \
} \
extern "C" __global__ void __launch_bounds__(128) q4_mix_##label(Q4_MIX_ARGS, unsigned repeat) { \
    mix_row<fault>(experts, weights, shared, gate, out, d, repeat); \
}
Q4_CONTROL(bad_nan, 1)
Q4_CONTROL(bad_repeat, 2)
Q4_CONTROL(bad_tail, 3)
Q4_CONTROL(bad_sums, 4)
#undef Q4_CONTROL
#undef Q4_ROUTE_ARGS
#undef Q4_MIX_ARGS
