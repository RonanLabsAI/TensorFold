// Build with -Izig/kernels/cuda -DTF_NATIVE_FP_DECODE for sm_103a.
#include "dsv41_fp8.cu"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using dsv41_fp8::Fp8GArgs;
#define CUDA(call) do { const auto status = (call); if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(status)); std::exit(1); \
} } while (0)

template <class T>
struct Device {
    T* ptr;
    explicit Device(size_t n) { CUDA(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Device() { CUDA(cudaFree(ptr)); }
};

__device__ uint32_t hash(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}

__global__ void init(void* weights, size_t elements, uint8_t* scales, size_t n_scales,
                     __nv_bfloat16* x, int nx, bool bf16) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < elements; i += blockDim.x * gridDim.x) {
        const uint32_t v = hash(i);
        if (bf16) static_cast<__nv_bfloat16*>(weights)[i] = __float2bfloat16_rn((int(v % 2049) - 1024) / 4096.f);
        else static_cast<uint8_t*>(weights)[i] = (v & 128) | ((v >> 8) % 120);
    }
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_scales; i += blockDim.x * gridDim.x)
        scales[i] = 117 + hash(i + 1) % 7;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nx; i += blockDim.x * gridDim.x)
        x[i] = __float2bfloat16_rn((int(hash(i + 2) % 2049) - 1024) / 512.f);
}

struct Shape {
    const char* name;
    int k, n, groups, dtype;
    bool bf16, rope;
};

template <class Launch>
float measure(cudaStream_t stream, int copies, Launch launch) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    const int nodes = copies * std::max(1, 120 / copies);
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < nodes; ++i) launch(i % copies);
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, 0));
    for (int i = 0; i < 3; ++i) CUDA(cudaGraphLaunch(exec, stream));
    float best = INFINITY;
    for (int round = 0; round < 5; ++round) {
        CUDA(cudaEventRecord(start, stream));
        for (int i = 0; i < 6; ++i) CUDA(cudaGraphLaunch(exec, stream));
        CUDA(cudaEventRecord(stop, stream));
        CUDA(cudaEventSynchronize(stop));
        float ms;
        CUDA(cudaEventElapsedTime(&ms, start, stop));
        best = std::min(best, ms * 1000 / (6 * nodes));
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    CUDA(cudaGraphExecDestroy(exec));
    CUDA(cudaGraphDestroy(graph));
    return best;
}

// The scalar warp prototype uses the same workspace and a fixed split-K reduction.
namespace dsv41_fp8 {
// Each half-warp reads one output's K slice in aligned 128-bit chunks. Each warp reduces a pair so the
// same epilogue can rotate adjacent columns. Four CTAs cover the original 32-column split-K counter tile.
__device__ __forceinline__ float2 unpack_bf16(uint32_t packed) {
    return make_float2(__uint_as_float(packed << 16), __uint_as_float(packed & 0xffff0000u));
}

template <int ROWS, bool FP8>
__device__ __forceinline__ void gemv_tile(const Fp8GLayer& L, int M, int col, int split, int start, int end) {
    constexpr int values = FP8 ? 16 : 8;
    const int lane = threadIdx.x & 31;
    const int n = col + (lane >> 4);
    const uint4* w = reinterpret_cast<const uint4*>(L.W) + (size_t)n * (L.K / values);
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(L.x);
    const uint8_t* scale = FP8 ? reinterpret_cast<const uint8_t*>(L.S) + (size_t)(n >> 5) * (L.K / 32) : nullptr;
    float sum[ROWS] = {};
    float odd[ROWS] = {};
    for (int i = start / values + (lane & 15); i < end / values; i += 16) {
        const uint4 raw = ld_stream_u4(w + i);
        uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        float2 weights[values / 2];
        if constexpr (FP8) {
            const auto sc = ue8m0_to_bf16x2(__ldg(scale + (i >> 1)));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                weights[2 * j] = unpack_bf16(mul2(e4m3x2_to_bf16x2(words[j]), sc));
                weights[2 * j + 1] = unpack_bf16(mul2(e4m3x2_to_bf16x2(words[j] >> 16), sc));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) weights[j] = unpack_bf16(words[j]);
        }
#pragma unroll
        for (int row = 0; row < ROWS; ++row) {
            if (row >= M) break;
            const auto* in = reinterpret_cast<const uint4*>(x + (size_t)row * L.ldx) + i * (values / 8);
#pragma unroll
            for (int v = 0; v < values / 8; ++v) {
                const uint4 xv = __ldg(in + v);
                const uint32_t parts[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 a = unpack_bf16(parts[j]);
                    sum[row] = __fmaf_rn(a.x, weights[4 * v + j].x, sum[row]);
                    odd[row] = __fmaf_rn(a.y, weights[4 * v + j].y, odd[row]);
                }
            }
        }
    }
#pragma unroll
    for (int row = 0; row < ROWS; ++row) {
        if (row >= M) break;
        float v = sum[row] + odd[row];
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off, 16);
        const float partner = __shfl_sync(0xffffffffu, v, 16);
        if (!lane) {
            if (L.SK == 1) store_pair(L, row, col, v, partner);
            else st_cg_f2(reinterpret_cast<float*>(L.Z) + ((size_t)split * M + row) * L.N + col, v, partner);
        }
    }
}

template <int ROWS>
__device__ __forceinline__ void gemv_body(const Fp8GArgs& A) {
    const int bid = blockIdx.x / 4;
    int li = A.n - 1;
#pragma unroll
    for (int i = 0; i < GMAX; ++i) {
        if (i + 1 < A.n && bid < A.l[i + 1].first) {
            li = i;
            break;
        }
    }
    const Fp8GLayer& L = A.l[li];
    const int local = bid - L.first;
    const int nb = local / L.SK, split = local % L.SK;
    const int col = nb * BN + (blockIdx.x % 4) * 8 + (threadIdx.x >> 5) * 2;
    const int kg = L.K / 128;
    const int start = (kg * split / L.SK) * 128, end = (kg * (split + 1) / L.SK) * 128;
    if (L.S) gemv_tile<ROWS, true>(L, A.M, col, split, start, end);
    else gemv_tile<ROWS, false>(L, A.M, col, split, start, end);
    if (L.SK == 1) return;

    __shared__ bool last;
    int* counter = reinterpret_cast<int*>(L.counters) + nb;
    fence_acq_rel_gpu();
    __syncthreads();
    if (!threadIdx.x) last = atomic_add_acq_rel_gpu(counter, 1) == 4 * L.SK - 1;
    __syncthreads();
    if (!last) return;
    fence_acq_rel_gpu();
    const int c = nb * BN + 2 * (threadIdx.x % 16);
    const size_t stride = (size_t)A.M * L.N;
    for (int row = threadIdx.x / 16; row < A.M; row += 8) {
        const float* p = reinterpret_cast<const float*>(L.Z) + (size_t)row * L.N + c;
        float a = 0.f, b = 0.f;
        for (int s = 0; s < L.SK; ++s) {
            const float2 v = ld_cg_f2(p + s * stride);
            a += v.x;
            b += v.y;
        }
        store_pair(L, row, c, a, b);
    }
    __syncthreads();
    if (!threadIdx.x) st_release_i32(counter, 0);
}

}  // namespace dsv41_fp8

extern "C" __global__ void __launch_bounds__(128) tf_dsv41_fp8_gemv(dsv41_fp8::Fp8GArgs args) {
    dsv41_fp8::pdl_wait();
    if (args.M == 1) dsv41_fp8::gemv_body<1>(args);
    else if (args.M == 2) dsv41_fp8::gemv_body<2>(args);
    else if (args.M <= 4) dsv41_fp8::gemv_body<4>(args);
    else dsv41_fp8::gemv_body<8>(args);
    dsv41_fp8::pdl_launch();
}

int main(int argc, char** argv) {
    const bool scalar = std::getenv("GEMV_SCALAR") != nullptr;
    constexpr Shape shapes[] = {
        {"wq_a", 5120, 1280, 1, 1, false, false},
        {"wkv", 5120, 512, 1, 1, false, false},
        {"wq_b", 1280, 16384, 1, 1, false, true},
        {"wo_a", 4096, 1024, 4, 1, false, false},
        {"wo_b", 4096, 5120, 1, 2, false, false},
        {"head", 5120, 64640, 1, 2, true, false},
    };
    cudaStream_t stream;
    CUDA(cudaStreamCreate(&stream));
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    for (const auto& s : shapes) {
        if (argc > 1 && std::strcmp(argv[1], s.name)) continue;
        const int ldx = s.groups * s.k, ldy = s.groups * s.n, element = s.dtype == 2 ? 4 : 2;
        const size_t n_weights = size_t(s.groups) * s.k * s.n;
        const size_t weight_bytes = n_weights * (s.bf16 ? 2 : 1);
        const size_t n_scales = s.bf16 ? 0 : n_weights / 1024;
        const int copies = int((256ul * 1024 * 1024 + weight_bytes - 1) / weight_bytes);
        const int sk = std::min({(960 + s.n / 32 - 1) / (s.n / 32), s.k / 128, 8});
        Device<uint8_t> weights(copies * weight_bytes), scales(std::max<size_t>(1, copies * n_scales));
        Device<__nv_bfloat16> x(8 * ldx);
        Device<uint8_t> y(8 * ldy * element);
        Device<float> scratch(size_t(sk) * 8 * ldy), cos(8 * 32), sin(8 * 32);
        Device<int> counter(s.groups * s.n / 32);
        Device<int64_t> pos(8);
        init<<<1024, 256>>>(weights.ptr, copies * n_weights, scales.ptr, copies * n_scales, x.ptr, 8 * ldx, s.bf16);
        CUDA(cudaMemset(counter.ptr, 0, s.groups * s.n / 32 * sizeof(int)));
        float cosine[8 * 32], sine[8 * 32];
        int64_t positions[8];
        for (int i = 0; i < 8; ++i) positions[i] = i;
        for (int i = 0; i < 8 * 32; ++i) {
            cosine[i] = std::cos(i * .2f); sine[i] = std::sin(i * .2f);
        }
        CUDA(cudaMemcpy(cos.ptr, cosine, sizeof(cosine), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(sin.ptr, sine, sizeof(sine), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(pos.ptr, positions, sizeof(positions), cudaMemcpyHostToDevice));
        CUDA(cudaDeviceSynchronize());
        const auto launch = [&](int m, int row, int copy, bool next) {
            const int per_group = s.n / 32 * sk;
            Fp8GArgs a{};
            a.n = s.groups;
            a.M = m;
            for (int i = 0; i < s.groups; ++i) {
                auto& l = a.l[i];
                l.x = uint64_t(x.ptr + row * ldx + i * s.k);
                l.W = uint64_t(weights.ptr + (copy * weight_bytes) + i * (weight_bytes / s.groups));
                l.S = s.bf16 ? 0 : uint64_t(scales.ptr + copy * n_scales + i * (n_scales / s.groups));
                l.y = uint64_t(y.ptr + i * s.n * element);
                l.Z = uint64_t(scratch.ptr + i * sk * m * s.n);
                l.counters = uint64_t(counter.ptr + i * s.n / 32);
                l.ldx = ldx; l.ldy = ldy; l.y_dtype = s.dtype; l.K = s.k; l.N = s.n; l.SK = sk;
                l.first = i * per_group;
                if (s.rope) {
                    l.rcos = uint64_t(cos.ptr); l.rsin = uint64_t(sin.ptr); l.rpos = uint64_t(pos.ptr + row);
                    l.rhd = 512; l.rrd = 64;
                }
            }
            cudaLaunchConfig_t config{dim3(s.groups * per_group), dim3(128), 0, stream, &attr, 1};
            if (next && scalar) {
                config.gridDim.x *= 4;
                CUDA(cudaLaunchKernelEx(&config, tf_dsv41_fp8_gemv, a));
                return;
            }
            if (next && !s.bf16) {
                CUDA(cudaLaunchKernelEx(&config, tf_dsv41_fp8_glinear_m8_fixed, a));
                return;
            }
            if (next) {
                CUDA(cudaLaunchKernelEx(&config, tf_dsv41_fp8_glinear_m8_stream, a));
                return;
            }
            CUDA(cudaLaunchKernelEx(&config, tf_dsv41_fp8_glinear_m8, a));
        };
        for (int m = 1; m <= 8; ++m) {
            if (const auto* only = std::getenv("GEMV_M"); only && m != std::atoi(only)) continue;
            const float baseline = measure(stream, copies, [&](int i) { launch(m, 0, i, false); });
            std::printf("%-5s M=%d baseline %.3f us %.3f TB/s", s.name, m, baseline, weight_bytes / (baseline * 1e6));
            const float after = measure(stream, copies, [&](int i) { launch(m, 0, i, true); });
            std::printf(" candidate %.3f us %.3f TB/s", after, weight_bytes / (after * 1e6));
            const size_t row_bytes = ldy * element;
            std::vector<uint8_t> batch(m * row_bytes), test(m * row_bytes), reference(m * row_bytes);
            const auto read = [&](auto& dst) {
                CUDA(cudaStreamSynchronize(stream));
                CUDA(cudaMemcpy(dst.data(), y.ptr, dst.size(), cudaMemcpyDeviceToHost));
            };
            launch(m, 0, 0, false);
            read(reference);
            launch(m, 0, 0, true);
            read(batch);
            for (int r = 0; r < m; ++r) {
                launch(1, r, 0, true);
                CUDA(cudaStreamSynchronize(stream));
                CUDA(cudaMemcpy(test.data(), y.ptr, row_bytes, cudaMemcpyDeviceToHost));
                if (std::memcmp(test.data(), batch.data() + r * row_bytes, row_bytes)) {
                    std::fprintf(stderr, "row invariance failure: %s M=%d row=%d\n", s.name, m, r);
                    return 1;
                }
            }
            for (int i = 0; i < 50; ++i) {
                launch(m, 0, 0, true);
                read(test);
                if (test != batch) {
                    std::fprintf(stderr, "repeatability failure: %s M=%d iteration=%d\n", s.name, m, i);
                    return 1;
                }
            }
            size_t differences = 0;
            double max_abs = 0, dot = 0, square_a = 0, square_b = 0;
            for (size_t i = 0; i < batch.size(); i += element) {
                differences += std::memcmp(batch.data() + i, reference.data() + i, element) != 0;
                float a, b;
                if (element == 2) {
                    uint32_t u = 0, v = 0;
                    std::memcpy(&u, batch.data() + i, 2); std::memcpy(&v, reference.data() + i, 2);
                    u <<= 16; v <<= 16;
                    std::memcpy(&a, &u, 4); std::memcpy(&b, &v, 4);
                } else {
                    std::memcpy(&a, batch.data() + i, 4); std::memcpy(&b, reference.data() + i, 4);
                }
                max_abs = std::max(max_abs, double(std::abs(a - b)));
                dot += double(a) * b; square_a += double(a) * a; square_b += double(b) * b;
            }
            std::printf(" row/repeat 0/0 baseline_diff=%zu max_abs=%.6g cosine=%.9f",
                        differences, max_abs, dot / std::sqrt(square_a * square_b));
            if (!scalar && differences != 0) {
                std::fprintf(stderr, "streaming output changed: %s M=%d\n", s.name, m);
                return 1;
            }
            std::puts("");
            std::fflush(stdout);
        }
    }
    CUDA(cudaStreamDestroy(stream));
}
