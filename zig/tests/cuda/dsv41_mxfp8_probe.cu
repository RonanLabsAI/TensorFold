// Build with -Izig/kernels/cuda -DTF_NATIVE_FP_DECODE -lcublasLt for sm_103a.
#include "dsv41_fp8.cu"
#include <cublasLt.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call) do { const auto status = (call); if (status != 0) { \
    std::fprintf(stderr, "%s:%d %s: %d\n", __FILE__, __LINE__, #call, int(status)); std::exit(1); \
} } while (0)

template <class T>
struct Device {
    T* ptr;
    explicit Device(size_t n) { CHECK(cudaMalloc(&ptr, n * sizeof(T))); }
    ~Device() { CHECK(cudaFree(ptr)); }
};

__device__ uint32_t hash(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}

__global__ void init(uint8_t* w, uint8_t* s, __nv_bfloat16* x, int n, int k, int seed) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size_t(n) * k; i += blockDim.x * gridDim.x) {
        const uint32_t v = hash(i + seed);
        w[i] = (v & 128) | ((v >> 8) % 120);
    }
    const int kg = k / 32;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * kg; i += blockDim.x * gridDim.x) {
        const int col = i / kg, g = i % kg;
        const uint8_t v = 117 + hash((col / 32) * kg + g + 1 + seed) % 7;
        if (col % 32 == 0) s[(col / 32) * kg + g] = v;
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < 128 * k; i += blockDim.x * gridDim.x) {
        const int v = int(hash(i + 2 + seed) % 4097) - 2048;
        x[i] = __float2bfloat16_rn((v / 1024.f) * (0.25f + 0.5f * (hash(i + 3) % 4)));
    }
}

__global__ void jitter(unsigned wait) { __nanosleep(wait); }

struct Plan {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t a{}, b{}, c{};
    cublasLtMatmulAlgo_t algo{};
    size_t work = 0;
    int sk = 0;
    bool pick(cublasLtHandle_t lt, int m, int n, int k, bool out_f32, size_t max_work,
              const uint8_t* w_scale = nullptr, const uint8_t* x_scale = nullptr) {
        CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        const auto t = CUBLAS_OP_T, normal = CUBLAS_OP_N;
        const auto in = w_scale ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
        const auto out = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
        CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)));
        CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &normal, sizeof(normal)));
        if (w_scale) {
            const auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
            CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
            CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale, sizeof(w_scale)));
            CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale, sizeof(x_scale)));
        }
        CHECK(cublasLtMatrixLayoutCreate(&a, in, k, n, k));
        CHECK(cublasLtMatrixLayoutCreate(&b, in, k, m, k));
        CHECK(cublasLtMatrixLayoutCreate(&c, out, n, m, n));
        cublasLtMatmulPreference_t pref;
        CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_work, sizeof(max_work)));
        for (const int preferred : {4, 1}) {
            if (preferred == 4 && !(n < 2048 && k >= 4096)) continue;
            const uint32_t mask = preferred == 4 ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE : CUBLASLT_REDUCTION_SCHEME_NONE;
            CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)));
            cublasLtMatmulHeuristicResult_t results[32];
            int count = 0;
            const auto status = cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, c, pref, 32, results, &count);
            if (status != CUBLAS_STATUS_SUCCESS) {
                std::printf("heuristic_status=%d ", int(status));
                continue;
            }
            for (int i = 0; i < count; ++i) {
                auto candidate = results[i].algo;
                if (results[i].state != CUBLAS_STATUS_SUCCESS) continue;
                if (preferred == 4) {
                    if (cublasLtMatmulAlgoConfigSetAttribute(&candidate, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                            &preferred, sizeof(preferred))) continue;
                    if (cublasLtMatmulAlgoConfigSetAttribute(&candidate, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                            &mask, sizeof(mask))) continue;
                }
                uint32_t red;
                int split;
                CHECK(cublasLtMatmulAlgoConfigGetAttribute(&candidate, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split), nullptr));
                CHECK(cublasLtMatmulAlgoConfigGetAttribute(&candidate, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), nullptr));
                if (red != mask || (preferred == 4 ? split != 4 : split > 1)) continue;
                cublasLtMatmulHeuristicResult_t check{};
                if (cublasLtMatmulAlgoCheck(lt, op, a, b, c, c, &candidate, &check) || check.workspaceSize > max_work) continue;
                algo = candidate; work = check.workspaceSize; sk = std::max(1, split);
                break;
            }
            if (sk) break;
        }
        CHECK(cublasLtMatmulPreferenceDestroy(pref));
        return sk != 0;
    }
    ~Plan() {
        CHECK(cublasLtMatrixLayoutDestroy(a)); CHECK(cublasLtMatrixLayoutDestroy(b));
        CHECK(cublasLtMatrixLayoutDestroy(c)); CHECK(cublasLtMatmulDescDestroy(op));
    }
    void run(cublasLtHandle_t lt, cudaStream_t stream, const void* w, const void* x, void* out, void* workspace) {
        const float one = 1.f, zero = 0.f;
        CHECK(cublasLtMatmul(lt, op, &one, w, a, x, b, &zero, out, c, out, c, &algo,
                             work ? workspace : nullptr, work, stream));
    }
};

template <class Run>
float measure(cudaStream_t stream, Run run) {
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 100; ++i) run();
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&executable, graph, 0));
    for (int i = 0; i < 3; ++i) CHECK(cudaGraphLaunch(executable, stream));
    CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < 20; ++i) CHECK(cudaGraphLaunch(executable, stream));
    CHECK(cudaEventRecord(stop, stream));
    CHECK(cudaEventSynchronize(stop));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaGraphExecDestroy(executable)); CHECK(cudaGraphDestroy(graph));
    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
    return ms / 2;
}

int main() {
    struct Shape { const char* name; int n, k; bool f32; int groups = 1; };
    constexpr Shape shapes[] = {{"wq_a", 1280, 5120, false}, {"wkv", 512, 5120, false},
        {"wq_b", 16384, 1280, false}, {"wo_a_one_group", 1024, 4096, false}, {"wo_b", 5120, 4096, true}, {"wo_a_grouped", 1024, 4096, false, 4}};
    cublasLtHandle_t lt;
    CHECK(cublasLtCreate(&lt));
    cudaStream_t stream, noise;
    CHECK(cudaStreamCreate(&stream));
    CHECK(cudaStreamCreate(&noise));
    std::printf("cuBLASLt version=%zu\n", cublasLtGetVersion());
    constexpr size_t max_work = 32 << 20;
    Device<uint8_t> workspace(max_work);
    for (const auto& s : shapes) {
        const int n = s.n, k = s.k, kg = k / 32, groups = s.groups, element = s.f32 ? 4 : 2;
        const size_t nk = size_t(n) * k;
        const int split = std::min({(960 + n / 32 - 1) / (n / 32), k / 128, 8});
        Device<uint8_t> w(groups * nk), sc(groups * nk / 1024), ws(((n + 127) / 128) * 128 * kg);
        Device<__nv_bfloat16> bw(groups * nk), x(groups * 128 * k);
        Device<uint8_t> q(128 * k), xs(128 * kg), output(groups * 128 * n * element);
        Device<float> scratch(size_t(split) * n * 128 * groups);
        Device<int> counters(groups * n / 32);
        CHECK(cudaMemset(ws.ptr, 0, ((n + 127) / 128) * 128 * kg));
        CHECK(cudaMemset(xs.ptr, 0, 128 * kg));
        CHECK(cudaMemset(counters.ptr, 0, groups * n / 32 * sizeof(int)));
        for (int g = 0; g < groups; ++g) {
            auto* wg = w.ptr + g * nk;
            auto* sg = sc.ptr + g * nk / 1024;
            init<<<1024, 256>>>(wg, sg, x.ptr + g * 128 * k, n, k, g * 163);
            tf_dsv41_fp8_dequant_bf16<<<1024, 256>>>(wg, sg, bw.ptr + g * nk, n, k);
        }
        CHECK(cudaDeviceSynchronize());
        for (int m : {8, 12, 16, 32, 64, 96, 128}) {
            Plan bf, mx;
            const bool have_bf = bf.pick(lt, m, n, k, s.f32, max_work);
            const bool have_mx = mx.pick(lt, m, n, k, s.f32, max_work, ws.ptr, xs.ptr);
            if (!have_bf) return 1;
            const int y_bytes = m * n * element;
            const auto ref = [&] {
                for (int g = 0; g < groups; ++g)
                    bf.run(lt, stream, bw.ptr + g * nk, x.ptr + g * 128 * k, output.ptr + g * y_bytes, workspace.ptr);
            };
            const auto candidate = [&] {
                const int x_blocks = (m * kg + 7) / 8;
                const int words = ((n + 127) / 128) * (kg / 4) * 32;
                const int w_blocks = (std::max(words, (128 - m) * kg) + 255) / 256;
                for (int g = 0; g < groups; ++g) {
                    tf_dsv41_prepare_mxfp8<<<x_blocks + w_blocks, 256, 0, stream>>>(x.ptr + g * 128 * k,
                        sc.ptr + g * nk / 1024, q.ptr, xs.ptr, ws.ptr, m, n, k, k);
                    mx.run(lt, stream, w.ptr + g * nk, q.ptr, output.ptr + g * y_bytes, workspace.ptr);
                }
            };
            dsv41_fp8::Fp8GArgs args{};
            args.n = groups; args.M = m;
            for (int g = 0; g < groups; ++g) {
                args.l[g] = {uint64_t(x.ptr + g * 128 * k), uint64_t(w.ptr + g * nk),
                    uint64_t(sc.ptr + g * nk / 1024), uint64_t(output.ptr + g * y_bytes),
                    uint64_t(scratch.ptr + size_t(g) * split * m * n), uint64_t(counters.ptr + g * n / 32),
                    k, n, s.f32 ? 2 : 1, k, n, split, g * n / 32 * split};
            }
            const auto native = [&] {
                const dim3 grid(groups * n / 32 * split);
                if (m <= 8) tf_dsv41_fp8_glinear_m8<<<grid, 128, 0, stream>>>(args);
                else if (m <= 16) tf_dsv41_fp8_glinear_r1<<<grid, 128, 0, stream>>>(args);
                else if (m <= 32) tf_dsv41_fp8_glinear_r2<<<grid, 128, 0, stream>>>(args);
                else tf_dsv41_fp8_glinear_r4<<<grid, 128, 0, stream>>>(args);
            };
            std::vector<uint8_t> expected(groups * y_bytes), actual(expected.size()), again(expected.size());
            const auto read = [&](auto& dst) {
                CHECK(cudaStreamSynchronize(stream));
                CHECK(cudaMemcpy(dst.data(), output.ptr, dst.size(), cudaMemcpyDeviceToHost));
            };
            ref();
            read(expected);
            if (m == 8) {
                native();
                read(actual);
                size_t diffs = 0;
                for (size_t i = 0; i < actual.size(); i += element)
                    diffs += std::memcmp(actual.data() + i, expected.data() + i, element) != 0;
                std::printf("%s M=8 native_vs_bf16_bitdiff=%zu out_of=%d\n", s.name, diffs, groups * m * n);
                continue;
            }
            if (!have_mx) {
                std::printf("%s M=%d MXFP8 no deterministic algorithm\n", s.name, m);
                continue;
            }
            candidate();
            read(actual);
            int repeat_diffs = 0;
            for (int i = 0; i < 100; ++i) {
                jitter<<<1 + i % 16, 32, 0, noise>>>(100 + i * 110);
                jitter<<<1, 32, 0, stream>>>(i * 80);
                candidate();
                read(again);
                repeat_diffs += actual != again;
            }
            CHECK(cudaStreamSynchronize(noise));
            double max_abs = 0, a2 = 0, b2 = 0, ab = 0;
            for (size_t i = 0; i < actual.size(); i += element) {
                uint32_t u = 0, v = 0;
                std::memcpy(&u, expected.data() + i, element); std::memcpy(&v, actual.data() + i, element);
                if (!s.f32) { u <<= 16; v <<= 16; }
                float a, b;
                std::memcpy(&a, &u, 4); std::memcpy(&b, &v, 4);
                if (!std::isfinite(a) || !std::isfinite(b)) return 1;
                max_abs = std::max(max_abs, double(std::abs(a - b)));
                a2 += double(a) * a; b2 += double(b) * b; ab += double(a) * b;
            }
            const auto bf_us = measure(stream, ref), mx_us = measure(stream, candidate), native_us = measure(stream, native);
            std::printf("%s M=%d BF16 %.3f us(sk=%d) MXFP8 %.3f us(sk=%d) native %.3f us max_abs %.6g cosine %.8f jitter %d/100\n",
                s.name, m, bf_us, bf.sk, mx_us, mx.sk, native_us, max_abs, ab / std::sqrt(a2 * b2), repeat_diffs);
            std::fflush(stdout);
        }
    }
    CHECK(cudaStreamDestroy(noise)); CHECK(cudaStreamDestroy(stream)); CHECK(cublasLtDestroy(lt));
}
