// Build with -Izig/kernels/cuda -DTF_NATIVE_FP_DECODE -lcublasLt for sm_103a.
#define main phase_a_mxfp8_main
#include "dsv41_mxfp8_probe.cu"
#undef main
#include <memory>

struct Projection {
    const char* name;
    int n, k, groups;
    bool f32;
};

static Mxfp8Prepare preparation(const __nv_bfloat16* x, const uint8_t* s, uint8_t* q, uint8_t* xs,
                                uint8_t* ws, int m, int n, int k, int ldx, int& blocks, bool pack_x = true) {
    const int kg = k / 32;
    const int x_blocks = pack_x ? (m * kg + 63) / 64 : 0;
    const int pad_words = pack_x ? ((m + 127) / 128 * 128 - m) * kg / 4 : 0;
    const int w_blocks = (std::max((n + 127) / 128 * 128 * kg / 16, pad_words) + 255) / 256;
    const int first = blocks;
    blocks += x_blocks + w_blocks;
    return {x, s, q, xs, ws, m, n, k, ldx, first, x_blocks};
}

static void pack(cudaStream_t stream, const Mxfp8PrepareGroup& prep, int blocks) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    const cudaLaunchConfig_t cfg{dim3(blocks), dim3(256), 0, stream, &attr, 1};
    CHECK(cudaLaunchKernelEx(&cfg, tf_dsv41_prepare_mxfp8_group, prep));
}

template<class T>
static void read(cudaStream_t stream, std::vector<T>& out, const T* src) {
    CHECK(cudaStreamSynchronize(stream));
    CHECK(cudaMemcpy(out.data(), src, out.size() * sizeof(T), cudaMemcpyDeviceToHost));
}

static bool select_plan(Plan& p, cublasLtHandle_t lt, int m, int n, int k, bool out_f32, size_t max_work,
          const uint8_t* w_scale = nullptr, const uint8_t* x_scale = nullptr) {
    auto& [op, a, b, c, algo, work, sk] = p;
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
        if (preferred == 4 && (!w_scale || m > 128 || n >= 2048 || k < 4096)) continue;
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

static int probe_batch(cublasLtHandle_t lt, cudaStream_t stream, cudaStream_t noise, const Projection& s,
                       int m, Mxfp8PrepareGroup prep, int blocks, Mxfp8GroupMeta* meta, uint8_t* work,
                       size_t bytes, const std::vector<uint8_t>& expected, std::vector<uint8_t>& full, bool timing,
                       const std::vector<std::unique_ptr<Device<uint8_t>>>& disjoint) {
    const auto& first = prep.calls[0];
    cublasLtMatmulDesc_t op;
    CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const auto trans = CUBLAS_OP_T;
    const auto mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    const void* ws = meta ? static_cast<const void*>(meta->ws) : first.ws;
    const void* xs = meta ? static_cast<const void*>(meta->xs) : first.xs;
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)));
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)));
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ws, sizeof(ws)));
    CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xs, sizeof(xs)));
    cublasLtMatrixLayout_t a, b, c;
    if (meta) {
        prep.meta = meta;
        for (int g = 0; g < s.groups; ++g) {
            prep.calls[g].w = disjoint[g]->ptr;
            prep.calls[g].y = static_cast<uint8_t*>(first.y) + g * s.n * 2;
            prep.calls[g].ldo = s.groups * s.n;
        }
        CHECK(cublasLtGroupedMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, s.groups, meta->k, meta->n, meta->k));
        CHECK(cublasLtGroupedMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, s.groups, meta->k, meta->m, meta->k));
        CHECK(cublasLtGroupedMatrixLayoutCreate(&c, CUDA_R_16BF, s.groups, meta->n, meta->m, meta->ldo));
    } else {
        CHECK(cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, s.k, s.n, s.k));
        CHECK(cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, s.k, m, s.k));
        CHECK(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, s.n, m, s.n));
        const int64_t strides[] = {int64_t(s.k) * s.n, int64_t(s.k) * m, int64_t(s.n) * m};
        cublasLtMatrixLayout_t layouts[] = {a, b, c};
        for (int i = 0; i < 3; ++i) {
            CHECK(cublasLtMatrixLayoutSetAttribute(layouts[i], CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &s.groups, sizeof(s.groups)));
            CHECK(cublasLtMatrixLayoutSetAttribute(layouts[i], CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &strides[i], sizeof(strides[i])));
        }
    }
    cublasLtMatmulPreference_t pref;
    CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)));
    const uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_NONE;
    CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &reduction, sizeof(reduction)));
    cublasLtMatmulHeuristicResult_t result[32];
    int count = 0;
    const auto status = cublasLtMatmulAlgoGetHeuristic(lt, op, a, b, c, c, pref, 32, result, &count);
    std::printf(" %s_status=%d algorithms=%d", meta ? "grouped" : "strided_batch", int(status), count);
    int failures = 0;
    for (int i = 0; i < count; ++i) {
        int split = 0;
        uint32_t red = 0;
        CHECK(cublasLtMatmulAlgoConfigGetAttribute(&result[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split), nullptr));
        CHECK(cublasLtMatmulAlgoConfigGetAttribute(&result[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red), nullptr));
        if (split > 1 || red || result[i].state != CUBLAS_STATUS_SUCCESS) continue;
        const float one = 1, zero = 0;
        const void* w = meta ? static_cast<const void*>(meta->w) : first.w;
        const void* x = meta ? static_cast<const void*>(meta->x) : first.q;
        const void* out = meta ? static_cast<const void*>(meta->out) : first.y;
        const auto run = [&] {
            pack(stream, prep, blocks);
            return cublasLtMatmul(lt, op, &one, w, a, x, b, &zero, out, c, const_cast<void*>(out), c,
                                  &result[i].algo, work, result[i].workspaceSize, stream);
        };
        const auto rc = run();
        if (rc != CUBLAS_STATUS_SUCCESS) { std::printf(" run_status=%d", int(rc)); continue; }
        auto* y = static_cast<uint8_t*>(first.y);
        std::vector<uint8_t> actual(expected.size()), trial(expected.size());
        read(stream, actual, y);
        double max_abs = 0;
        for (int g = 0; g < s.groups; ++g) {
            for (int row = 0; row < m; ++row) {
                for (int col = 0; col < s.n; ++col) {
                    const size_t index = meta ? (row * s.groups + g) * s.n + col : (g * m + row) * s.n + col;
                    uint16_t lhs, rhs;
                    std::memcpy(&lhs, actual.data() + 2 * index, 2);
                    std::memcpy(&rhs, expected.data() + 2 * ((g * m + row) * s.n + col), 2);
                    const float diff = std::fabs(__bfloat162float(__ushort_as_bfloat16(lhs)) -
                                                 __bfloat162float(__ushort_as_bfloat16(rhs)));
                    if (!std::isfinite(diff)) return 1;
                    max_abs = std::max(max_abs, double(diff));
                }
            }
        }
        if (m == 128) full = actual;
        int cross_m = 0, repeat = 0;
        if (!full.empty()) {
            const int spans = meta ? 1 : s.groups, width = meta ? s.n * s.groups : s.n;
            for (int g = 0; g < spans; ++g)
                for (int j = 0; j < m * width; ++j)
                    cross_m += std::memcmp(actual.data() + 2 * (g * m * width + j),
                                           full.data() + 2 * (g * 128 * width + j), 2) != 0;
        }
        for (int j = 0; timing && j < 50; ++j) {
            jitter<<<1 + j % 16, 32, 0, noise>>>(100 + j * 110);
            jitter<<<1, 32, 0, stream>>>(j * 80);
            CHECK(run());
            read(stream, trial, y);
            repeat += trial != actual;
        }
        CHECK(cudaStreamSynchronize(noise));
        if (timing)
            std::printf(" %s_us=%.3f max_abs=%.6g jitter=%d/50", meta ? "grouped" : "strided",
                        measure(stream, [&] { CHECK(run()); }), max_abs, repeat);
        std::printf(" cross_m_diff=%d", cross_m);
        failures = repeat + cross_m;
        break;
    }
    CHECK(cublasLtMatmulPreferenceDestroy(pref));
    CHECK(cublasLtMatrixLayoutDestroy(c));
    CHECK(cublasLtMatrixLayoutDestroy(b));
    CHECK(cublasLtMatrixLayoutDestroy(a));
    CHECK(cublasLtMatmulDescDestroy(op));
    return failures;
}

static int reuse_case(cublasLtHandle_t lt, cudaStream_t stream, uint8_t* work, size_t bytes,
                      bool shared, int m) {
    constexpr int k = 5120, kg = k / 32;
    const int n[] = {shared ? 2304 : 1280, shared ? 2304 : 512};
    const int padded = (m + 127) / 128 * 128;
    const size_t weights = size_t(n[0] + n[1]) * k;
    Device<uint8_t> w(weights), sc(weights / 1024), ws((n[0] + n[1]) * kg);
    Device<__nv_bfloat16> x(padded * k), y((n[0] + n[1]) * m);
    Device<uint8_t> q(2 * padded * k), xs(2 * padded * kg);
    for (int r = 0; r < padded; r += 128) {
        init<<<512, 256>>>(w.ptr + n[1] * k, sc.ptr + n[1] * k / 1024, x.ptr + r * k, n[0], k, r + 31);
        init<<<512, 256>>>(w.ptr, sc.ptr, x.ptr + r * k, n[1], k, r + 17);
    }
    CHECK(cudaDeviceSynchronize());
    Plan first, next, reuse;
    if (!select_plan(first, lt, m, n[0], k, false, bytes, ws.ptr, xs.ptr) ||
        !select_plan(next, lt, m, n[1], k, false, bytes, ws.ptr + n[0] * kg, xs.ptr + padded * kg) ||
        !select_plan(reuse, lt, m, n[1], k, false, bytes, ws.ptr + n[0] * kg, xs.ptr)) return 1;
    const auto run = [&](bool reuse_input, bool same_launch) {
        Mxfp8PrepareGroup both{};
        both.count = 2;
        int blocks = 0;
        both.calls[0] = preparation(x.ptr, sc.ptr + n[1] * k / 1024, q.ptr, xs.ptr,
                                    ws.ptr, m, n[0], k, k, blocks);
        auto* q2 = reuse_input ? q.ptr : q.ptr + padded * k;
        auto* xs2 = reuse_input ? xs.ptr : xs.ptr + padded * kg;
        both.calls[1] = preparation(x.ptr, sc.ptr, q2, xs2, ws.ptr + n[0] * kg, m, n[1], k, k, blocks, !reuse_input);
        if (same_launch) pack(stream, both, blocks);
        else {
            Mxfp8PrepareGroup one{};
            one.count = 1;
            one.calls[0] = both.calls[0];
            pack(stream, one, both.calls[1].first);
        }
        first.run(lt, stream, w.ptr + n[1] * k, q.ptr, y.ptr, work);
        if (!same_launch) {
            Mxfp8PrepareGroup one{};
            one.count = 1;
            one.calls[0] = both.calls[1];
            one.calls[0].first = 0;
            pack(stream, one, blocks - both.calls[1].first);
        }
        (reuse_input ? reuse : next).run(lt, stream, w.ptr, q2, y.ptr + m * n[0], work);
    };
    std::vector<uint16_t> expected((n[0] + n[1]) * m), actual(expected.size());
    run(false, false);
    read(stream, expected, reinterpret_cast<const uint16_t*>(y.ptr));
    run(true, true);
    read(stream, actual, reinterpret_cast<const uint16_t*>(y.ptr));
    int diffs = expected != actual;
    run(true, false);
    read(stream, actual, reinterpret_cast<const uint16_t*>(y.ptr));
    diffs += expected != actual;
    const float repack = measure(stream, [&] { run(false, false); });
    const float separate = measure(stream, [&] { run(true, false); });
    const float together = measure(stream, [&] { run(true, true); });
    std::printf("reuse %s M=%d repack_us=%.3f separate_us=%.3f combined_us=%.3f diff=%d/2\n",
                shared ? "sh_w1+sh_w3" : "wq_a+wkv", m, repack, separate, together, diffs);
    return diffs;
}

int main(int argc, char** argv) {
    constexpr Projection shapes[] = {
        {"wq_a", 1280, 5120, 1, false}, {"wkv", 512, 5120, 1, false}, {"wq_b", 32768, 1280, 1, false},
        {"wo_a4", 1024, 4096, 4, false}, {"wo_a8", 1024, 4096, 8, false}, {"wo_b", 5120, 8192, 1, true},
        {"sh_w1", 2304, 5120, 1, false}, {"sh_w3", 2304, 5120, 1, false}, {"sh_w2", 5120, 2304, 1, true},
        {"wo_a_one", 1024, 4096, 1, false},
    };
    const bool prefill = argc > 1 && (std::strcmp(argv[1], "prefill") == 0 || std::strcmp(argv[1], "long") == 0);
    const bool exhaustive = argc > 1 && std::strcmp(argv[1], "check") == 0;
    const bool large = argc > 1 && std::strcmp(argv[1], "long") == 0;
    std::vector<int> rows = prefill ? std::vector<int>{256, 512, 1024, 1664} : std::vector<int>{128, 12, 16, 32, 64, 96};
    if (exhaustive) {
        rows = {128};
        for (int m = 12; m < 128; ++m) rows.push_back(m);
    }
    if (large) rows = {2048, 4096, 8192};
    const int max_rows = large ? 8192 : prefill ? 1664 : 128;
    constexpr size_t work_bytes = 32 << 20;
    cublasLtHandle_t lt;
    CHECK(cublasLtCreate(&lt));
    cudaStream_t stream, noise;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(cudaStreamCreateWithFlags(&noise, cudaStreamNonBlocking));
    std::printf("cuBLASLt version=%zu\n", cublasLtGetVersion());
    Device<uint8_t> work(work_bytes);
    if (argc > 1 && std::strcmp(argv[1], "reuse") == 0) {
        for (const bool shared : {false, true})
            for (const int m : {12, 16, 32, 64, 128, 256, 512, 1024, 1664})
                if (reuse_case(lt, stream, work.ptr, work_bytes, shared, m)) return 1;
        CHECK(cudaStreamDestroy(noise));
        CHECK(cudaStreamDestroy(stream));
        CHECK(cublasLtDestroy(lt));
        return 0;
    }
    for (const auto& s : shapes) {
        if (argc > 2 && std::strcmp(s.name, argv[2]) != 0) continue;
        if (prefill && s.groups > 1) continue;
        const int n = s.n, k = s.k, kg = k / 32, groups = s.groups, eb = s.f32 ? 4 : 2;
        const size_t nk = size_t(n) * k, wsb = (n + 127) / 128 * 128 * kg;
        const int sk = std::min({(960 + n / 32 - 1) / (n / 32), k / 128, 8});
        Device<uint8_t> w(groups * nk), sc(groups * nk / 1024), ws(groups * wsb);
        Device<__nv_bfloat16> bw(nk), x(groups * max_rows * k);
        Device<uint8_t> q(groups * max_rows * k), xs(groups * max_rows * kg), y(size_t(groups) * max_rows * n * eb);
        Device<float> split(size_t(groups) * sk * 128 * n);
        Device<int> counters(groups * n / 32);
        CHECK(cudaMemset(counters.ptr, 0, groups * n / 32 * sizeof(int)));
        for (int g = 0; g < groups; ++g) {
            init<<<1024, 256>>>(w.ptr + g * nk, sc.ptr + g * nk / 1024, x.ptr + size_t(g * max_rows) * k, n, k, 163 * g);
            for (int r = 128; r < max_rows; r += 128)
                init<<<512, 256>>>(w.ptr + g * nk, sc.ptr + g * nk / 1024,
                    x.ptr + size_t(g * max_rows + r) * k, 0, k, 163 * g + r);
        }
        CHECK(cudaDeviceSynchronize());
        std::vector<std::unique_ptr<Device<uint8_t>>> disjoint;
        if (groups > 1) {
            for (int g = 0; g < groups; ++g) {
                disjoint.push_back(std::make_unique<Device<uint8_t>>(nk));
                CHECK(cudaMemcpy(disjoint.back()->ptr, w.ptr + g * nk, nk, cudaMemcpyDeviceToDevice));
            }
        }
        std::vector<uint8_t> full, strided_full, grouped_full;
        Device<Mxfp8GroupMeta> meta(1);
        for (const int m : rows) {
            const int y_bytes = m * n * eb, q_stride = m * k;
            auto* mx_out = y.ptr;
            const size_t x_stride = size_t(max_rows) * k;
            Plan bf;
            if (prefill && !select_plan(bf, lt, m, n, k, s.f32, work_bytes)) return 1;
            Mxfp8PrepareGroup prep{};
            prep.count = groups;
            int blocks = 0;
            std::vector<Plan> plans(groups);
            bool available = true;
            for (int g = 0; g < groups; ++g) {
                auto* ws_g = ws.ptr + g * wsb;
                auto* xs_g = xs.ptr + g * max_rows * kg;
                prep.calls[g] = preparation(x.ptr + g * x_stride, sc.ptr + g * nk / 1024,
                                              q.ptr + g * q_stride, xs_g, ws_g, m, n, k, k, blocks);
                prep.calls[g].w = w.ptr + g * nk;
                prep.calls[g].y = y.ptr + g * y_bytes;
                prep.calls[g].ldo = n;
                available &= select_plan(plans[g], lt, m, n, k, s.f32, work_bytes, ws_g, xs_g);
            }
            if (!available) {
                std::printf("%s M=%d no deterministic MXFP8 heuristic\n", s.name, m);
                if (exhaustive) return 1;
                continue;
            }
            const auto baseline = [&] {
                if (prefill) {
                    const int grid = std::min<size_t>((nk / 8 + 255) / 256, 65535);
                    tf_dsv41_fp8_dequant_bf16<<<grid, 256, 0, stream>>>(w.ptr, sc.ptr, bw.ptr, n, k);
                    bf.run(lt, stream, bw.ptr, x.ptr, y.ptr, work.ptr);
                    return;
                }
                dsv41_fp8::Fp8GArgs args{};
                args.n = groups; args.M = m;
                for (int g = 0; g < groups; ++g)
                    args.l[g] = {uint64_t(x.ptr + g * x_stride), uint64_t(w.ptr + g * nk),
                        uint64_t(sc.ptr + g * nk / 1024), uint64_t(y.ptr + g * y_bytes),
                        uint64_t(split.ptr + size_t(g) * sk * m * n), uint64_t(counters.ptr + g * n / 32),
                        k, n, s.f32 ? 2 : 1, k, n, sk, g * n / 32 * sk};
                const int grid = groups * n / 32 * sk;
                if (m <= 16) tf_dsv41_fp8_glinear_r1<<<grid, 128, 0, stream>>>(args);
                else if (m <= 32) tf_dsv41_fp8_glinear_r2<<<grid, 128, 0, stream>>>(args);
                else tf_dsv41_fp8_glinear_r4<<<grid, 128, 0, stream>>>(args);
            };
            const auto matmuls = [&] {
                for (int g = 0; g < groups; ++g)
                    plans[g].run(lt, stream, w.ptr + g * nk, q.ptr + g * q_stride, mx_out + g * y_bytes, work.ptr);
            };
            const auto candidate = [&] { pack(stream, prep, blocks); matmuls(); };
            const auto legacy = [&] {
                const int x_blocks = (m * kg + 7) / 8;
                const int w_blocks = (std::max<int>(wsb / 16, (128 - m) * kg) + 255) / 256;
                for (int g = 0; g < groups; ++g) {
                    tf_dsv41_prepare_mxfp8<<<x_blocks + w_blocks, 256, 0, stream>>>(x.ptr + g * x_stride,
                        sc.ptr + g * nk / 1024, q.ptr + g * q_stride, xs.ptr + g * max_rows * kg, ws.ptr + g * wsb, m, n, k, k);
                    plans[g].run(lt, stream, w.ptr + g * nk, q.ptr + g * q_stride, y.ptr + g * y_bytes, work.ptr);
                }
            };
            std::vector<uint8_t> actual(groups * y_bytes), trial(actual.size());
            candidate();
            read(stream, actual, y.ptr);
            int jitter_diffs = 0, cross_m_diffs = 0, legacy_diffs = 0;
            for (int i = 0; !exhaustive && i < 50; ++i) {
                jitter<<<1 + i % 16, 32, 0, noise>>>(100 + i * 110);
                jitter<<<1, 32, 0, stream>>>(i * 80);
                candidate();
                read(stream, trial, y.ptr);
                jitter_diffs += trial != actual;
            }
            CHECK(cudaStreamSynchronize(noise));
            if (!prefill) {
                if (m == 128) full = actual;
                else if (!full.empty()) {
                    for (int g = 0; g < groups; ++g)
                        for (size_t j = 0; j < size_t(y_bytes); j += eb)
                            cross_m_diffs += std::memcmp(actual.data() + g * y_bytes + j,
                                                         full.data() + g * max_rows * n * eb + j, eb) != 0;
                }
                if (!exhaustive) {
                    legacy();
                    read(stream, trial, y.ptr);
                    for (size_t j = 0; j < actual.size(); j += eb)
                        legacy_diffs += std::memcmp(actual.data() + j, trial.data() + j, eb) != 0;
                }
            }
            std::printf("%s M=%d", s.name, m);
            if (!exhaustive) {
                const float baseline_us = measure(stream, baseline), mx_us = measure(stream, candidate);
                std::printf(" %s=%.3f us MX=%.3f us(sk%d) jitter=%d/50",
                            prefill ? "dequant_BF16" : "native_FP8", baseline_us, mx_us, plans[0].sk, jitter_diffs);
                if (!prefill) std::printf(" legacy=%.3f us prep_diff=%d", measure(stream, legacy), legacy_diffs);
            }
            if (!prefill) std::printf(" cross_m_diff=%d", cross_m_diffs);
            if (groups > 1) {
                jitter_diffs += probe_batch(lt, stream, noise, s, m, prep, blocks, nullptr, work.ptr, work_bytes, actual, strided_full, !exhaustive, disjoint);
                jitter_diffs += probe_batch(lt, stream, noise, s, m, prep, blocks, meta.ptr, work.ptr, work_bytes, actual, grouped_full, !exhaustive, disjoint);
            }
            std::puts("");
            std::fflush(stdout);
            if (jitter_diffs || legacy_diffs || cross_m_diffs) return 1;
        }
    }
    CHECK(cudaStreamDestroy(noise));
    CHECK(cudaStreamDestroy(stream));
    CHECK(cublasLtDestroy(lt));
}
