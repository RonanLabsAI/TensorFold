// Build with -Izig/kernels/cuda -DTF_NATIVE_FP_DECODE for sm_103a.
#define main phase_a_gemv_main
#include "dsv41_gemv.cu"
#undef main

int main() {
    constexpr Shape shapes[] = {
        {"wq_a", 5120, 1280, 1, 1, false, false},
        {"wkv", 5120, 512, 1, 1, false, false},
        {"wq_b+rope", 1280, 16384, 1, 1, false, true},
        {"wo_a", 4096, 1024, 4, 1, false, false},
        {"wo_b", 4096, 5120, 1, 2, false, false},
        {"sh_w1", 5120, 1152, 1, 1, false, false},
        {"sh_w3", 5120, 1152, 1, 1, false, false},
        {"sh_w2", 1152, 5120, 1, 2, false, false},
    };
    cudaStream_t stream;
    CUDA(cudaStreamCreate(&stream));
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    for (const auto& s : shapes) {
        const int ld_x = s.groups * s.k, ld_y = s.groups * s.n, element = s.dtype == 2 ? 4 : 2;
        const size_t weights = size_t(ld_y) * s.k, scales = weights / 1024;
        const int copies = int((256ul * 1024 * 1024 + weights - 1) / weights);
        const int fp8_sk = std::min({(960 + s.n / 32 - 1) / (s.n / 32), s.k / 128, 8});
        const bool fixed = (s.k == 5120 && fp8_sk == 8) || (s.k == 1280 && fp8_sk == 2) ||
                           (s.k == 4096 && (fp8_sk == 6 || fp8_sk == 8));
        Device<uint8_t> w(copies * weights), sc(copies * scales), y(8 * ld_y * element);
        Device<__nv_bfloat16> bw(copies * weights), x(8 * ld_x);
        Device<float> scratch(size_t(fp8_sk) * 8 * ld_y), cos(8 * 32), sin(8 * 32);
        Device<int> counters(ld_y / 32);
        Device<int64_t> pos(8);
        init<<<1024, 256>>>(w.ptr, copies * weights, sc.ptr, copies * scales, x.ptr, 8 * ld_x, false);
        for (int i = 0; i < copies; ++i)
            tf_dsv41_fp8_dequant_bf16<<<1024, 256>>>(w.ptr + i * weights, sc.ptr + i * scales,
                                                    bw.ptr + i * weights, ld_y, s.k);
        CUDA(cudaMemset(counters.ptr, 0, ld_y / 32 * sizeof(int)));
        float cosine[8 * 32], sine[8 * 32];
        int64_t positions[8];
        for (int i = 0; i < 8; ++i) positions[i] = i;
        for (int i = 0; i < 8 * 32; ++i) {
            cosine[i] = std::cos(i * .2f);
            sine[i] = std::sin(i * .2f);
        }
        CUDA(cudaMemcpy(cos.ptr, cosine, sizeof(cosine), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(sin.ptr, sine, sizeof(sine), cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(pos.ptr, positions, sizeof(positions), cudaMemcpyHostToDevice));
        CUDA(cudaDeviceSynchronize());

        const auto launch = [&](int m, int row, int copy, int bf16_sk) {
            const bool reference = bf16_sk < 0;
            const int blocks = bf16_sk >= 8 ? s.n / 8 :
                s.n / 32 * (reference ? 1 : bf16_sk ? bf16_sk : fp8_sk);
            Fp8GArgs a{};
            a.n = s.groups;
            a.M = m;
            for (int g = 0; g < s.groups; ++g) {
                auto& l = a.l[g];
                const size_t offset = (copy * s.groups + g) * size_t(s.n) * s.k;
                l.x = uint64_t(x.ptr + row * ld_x + g * s.k);
                l.W = bf16_sk ? uint64_t(bw.ptr + offset) : uint64_t(w.ptr + offset);
                l.S = bf16_sk ? 0 : uint64_t(sc.ptr + offset / 1024);
                l.y = uint64_t(y.ptr + g * s.n * element);
                l.Z = uint64_t(scratch.ptr + g * fp8_sk * m * s.n);
                l.counters = uint64_t(counters.ptr + g * s.n / 32);
                l.ldx = ld_x; l.ldy = ld_y; l.y_dtype = s.dtype;
                l.K = s.k; l.N = s.n; l.SK = reference ? 1 : bf16_sk ? bf16_sk : fp8_sk; l.first = g * blocks;
                if (s.rope) {
                    l.rcos = uint64_t(cos.ptr); l.rsin = uint64_t(sin.ptr); l.rpos = uint64_t(pos.ptr + row);
                    l.rhd = 512; l.rrd = 64;
                }
            }
            cudaLaunchConfig_t config{dim3(s.groups * blocks), dim3(bf16_sk >= 8 ? bf16_sk * 32 : 128), 0, stream, &attr, 1};
            if (reference) CUDA(cudaLaunchKernelEx(&config, tf_dsv41_fp8_glinear_m8_stream, a));
            else if (bf16_sk == 16) CUDA(cudaLaunchKernelEx(&config, tf_dsv41_dense_bf16_m8_sk16, a));
            else if (bf16_sk == 8) CUDA(cudaLaunchKernelEx(&config, tf_dsv41_dense_bf16_m8_sk8, a));
            else if (bf16_sk) CUDA(cudaLaunchKernelEx(&config, tf_dsv41_dense_bf16_m8, a));
            else if (fixed) CUDA(cudaLaunchKernelEx(&config, tf_dsv41_fp8_glinear_m8_fixed, a));
            else if (s.n >= 1024 && m >= 4) CUDA(cudaLaunchKernelEx(&config, tf_dsv41_fp8_glinear_m8_stream, a));
            else CUDA(cudaLaunchKernelEx(&config, tf_dsv41_fp8_glinear_m8, a));
        };

        const int split_k = s.k >= 5120 && s.n < 2048 ? 16 :
                            s.k >= 4096 && s.n <= 1024 ? 8 : s.n >= 8192 ? 2 : 4;
        for (int m = 1; m <= 8; ++m) {
            const auto v10 = measure(stream, copies, [&](int i) { launch(m, 0, i, 0); });
            std::printf("%s M=%d V10 %.3f us %.3f TB/s", s.name, m, v10, weights / (v10 * 1e6));
            const auto us = measure(stream, copies, [&](int i) { launch(m, 0, i, split_k); });
            const size_t row_bytes = ld_y * element;
            std::vector<uint8_t> batch(m * row_bytes), trial(batch.size());
            const auto read = [&](auto& dst, size_t bytes) {
                CUDA(cudaStreamSynchronize(stream));
                CUDA(cudaMemcpy(dst.data(), y.ptr, bytes, cudaMemcpyDeviceToHost));
            };
            launch(m, 0, 0, split_k);
            read(batch, batch.size());
            int row_diffs = 0, repeat_diffs = 0;
            for (int row = 0; row < m; ++row) {
                launch(1, row, 0, split_k);
                read(trial, row_bytes);
                row_diffs += std::memcmp(trial.data(), batch.data() + row * row_bytes, row_bytes) != 0;
            }
            for (int i = 0; i < 50; ++i) {
                launch(m, 0, 0, split_k);
                read(trial, trial.size());
                repeat_diffs += trial != batch;
            }
            launch(m, 0, 0, -1);
            read(trial, trial.size());
            double squared_error = 0, squared_reference = 0;
            for (size_t i = 0; i < batch.size(); i += element) {
                uint32_t lhs = 0, rhs = 0;
                std::memcpy(&lhs, batch.data() + i, element);
                std::memcpy(&rhs, trial.data() + i, element);
                if (element == 2) { lhs <<= 16; rhs <<= 16; }
                float v, reference;
                std::memcpy(&v, &lhs, 4);
                std::memcpy(&reference, &rhs, 4);
                if (!std::isfinite(v) || !std::isfinite(reference)) return 1;
                squared_error += double(v - reference) * (v - reference);
                squared_reference += double(reference) * reference;
            }
            const double relative_rms = std::sqrt(squared_error / squared_reference);
            std::printf(" BF16/sk%d %.3f us %.3f TB/s rows %d/%d repeat %d/50 rel_rms=%.6g",
                        split_k, us, weights * 2 / (us * 1e6), row_diffs, m, repeat_diffs, relative_rms);
            if (row_diffs || repeat_diffs || relative_rms > 0.003) return 1;
            std::puts("");
            std::fflush(stdout);
        }
    }
    CUDA(cudaStreamDestroy(stream));
}
