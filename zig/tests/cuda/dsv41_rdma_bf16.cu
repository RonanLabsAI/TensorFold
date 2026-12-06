// Compile alongside dsv41/rdma_gather.cu and dsv41_ops.cu with NVCC for the target GPU.
// The peer's receive slots are prefilled in mapped host memory. Timing covers GPU staging and collection, excluding the network.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

extern "C" __global__ void tf_ds_f32_to_bf16_vec8(const float*, __nv_bfloat16*, unsigned long long);
extern "C" __global__ void tf_ds_bf16_to_f32_vec8(const __nv_bfloat16*, float*, unsigned long long);
extern "C" __global__ void dsv41_rdma_stage(const float4*, int, char*, uint64_t*, uint64_t*, const uint64_t*,
    uint64_t*, int, uint64_t, uint64_t*, const uint64_t*, unsigned*, int, float4*, int, long long, int);
extern "C" __global__ void dsv41_rdma_collect(const float4*, float4*, int, const char*, const uint64_t*,
    const uint64_t*, int, int, int, uint64_t, uint64_t*, const uint64_t*, int, int, int);
extern "C" __global__ void dsv41_rdma_stage_bf16(const float*, int, char*, uint64_t*, uint64_t*, const uint64_t*,
    uint64_t*, int, uint64_t, uint64_t*, const uint64_t*, unsigned*, int, float*, int);
extern "C" __global__ void dsv41_rdma_collect_into_bf16(const float*, float*, int, const char*, const uint64_t*,
    const uint64_t*, int, int, int, uint64_t, uint64_t*, const uint64_t*, int, int, int);

#define CUDA(call) do { const auto status = (call); if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(status)); std::exit(1); \
} } while (0)

struct Meta {
    uint64_t flags[4 * 2], doorbell, sizes[4], sent[4], abort_word;
};

template <class T>
T* device(size_t items) {
    T* p = nullptr;
    CUDA(cudaMalloc(&p, items * sizeof(T)));
    return p;
}

template <class T>
T* mapped(size_t items) {
    T* p = nullptr;
    CUDA(cudaHostAlloc(&p, items * sizeof(T), cudaHostAllocMapped));
    return p;
}

template <class Run>
float measure(cudaStream_t stream, Run run) {
    constexpr int launches = 192, repeats = 12;
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < launches; ++i) run();
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&executable, graph, 0));
    CUDA(cudaGraphLaunch(executable, stream));
    CUDA(cudaEventRecord(start, stream));
    for (int i = 0; i < repeats; ++i) CUDA(cudaGraphLaunch(executable, stream));
    CUDA(cudaEventRecord(stop, stream));
    CUDA(cudaEventSynchronize(stop));
    float ms;
    CUDA(cudaEventElapsedTime(&ms, start, stop));
    CUDA(cudaGraphExecDestroy(executable));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    return 1000.f * ms / (launches * repeats);
}

int main() {
    constexpr int world = 2, slots = 4;
    cudaStream_t stream;
    CUDA(cudaStreamCreate(&stream));
    for (const int rows : {1, 2, 4, 6, 8, 16, 32, 64, 96, 128}) {
        const int count = rows * 5120, n8 = count / 8;
        const uint64_t bytes = count * 2;
        auto* input = device<float>(count);
        auto* peer = device<float>(count);
        auto* packed = device<__nv_bfloat16>(count);
        auto* packed_all = device<__nv_bfloat16>(world * count);
        auto* output = device<float>(world * count);
        auto* send = mapped<char>(slots * bytes);
        auto* recv = mapped<char>(slots * world * bytes);
        auto* meta = mapped<Meta>(1);
        auto* seq = device<uint64_t>(1);
        auto* staged = device<unsigned>(1);
        std::vector<uint32_t> original(count), actual(world * count), expected(world * count);
        for (int i = 0; i < count; ++i) original[i] = uint32_t(i) * 2654435761u;
        CUDA(cudaMemcpy(input, original.data(), count * sizeof(float), cudaMemcpyHostToDevice));
        for (auto& v : original) v = ~v;
        CUDA(cudaMemcpy(peer, original.data(), count * sizeof(float), cudaMemcpyHostToDevice));
        CUDA(cudaMemset(seq, 0, sizeof(*seq)));
        CUDA(cudaMemset(staged, 0, sizeof(*staged)));
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        for (const int pdl : {0, 1}) {
            const auto config = [&](int grid, int block) {
                return cudaLaunchConfig_t{dim3(grid), dim3(block), 0, stream, &attr, unsigned(pdl)};
            };
            const auto cast = config((n8 + 255) / 256, 256);
            const auto widen = config((world * n8 + 255) / 256, 256);
            const auto stage = config(std::min(16, (n8 + 1023) / 1024), 512);
            const auto collect = config(std::min(48, (world * n8 + 1023) / 1024), 256);
            for (const int rank : {0, 1}) {
                std::memset(meta, 0, sizeof(*meta));
                std::fill_n(meta->sent, slots, UINT64_MAX / 2);
                std::fill_n(meta->flags, slots * world, UINT64_MAX / 2);
                CUDA(cudaLaunchKernelEx(&cast, tf_ds_f32_to_bf16_vec8, peer, packed, n8));
                for (int slot = 0; slot < slots; ++slot)
                    CUDA(cudaMemcpyAsync(recv + (slot * world + 1 - rank) * bytes, packed, bytes, cudaMemcpyDeviceToHost, stream));
                CUDA(cudaStreamSynchronize(stream));
                for (const int own : {0, 1}) {
                    const int fence = own, unroll = own;
                    const auto baseline = [&] {
                        CUDA(cudaLaunchKernelEx(&cast, tf_ds_f32_to_bf16_vec8, input, packed, n8));
                        auto* packed_own = own ? reinterpret_cast<float4*>(packed_all + rank * count) : nullptr;
                        CUDA(cudaLaunchKernelEx(&stage, dsv41_rdma_stage, reinterpret_cast<const float4*>(packed), n8,
                            send, meta->sizes, &meta->doorbell, meta->sent, seq, slots, bytes, nullptr,
                            &meta->abort_word, staged, fence, packed_own, n8, n8, pdl));
                        CUDA(cudaLaunchKernelEx(&collect, dsv41_rdma_collect, reinterpret_cast<const float4*>(packed),
                            reinterpret_cast<float4*>(packed_all), n8, recv, meta->flags, seq, rank, world, slots,
                            bytes, nullptr, &meta->abort_word, own, unroll, pdl));
                        CUDA(cudaLaunchKernelEx(&widen, tf_ds_bf16_to_f32_vec8, packed_all, output, world * n8));
                    };
                    const auto fused = [&] {
                        CUDA(cudaLaunchKernelEx(&stage, dsv41_rdma_stage_bf16, input, n8, send, meta->sizes,
                            &meta->doorbell, meta->sent, seq, slots, bytes, nullptr, &meta->abort_word, staged,
                            fence, own ? output + rank * count : nullptr, pdl));
                        CUDA(cudaLaunchKernelEx(&collect, dsv41_rdma_collect_into_bf16, input, output, n8, recv,
                            meta->flags, seq, rank, world, slots, bytes, nullptr, &meta->abort_word, own, unroll, pdl));
                    };
                    baseline();
                    CUDA(cudaStreamSynchronize(stream));
                    CUDA(cudaMemcpy(expected.data(), output, world * count * sizeof(float), cudaMemcpyDeviceToHost));
                    std::vector<char> wire(bytes);
                    std::memcpy(wire.data(), send + (meta->doorbell % slots) * bytes, bytes);
                    for (int i = 0; i < 50; ++i) {
                        fused();
                        CUDA(cudaStreamSynchronize(stream));
                        CUDA(cudaMemcpy(actual.data(), output, world * count * sizeof(float), cudaMemcpyDeviceToHost));
                        const int slot = meta->doorbell % slots;
                        if (actual != expected || meta->sizes[slot] != bytes ||
                            std::memcmp(wire.data(), send + slot * bytes, bytes)) {
                            std::fprintf(stderr, "RDMA mismatch rows=%d pdl=%d rank=%d own=%d iteration=%d\n",
                                rows, pdl, rank, own, i);
                            return 1;
                        }
                    }
                    if (pdl && rank == 0 && own) {
                        const float before = measure(stream, baseline), after = measure(stream, fused);
                        std::printf("rows=%d wire=%lu baseline_us=%.3f fused_us=%.3f saved_us=%.3f\n",
                            rows, (unsigned long)bytes, before, after, before - after);
                    }
                }
            }
        }
        for (void* ptr : {static_cast<void*>(input), (void*)peer, (void*)packed, (void*)packed_all,
                          (void*)output, (void*)seq, (void*)staged}) CUDA(cudaFree(ptr));
        CUDA(cudaFreeHost(send));
        CUDA(cudaFreeHost(recv));
        CUDA(cudaFreeHost(meta));
    }
    CUDA(cudaStreamDestroy(stream));
    std::puts("RDMA: 0 output or wire mismatches over 4000 gathers");
}
