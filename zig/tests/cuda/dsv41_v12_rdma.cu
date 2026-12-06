// See dsv41_v12_rdma_results.md for the V11 symbol renames and build commands.
#include <cuda_runtime.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CUDA(call) do {                                                     \
    const auto status = (call);                                             \
    if (status != cudaSuccess) {                                            \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status));  \
        std::exit(1);                                                       \
    }                                                                       \
} while (0)

#define STAGE_ARGS(T) const T*, int, char*, uint64_t*, uint64_t*, const uint64_t*, uint64_t*, int, uint64_t, \
                      uint64_t*, const uint64_t*, unsigned*, int, T*
#define COLLECT_ARGS(T) const T*, T*, int, const char*, const uint64_t*, const uint64_t*, int, int, int, \
                        uint64_t, uint64_t*, const uint64_t*, int, int, int
extern "C" __global__ void v11_stage(STAGE_ARGS(float4), int, long long, int);
extern "C" __global__ void v11_stage_bf16(STAGE_ARGS(float), int);
extern "C" __global__ void v11_collect(COLLECT_ARGS(float4));
extern "C" __global__ void v11_collect_bf16(COLLECT_ARGS(float));
extern "C" __global__ void dsv41_rdma_stage(STAGE_ARGS(float4), int, long long, int);
extern "C" __global__ void dsv41_rdma_stage_bf16(STAGE_ARGS(float), int);
extern "C" __global__ void dsv41_rdma_collect(COLLECT_ARGS(float4));
extern "C" __global__ void dsv41_rdma_collect_into_bf16(COLLECT_ARGS(float));
extern "C" __global__ void dsv41_rdma_stage_chunk(STAGE_ARGS(float4), int, long long, int);
extern "C" __global__ void dsv41_rdma_stage_bf16_chunk(STAGE_ARGS(float), int);
extern "C" __global__ void dsv41_rdma_collect_chunk(COLLECT_ARGS(float4), int, int);
extern "C" __global__ void dsv41_rdma_collect_bf16_chunk(COLLECT_ARGS(float), int, int);
#undef STAGE_ARGS
#undef COLLECT_ARGS

namespace {
constexpr int world = 2, depth = 9, old_slots = 4, new_slots = 8;
constexpr int width = 5120, single_max = 256 * 1024, chunk_min = 320 * 1024, chunk_default = 640 * 1024;
constexpr uint64_t stripe = uint64_t(1) << 63;
constexpr size_t max_wire = size_t(128) * width * 4;
constexpr ptrdiff_t output_pitch = world * (max_wire / sizeof(float)) + 8;
using Bytes = std::vector<char>;

template <typename T> struct Mapped {
    const size_t bytes;
    T* host;
    T* device;

    explicit Mapped(size_t count) : bytes((count * sizeof(T) + 65535) & ~size_t(65535)) {
        void* ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) { std::perror("mmap"); std::exit(1); }
        host = static_cast<T*>(ptr);
        std::memset(host, 0, bytes);
        CUDA(cudaHostRegister(host, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped));
        CUDA(cudaHostGetDevicePointer(&device, host, 0));
    }

    ~Mapped() {
        CUDA(cudaHostUnregister(host));
        munmap(host, bytes);
    }
};

struct Meta {
    uint64_t flags[new_slots * world];
    uint64_t sizes[new_slots], sent[new_slots], doorbell, abort;
};

struct Reference {
    std::array<std::array<Bytes, 2>, world> wire;
    std::array<Bytes, 2> output;
};

struct Tile {
    int variant, off, vectors;
    bool chunk, single;
};

struct Operation {
    int variant;
    bool chunk, single;
};

enum class Path { v11, normal, chunk, mixed };
enum class Dump { none, output, wire };
struct Shape {
    int stage_threads, stage_grain, stage_cap, collect_grain, collect_cap;
};
constexpr Shape v11_shape{512, 2, 16, 4, 48};
constexpr Shape v12_shape{256, 0, 64, 2, 96}; // auto stage grain

void dump_bytes(const void* data, size_t bytes) {
    if (std::fwrite(data, 1, bytes, stdout) != bytes) {
        std::perror("write gather bytes");
        std::exit(1);
    }
}

struct Context {
    Mapped<char> send{new_slots * max_wire}, recv{new_slots * world * max_wire};
    Mapped<Meta> meta{1};
    uint64_t* seq;
    unsigned* staged;
    float* input[world][2];
    float* output;
    cudaStream_t stream;
    cudaEvent_t start, stop;
    int slots = old_slots;
    Shape shape = v11_shape;
    bool old = true, pdl = false, own = false;

    Context() {
        CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA(cudaEventCreate(&start));
        CUDA(cudaEventCreate(&stop));
        CUDA(cudaMalloc(&seq, sizeof(*seq)));
        CUDA(cudaMalloc(&staged, sizeof(*staged)));
        CUDA(cudaMalloc(&output, depth * output_pitch * sizeof(float)));
        std::vector<uint32_t> bits(max_wire / 4 + 4);
        for (int rank = 0; rank < world; ++rank) {
            for (int variant = 0; variant < 2; ++variant) {
                uint32_t seed = 0xa43c5de1U ^ uint32_t(rank * 256 + variant);
                for (auto& val : bits) {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    val = seed;
                }
                // Signed zeros, subnormals, infinities, NaNs and BF16 halfway ties.
                const uint32_t edges[] = {0, 0x80000000, 1, 0x807fffff, 0x7f800000, 0xff800000,
                    0x7f800001, 0xffc00000, 0x3f808000, 0x3f818000, 0x7f7fffff};
                std::copy(std::begin(edges), std::end(edges), bits.begin() + 4);
                CUDA(cudaMalloc(&input[rank][variant], bits.size() * sizeof(uint32_t)));
                CUDA(cudaMemcpy(input[rank][variant], bits.data(), bits.size() * sizeof(uint32_t),
                                cudaMemcpyHostToDevice));
            }
        }
    }

    ~Context() {
        for (auto& rank : input) for (auto* ptr : rank) CUDA(cudaFree(ptr));
        CUDA(cudaFree(seq));
        CUDA(cudaFree(staged));
        CUDA(cudaFree(output));
        CUDA(cudaEventDestroy(start));
        CUDA(cudaEventDestroy(stop));
        CUDA(cudaStreamDestroy(stream));
    }

    void reset() {
        CUDA(cudaStreamSynchronize(stream));
        std::memset(meta.host, 0, sizeof(Meta));
        CUDA(cudaMemsetAsync(seq, 0, sizeof(*seq), stream));
        CUDA(cudaMemsetAsync(staged, 0, sizeof(*staged), stream));
        CUDA(cudaStreamSynchronize(stream));
    }

    cudaLaunchConfig_t config(int blocks, int threads, cudaLaunchAttribute& attr) const {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = pdl;
        cudaLaunchConfig_t c{};
        c.gridDim = dim3(blocks);
        c.blockDim = dim3(threads);
        c.stream = stream;
        c.attrs = &attr;
        c.numAttrs = pdl ? 1 : 0;
        return c;
    }

    void stage(const float* in, float* local, int vectors, bool bf16, bool chunk) {
        const int grain = shape.stage_grain ? shape.stage_grain : (vectors * 16 <= single_max ? 1 : 2);
        const int per = shape.stage_threads * grain;
        cudaLaunchAttribute attr{};
        auto c = config(std::clamp((vectors + per - 1) / per, 1, shape.stage_cap), shape.stage_threads, attr);
        auto* m = meta.device;
        auto launch = [&](auto kernel, auto src, auto dst, auto... tail) {
            CUDA(cudaLaunchKernelEx(&c, kernel, src, vectors, send.device, m->sizes, &m->doorbell, m->sent,
                seq, slots, uint64_t(max_wire), nullptr, &m->abort, staged, 1, dst, tail..., int(pdl)));
        };
        if (bf16) {
            launch(old ? v11_stage_bf16 : chunk ? dsv41_rdma_stage_bf16_chunk : dsv41_rdma_stage_bf16, in, local);
        } else {
            launch(old ? v11_stage : chunk ? dsv41_rdma_stage_chunk : dsv41_rdma_stage,
                   reinterpret_cast<const float4*>(in), reinterpret_cast<float4*>(local), vectors, (long long)vectors);
        }
    }

    void collect(const float* in, float* out, int vectors, int rank_vectors, int rank, bool bf16, bool chunk, int back) {
        constexpr int threads = 256;
        const int per = threads * shape.collect_grain;
        cudaLaunchAttribute attr{};
        auto c = config(std::clamp((vectors * world + per - 1) / per, 1, shape.collect_cap), threads, attr);
        auto launch = [&](auto kernel, auto src, auto dst, auto... tail) {
            auto* m = meta.device;
            CUDA(cudaLaunchKernelEx(&c, kernel, src, dst, vectors, recv.device, m->flags, seq, rank,
                world, slots, uint64_t(max_wire), nullptr, &m->abort, int(own), 1, int(pdl), tail...));
        };
        if (bf16) {
            if (chunk) launch(dsv41_rdma_collect_bf16_chunk, in, out, rank_vectors, back);
            else launch(old ? v11_collect_bf16 : dsv41_rdma_collect_into_bf16, in, out);
        } else {
            auto* src = reinterpret_cast<const float4*>(in);
            auto* dst = reinterpret_cast<float4*>(out);
            if (chunk) launch(dsv41_rdma_collect_chunk, src, dst, rank_vectors, back);
            else launch(old ? v11_collect : dsv41_rdma_collect, src, dst);
        }
    }

    void gather(int rank, int op, int count, bool bf16, int shift, Operation o, std::vector<Tile>& plan) {
        const int elems = bf16 ? 8 : 4;
        const int vectors = count / elems;
        auto* in = input[rank][o.variant] + shift;
        auto* out = output + op * output_pitch + shift;
        auto* local = own ? out + rank * count : nullptr;
        if (o.chunk) {
            const int first = (vectors / 2 + 1) & ~1;
            const int skip = first * elems;
            stage(in, local, first, bf16, true);
            stage(in + skip, local ? local + skip : nullptr, vectors - first, bf16, true);
            collect(in, out, first, vectors, rank, bf16, true, 1);
            collect(in + skip, out + skip, vectors - first, vectors, rank, bf16, true, 0);
            plan.push_back({o.variant, 0, first, true, false});
            plan.push_back({o.variant, first, vectors - first, true, false});
        } else {
            stage(in, local, vectors, bf16, false);
            collect(in, out, vectors, vectors, rank, bf16, false, 0);
            plan.push_back({o.variant, 0, vectors, false, o.single});
        }
    }
};

struct Proxy {
    Context& c;
    const Reference& ref;
    const std::vector<Tile>& plan;
    int rank;
    bool check;
    Dump dump;
    std::atomic<bool> running{true};
    uint64_t wire_checks = 0, writes = 0, processed = 0;
    bool bad = false;
    std::thread thread;

    Proxy(Context& c_, const Reference& ref_, const std::vector<Tile>& plan_, int rank_, bool check_,
          Dump dump_ = Dump::none)
        : c(c_), ref(ref_), plan(plan_), rank(rank_), check(check_), dump(dump_), thread(&Proxy::run, this) {}

    void stop() {
        running.store(false, std::memory_order_release);
        if (thread.joinable()) thread.join();
        if (bad) std::exit(1);
    }

    ~Proxy() { stop(); }

    void run() {
        auto& m = *c.meta.host;
        const int peer = rank ^ 1;
        uint64_t q = 1;
        while (running.load(std::memory_order_acquire)) {
            const uint64_t ready = __atomic_load_n(&m.doorbell, __ATOMIC_ACQUIRE);
            for (; q <= ready; ++q) {
                const auto& t = plan[(q - 1) % plan.size()];
                const int slot = q % c.slots;
                const size_t bytes = t.vectors * 16, off = t.off * 16;
                if (__atomic_load_n(&m.sizes[slot], __ATOMIC_ACQUIRE) != (bytes | (t.chunk ? stripe : 0)) ||
                    (check && std::memcmp(c.send.host + slot * max_wire, ref.wire[rank][t.variant].data() + off, bytes))) {
                    std::fprintf(stderr, "wire mismatch rank=%d pdl=%d q=%lu chunk=%d single=%d\n", rank, c.pdl,
                                 (unsigned long)q, t.chunk, t.single);
                    bad = true;
                    __atomic_store_n(&m.abort, 1, __ATOMIC_RELEASE);
                    return;
                }
                if (dump == Dump::wire) dump_bytes(c.send.host + slot * max_wire, bytes);
                wire_checks += check;
                char* dst = c.recv.host + (slot * world + peer) * max_wire;
                const char* src = ref.wire[peer][t.variant].data() + off;
                const size_t first = t.single ? bytes : (bytes / 32) * 16;
                std::memcpy(dst, src, first);
                if (!t.single) std::memcpy(dst + first, src + first, bytes - first);
                writes += t.single ? 1 : 2;
                __atomic_store_n(&m.sent[slot], q, __ATOMIC_RELEASE);
                __atomic_store_n(&m.flags[slot * world + peer], q, __ATOMIC_RELEASE);
                ++processed;
            }
        }
    }
};

Reference reference(Context& c, int count, bool bf16, int shift) {
    Reference ref;
    const int vectors = count / (bf16 ? 8 : 4);
    const size_t bytes = vectors * 16, output_bytes = count * world * sizeof(float);
    c.slots = old_slots;
    c.shape = v11_shape;
    c.old = true;
    c.own = c.pdl = false;
    c.reset();
    for (int rank = 0; rank < world; ++rank) {
        for (int variant = 0; variant < 2; ++variant) {
            c.stage(c.input[rank][variant] + shift, nullptr, vectors, bf16, false);
            CUDA(cudaStreamSynchronize(c.stream));
            const int slot = (rank * 2 + variant + 1) % old_slots;
            const char* begin = c.send.host + slot * max_wire;
            ref.wire[rank][variant].assign(begin, begin + bytes);
        }
    }
    c.reset();
    const std::vector<Tile> bootstrap{{0, 0, vectors, false, false}, {1, 0, vectors, false, false}};
    Proxy proxy(c, ref, bootstrap, 0, true);
    for (int variant = 0; variant < 2; ++variant) {
        std::vector<Tile> plan;
        c.gather(0, variant, count, bf16, shift, {variant, false, false}, plan);
        ref.output[variant].resize(output_bytes);
        CUDA(cudaMemcpyAsync(ref.output[variant].data(), c.output + variant * output_pitch + shift, output_bytes,
                             cudaMemcpyDeviceToHost, c.stream));
    }
    CUDA(cudaStreamSynchronize(c.stream));
    proxy.stop();
    return ref;
}

struct Totals {
    uint64_t gathers = 0, tiles = 0, rail_writes = 0;
};

float run(Context& c, const Reference& ref, int count, bool bf16, int rank, bool pdl, bool own, int shift, Path path,
          Shape shape, Totals* totals, Dump dump = Dump::none) {
    c.old = path == Path::v11;
    c.slots = c.old ? old_slots : new_slots;
    c.pdl = pdl;
    c.own = own;
    c.shape = shape;
    c.reset();
    const int bytes = count * (bf16 ? 2 : 4);
    std::vector<Tile> plan;
    CUDA(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < depth; ++i) {
        const bool mixed = path == Path::mixed;
        const bool chunk = bytes >= chunk_min && (path == Path::chunk || (mixed && i % 3 == 2));
        const bool single = (path == Path::normal && bytes <= single_max) || (mixed && i % 3 == 0);
        c.gather(rank, i, count, bf16, shift, {i & 1, chunk, single}, plan);
    }
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA(cudaStreamEndCapture(c.stream, &graph));
    CUDA(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    CUDA(cudaGraphDestroy(graph));
    float us = 0;
    {
        Proxy proxy(c, ref, plan, rank, totals != nullptr, dump);
        if (totals) {
            const size_t out_bytes = count * world * sizeof(float);
            std::vector<char> actual(depth * out_bytes);
            for (int repeat = 0; repeat < 5; ++repeat) {
                CUDA(cudaMemsetAsync(c.output, 0xa5, depth * output_pitch * sizeof(float), c.stream));
                CUDA(cudaGraphLaunch(exec, c.stream));
                for (int op = 0; op < depth; ++op)
                    CUDA(cudaMemcpyAsync(actual.data() + op * out_bytes, c.output + op * output_pitch + shift,
                                         out_bytes, cudaMemcpyDeviceToHost, c.stream));
                CUDA(cudaStreamSynchronize(c.stream));
                for (int op = 0; op < depth; ++op) {
                    if (std::memcmp(actual.data() + op * out_bytes, ref.output[op & 1].data(), out_bytes)) {
                        std::fprintf(stderr, "output mismatch count=%d bf16=%d rank=%d pdl=%d own=%d op=%d repeat=%d\n",
                                     count, bf16, rank, pdl, own, op, repeat);
                        std::exit(1);
                    }
                }
                if (dump == Dump::output) dump_bytes(actual.data(), actual.size());
            }
        } else {
            for (int i = 0; i < 3; ++i) CUDA(cudaGraphLaunch(exec, c.stream));
            std::array<float, 7> times{};
            for (auto& sample : times) {
                CUDA(cudaEventRecord(c.start, c.stream));
                for (int i = 0; i < 4; ++i) CUDA(cudaGraphLaunch(exec, c.stream));
                CUDA(cudaEventRecord(c.stop, c.stream));
                CUDA(cudaEventSynchronize(c.stop));
                CUDA(cudaEventElapsedTime(&sample, c.start, c.stop));
            }
            std::sort(times.begin(), times.end());
            us = times[times.size() / 2] * 1000 / (4 * depth);
        }
        proxy.stop();
        if (totals) {
            if (proxy.wire_checks != plan.size() * 5 || proxy.processed != plan.size() * 5) {
                std::fputs("proxy did not check every tile\n", stderr);
                std::exit(1);
            }
            totals->gathers += depth * 5;
            totals->tiles += proxy.wire_checks;
            totals->rail_writes += proxy.writes;
        }
    }
    CUDA(cudaGraphExecDestroy(exec));
    return us;
}
} // namespace

int main(int argc, char** argv) {
    const bool sweep = argc > 1 && std::strcmp(argv[1], "sweep") == 0;
    const bool hashes = argc == 6 && std::strcmp(argv[1], "dump") == 0;
    cudaDeviceProp prop{};
    CUDA(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 10 || prop.minor != 3) {
        std::fprintf(stderr, "expected SM 10.3, got %d.%d\n", prop.major, prop.minor);
        return 1;
    }
    Context c;
    Totals totals;
    if (hashes) {
        const bool old = std::strcmp(argv[2], "v11") == 0;
        const int rank = std::atoi(argv[3]), pdl = std::atoi(argv[4]);
        const Dump dump = std::strcmp(argv[5], "wire") == 0 ? Dump::wire : Dump::output;
        if ((rank != 0 && rank != 1) || (pdl != 0 && pdl != 1)) return 1;
        for (bool bf16 : {true, false}) {
            const int count = (bf16 ? 64 : 32) * width;
            auto ref = reference(c, count, bf16, 0);
            run(c, ref, count, bf16, rank, pdl, true, 0, old ? Path::v11 : Path::mixed,
                old ? v11_shape : v12_shape, &totals, dump);
        }
        return 0;
    }
    std::printf("SM %d.%d, %d SMs, CUDA runtime %d\n", prop.major, prop.minor, prop.multiProcessorCount, CUDART_VERSION);
    for (bool bf16 : {true, false}) {
        for (int rows : {1, 2, 4, 6, 8, 16, 32, 64, 96, 128}) {
            const int count = rows * width;
            const int bytes = count * (bf16 ? 2 : 4);
            auto ref = reference(c, count, bf16, 0);
            if (sweep) {
                for (Shape s : {v11_shape, {128, 2, 64, 2, 96}, {256, 1, 64, 2, 96}, v12_shape,
                                {256, 4, 64, 2, 96}, {256, 2, 64, 1, 96}, {256, 2, 64, 4, 96},
                                {256, 2, 32, 2, 64}}) {
                    const float us = run(c, ref, count, bf16, 0, true, true, 0, Path::normal, s, nullptr);
                    std::printf("sweep %s R=%d stage=%d/%d/%d collect=%d/%d us=%.3f\n", bf16 ? "BF16" : "FP32", rows,
                                s.stage_threads, s.stage_grain, s.stage_cap, s.collect_grain, s.collect_cap, us);
                }
            } else {
                for (bool pdl : {false, true}) {
                    for (int rank : {0, 1}) {
                        for (bool own : {false, true})
                            run(c, ref, count, bf16, rank, pdl, own, 0, Path::mixed, v12_shape, &totals);
                    }
                    const float before = run(c, ref, count, bf16, 0, pdl, true, 0, Path::v11, v11_shape, nullptr);
                    const float normal = run(c, ref, count, bf16, 0, pdl, true, 0, Path::normal, v12_shape, nullptr);
                    const float chunk = bytes >= chunk_min ?
                        run(c, ref, count, bf16, 0, pdl, true, 0, Path::chunk, v12_shape, nullptr) : 0;
                    const float after = bytes >= chunk_default ? chunk : normal;
                    std::printf("%s R=%3d bytes=%7d pdl=%d v11=%.3f v12=%.3f saved=%+.3f unchunked=%.3f chunk=%.3f\n",
                                bf16 ? "BF16" : "FP32", rows, bytes, pdl, before, after, before - after, normal, chunk);
                }
            }
            std::fflush(stdout);
        }
        if (!sweep) {
            const int count = 32 * width + (bf16 ? 8 : 4);
            auto ref = reference(c, count, bf16, 4);
            for (bool pdl : {false, true}) for (int rank : {0, 1}) for (bool own : {false, true})
                run(c, ref, count, bf16, rank, pdl, own, 4, Path::mixed, v12_shape, &totals);
        }
    }
    if (!sweep)
        std::printf("0 mismatches across %lu outputs, %lu wire tiles and %lu emulated rail writes\n",
                    (unsigned long)totals.gathers, (unsigned long)totals.tiles, (unsigned long)totals.rail_writes);
}
