// Immutable benchmark driver. Only kernel.cuh is editable by memopt.
// EmbeddingBag with sum pooling, float32 (recommendation-model lookup): out[b] = sum of table rows indices[k] for k in
// bag b. Bags are given CSR-style by offsets. Indices follow a Zipf-like distribution, so a few hot rows dominate.
#include "kernel.cuh"
#include <omp.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace drv {
inline void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct DeviceBuffer {
    void* data = nullptr;
    explicit DeviceBuffer(std::size_t bytes) { check_cuda(cudaMalloc(&data, bytes ? bytes : 1)); }
    ~DeviceBuffer() { if (data) cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
};
inline std::uint32_t mix(std::uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return static_cast<std::uint32_t>(x);
}
// Element i of input stream `which`: a pure function of (seed, which, i).
inline std::uint32_t rnd(std::uint32_t seed, std::uint32_t which, std::uint64_t i) {
    return mix((std::uint64_t(seed) << 32 | which) ^ (i * 0x9e3779b97f4a7c15ULL + 0x632be59bd9b4e019ULL));
}
template <class T> T* upload(DeviceBuffer& buffer, const std::vector<T>& host) {
    check_cuda(cudaMemcpy(buffer.data, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return static_cast<T*>(buffer.data);
}
template <class T> std::vector<T> download(const T* device, std::size_t n) {
    std::vector<T> host(n);
    check_cuda(cudaMemcpy(host.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}
struct Args { std::string mode = "check"; std::size_t size = 0; std::uint32_t seed = 7; int warmups = 10, samples = 20; };
inline Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) throw std::runtime_error("Arguments must be flag/value pairs");
        const std::string flag = argv[i], value = argv[i + 1];
        if (flag == "--mode") a.mode = value;
        else if (flag == "--size") a.size = std::stoull(value);
        else if (flag == "--seed") a.seed = static_cast<std::uint32_t>(std::stoull(value));
        else if (flag == "--warmups") a.warmups = std::stoi(value);
        else if (flag == "--samples") a.samples = std::stoi(value);
        else throw std::runtime_error("Unknown argument: " + flag);
    }
    if (a.warmups < 0 || a.samples < 1) throw std::runtime_error("Invalid warmups or samples");
    if (a.mode != "check" && a.mode != "time" && a.mode != "profile") throw std::runtime_error("Mode must be check, time or profile");
    return a;
}
template <class F> void time_launches(F&& launch, cudaStream_t stream, int warmups, int samples) {
    for (int i = 0; i < warmups; ++i) launch();
    check_cuda(cudaStreamSynchronize(stream));
    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start));
    check_cuda(cudaEventCreate(&stop));
    std::cout << "{\"samples_ms\":[" << std::setprecision(9);
    for (int i = 0; i < samples; ++i) {
        check_cuda(cudaEventRecord(start, stream));
        launch();
        check_cuda(cudaEventRecord(stop, stream));
        check_cuda(cudaEventSynchronize(stop));
        float ms = 0;
        check_cuda(cudaEventElapsedTime(&ms, start, stop));
        std::cout << (i ? "," : "") << ms;
    }
    std::cout << "]}\n";
    check_cuda(cudaEventDestroy(start));
    check_cuda(cudaEventDestroy(stop));
}
// Up to 2048 evenly spaced positions, always including the first and last.
inline std::vector<std::size_t> sample_positions(std::size_t n, std::size_t count = 2048) {
    std::vector<std::size_t> picks;
    if (n <= count) { for (std::size_t i = 0; i < n; ++i) picks.push_back(i); return picks; }
    for (std::size_t i = 0; i < count; ++i) picks.push_back(i * (n - 1) / (count - 1));
    return picks;
}
}  // namespace drv

namespace bag_driver {
constexpr int MAX_BAG = 63;  // longest bag; keeps every sum exact in float32
enum class Kind { zipf, uniform, one, fixed3 };
struct Shape { int num_rows, dim, num_bags; Kind kind; int max_bag; };

// --size selects one workload from this fixed table.
static Shape shape_for_case(std::size_t size) {
    switch (size) {
        case 4194304: return {4194304, 128, 131072, Kind::zipf, MAX_BAG};  // canonical: 2 GiB table, ~4.1M lookups
        case 1: return {1, 1, 1, Kind::one, 1};
        case 3: return {10, 3, 3, Kind::fixed3, MAX_BAG};
        case 1000: return {1000, 129, 777, Kind::uniform, 20};
        case 65536: return {65536, 64, 10000, Kind::zipf, MAX_BAG};
        default: throw std::runtime_error("embedding_bag supports --size 1, 3, 1000, 65536 or 4194304");
    }
}

static int bag_length(const Shape& s, std::uint32_t seed, int b) {
    switch (s.kind) {
        case Kind::one: return 1;
        case Kind::fixed3: { const int lengths[3] = {0, MAX_BAG, 5}; return lengths[b]; }
        default: return int(drv::rnd(seed, 0, b) % std::uint32_t(s.max_bag + 1));
    }
}

// Zipf-like: r = floor(num_rows * u^3) concentrates draws on small r; for power-of-two tables the hot rows are then
// scattered by an odd multiplicative hash (a bijection mod 2^k).
static int index_for(const Shape& s, std::uint32_t seed, long long k) {
    const std::uint32_t h = drv::rnd(seed, 1, std::uint64_t(k));
    if (s.kind != Kind::zipf) return int(h % std::uint32_t(s.num_rows));
    const double u = ((h >> 8) + 0.5) / 16777216.0;
    std::uint32_t r = std::uint32_t(std::min<double>(std::floor(double(s.num_rows) * u * u * u), s.num_rows - 1));
    if ((s.num_rows & (s.num_rows - 1)) == 0) r = (r * 0x9E3779B1u) & std::uint32_t(s.num_rows - 1);
    return int(r);
}
}  // namespace bag_driver

int main(int argc, char** argv) {
    try {
        using namespace drv;
        using namespace bag_driver;
        const Args a = parse(argc, argv);
        const Shape s = shape_for_case(a.size);
        const std::size_t table_elems = std::size_t(s.num_rows) * s.dim, out_elems = std::size_t(s.num_bags) * s.dim;

        // Table values are multiples of 1/16 in [-1, 0.9375] and bags hold at most 63 indices, so every partial sum is a
        // multiple of 1/16 below 64 and float32 is exact in any order.
        std::vector<int> offsets(std::size_t(s.num_bags) + 1);
        long long num_indices = 0;
        int longest = 0;
        for (int b = 0; b < s.num_bags; ++b) {
            offsets[b] = int(num_indices);
            const int len = bag_length(s, a.seed, b);
            num_indices += len;
            longest = std::max(longest, len);
        }
        if (num_indices > INT_MAX) throw std::runtime_error("num_indices does not fit int32");
        offsets[s.num_bags] = int(num_indices);
        std::vector<int> indices(num_indices);
        std::vector<float> table(table_elems);
#pragma omp parallel for
        for (long long k = 0; k < num_indices; ++k) indices[k] = index_for(s, a.seed, k);
#pragma omp parallel for
        for (long long i = 0; i < (long long)table_elems; ++i) table[i] = float(int(rnd(a.seed, 2, i) % 32u) - 16) / 16.0f;

        DeviceBuffer dtable(table_elems * sizeof(float)), didx(indices.size() * sizeof(int)),
            doff(offsets.size() * sizeof(int)), dout(out_elems * sizeof(float));
        const float* d_table = upload(dtable, table);
        const int* d_idx = upload(didx, indices);
        const int* d_off = upload(doff, offsets);
        auto* d_out = static_cast<float*>(dout.data);
        cudaStream_t stream;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto launch = [&]() {
            launch_embedding_bag(d_table, d_idx, d_off, d_out, s.num_rows, s.dim, s.num_bags, num_indices, stream);
            check_cuda(cudaGetLastError());
        };

        if (a.mode == "check") {
            check_cuda(cudaMemset(d_out, 0xff, out_elems * sizeof(float)));  // NaN-fill exposes unwritten outputs
            check_cuda(cudaDeviceSynchronize());
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            const std::vector<float> out = download(d_out, out_elems);
            std::vector<float> reference(out_elems);
#pragma omp parallel
            {
                std::vector<double> acc(s.dim);
#pragma omp for schedule(dynamic, 256)
                for (int b = 0; b < s.num_bags; ++b) {
                    std::fill(acc.begin(), acc.end(), 0.0);
                    for (int k = offsets[b]; k < offsets[b + 1]; ++k) {
                        const float* row = &table[std::size_t(indices[k]) * s.dim];
                        for (int d = 0; d < s.dim; ++d) acc[d] += double(row[d]);
                    }
                    for (int d = 0; d < s.dim; ++d) reference[std::size_t(b) * s.dim + d] = float(acc[d]);
                }
            }
            long long wrong = 0, first_wrong = -1;
            for (std::size_t i = 0; i < out_elems; ++i)
                if (!(out[i] == reference[i])) { if (first_wrong < 0) first_wrong = (long long)i; ++wrong; }
            const bool inputs_ok = download(d_idx, indices.size()) == indices && download(d_off, offsets.size()) == offsets &&
                                   download(d_table, table_elems) == table;
            const bool correct = inputs_ok && wrong == 0;
            const auto picks = sample_positions(out_elems);
            std::cout << std::setprecision(9) << "{\"correct\":" << (correct ? "true" : "false") << ",\"num_rows\":" << s.num_rows
                      << ",\"dim\":" << s.dim << ",\"num_bags\":" << s.num_bags << ",\"num_indices\":" << num_indices
                      << ",\"longest_bag\":" << longest << ",\"inputs_unchanged\":" << (inputs_ok ? "true" : "false")
                      << ",\"wrong_outputs\":" << wrong << ",\"first_wrong_index\":" << first_wrong;
            if (first_wrong >= 0) std::cout << ",\"first_wrong_value\":" << out[first_wrong] << ",\"first_wrong_expected\":" << reference[first_wrong];
            std::cout << ",\"outputs\":[";
            for (std::size_t i = 0; i < picks.size(); ++i) {
                const float v = out[picks[i]];
                std::cout << (i ? "," : "");
                if (std::isfinite(v)) std::cout << v; else std::cout << "null";
            }
            std::cout << "]}\n";
        } else if (a.mode == "profile") {
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            std::cout << "{\"profile_launches\":1}\n";
        } else {
            time_launches(launch, stream, a.warmups, a.samples);  // inputs are immutable and out is fully overwritten
        }
        check_cuda(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
