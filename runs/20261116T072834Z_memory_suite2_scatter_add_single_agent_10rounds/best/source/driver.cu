// Immutable benchmark driver. Only kernel.cuh is editable by memopt.
// Scatter-add of 128-wide float32 rows with duplicate indices (embedding-bag backward):
// table[r][:] = sum of grad[i][:] over every i with index[i] == r.
#include "kernel.cuh"
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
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

namespace sa_driver {
constexpr int DIM = 128;
enum class Dist { uniform, zipf, constant };
struct Shape { long long n; int rows; Dist dist; };

// --size selects one workload from this fixed table.
static Shape shape_for_case(std::size_t size) {
    switch (size) {
        case 4194304: return {4194304, 1048576, Dist::zipf};  // canonical: 2 GiB of grad into a 512 MiB table
        case 1: return {1, 1, Dist::uniform};
        case 1000: return {1000, 7, Dist::uniform};
        case 1048576: return {1048576, 100, Dist::constant};
        case 1000000: return {1000000, 4000000, Dist::uniform};
        case 100003: return {100003, 5000, Dist::zipf};
        default: throw std::runtime_error("Scatter-add supports --size 1, 1000, 100003, 1000000, 1048576 or 4194304");
    }
}
static long long gcd(long long x, long long y) { while (y) { const long long t = x % y; x = y; y = t; } return x; }
}  // namespace sa_driver

int main(int argc, char** argv) {
    try {
        using namespace drv;
        using namespace sa_driver;
        const Args a = parse(argc, argv);
        const Shape s = shape_for_case(a.size);
        const std::size_t ng = std::size_t(s.n) * DIM, nt = std::size_t(s.rows) * DIM;

        // Indices. Zipf(1.1) ranks are spread over the table by a fixed bijection, so hot rows are not adjacent.
        std::vector<int> index(s.n);
        if (s.dist == Dist::zipf) {
            std::vector<double> cdf(s.rows);
            double total = 0.0;
            for (int r = 0; r < s.rows; ++r) cdf[r] = (total += std::pow(double(r + 1), -1.1));
            const long long stride = gcd(1000003, s.rows) == 1 ? 1000003 : 1;
#pragma omp parallel for
            for (long long i = 0; i < s.n; ++i) {
                const double u = (double(rnd(a.seed, 0, i) >> 8) + 0.5) / 16777216.0 * total;
                const long long rank = std::min<long long>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin(), s.rows - 1);
                index[i] = int((rank * stride + a.seed) % s.rows);
            }
        } else {
#pragma omp parallel for
            for (long long i = 0; i < s.n; ++i)
                index[i] = s.dist == Dist::constant ? int(a.seed % std::uint32_t(s.rows)) : int(rnd(a.seed, 0, i) % std::uint32_t(s.rows));
        }
        // grad values are multiples of 1/16 in [-1, 1]. No row receives more than 2^20 contributions, so every
        // partial sum is a multiple of 2^-4 below 2^20 and float32 is exact in any order.
        std::vector<long long> count(s.rows, 0);
        for (long long i = 0; i < s.n; ++i) ++count[index[i]];
        const long long hottest = *std::max_element(count.begin(), count.end());
        if (hottest > (1LL << 20)) throw std::runtime_error("a row receives more than 2^20 contributions");
        std::vector<float> grad(ng);
#pragma omp parallel for
        for (long long i = 0; i < (long long)ng; ++i) grad[i] = float(int(rnd(a.seed, 1, i) % 33u) - 16) / 16.0f;

        DeviceBuffer dg(ng * 4), di(std::size_t(s.n) * 4), dt(nt * 4);
        const float* d_grad = upload(dg, grad);
        const int* d_index = upload(di, index);
        auto* d_table = static_cast<float*>(dt.data);
        cudaStream_t stream;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto launch = [&]() {
            launch_scatter_add(d_grad, d_index, d_table, s.n, s.rows, stream);
            check_cuda(cudaGetLastError());
        };

        if (a.mode == "check") {
            check_cuda(cudaMemset(d_table, 0xab, nt * 4));  // garbage-fill: the launch must clear the table itself
            check_cuda(cudaDeviceSynchronize());
            launch();
            launch();  // the second launch must not add to the first
            check_cuda(cudaStreamSynchronize(stream));
            const std::vector<float> table = download(d_table, nt);
            std::vector<double> reference(nt, 0.0);
            // Parallel over the 128 columns: each thread owns one column, so the sums are race-free.
#pragma omp parallel for
            for (int d = 0; d < DIM; ++d)
                for (long long i = 0; i < s.n; ++i) reference[std::size_t(index[i]) * DIM + d] += grad[std::size_t(i) * DIM + d];
            long long wrong = 0, first_wrong = -1;
            for (std::size_t i = 0; i < nt; ++i)
                if (!(double(table[i]) == reference[i])) { if (first_wrong < 0) first_wrong = (long long)i; ++wrong; }
            const bool inputs_ok = download(d_grad, ng) == grad && download(d_index, std::size_t(s.n)) == index;
            const bool correct = inputs_ok && wrong == 0;
            const auto picks = sample_positions(nt);
            std::cout << std::setprecision(9) << "{\"correct\":" << (correct ? "true" : "false") << ",\"n\":" << s.n
                      << ",\"rows\":" << s.rows << ",\"hottest_row_count\":" << hottest
                      << ",\"inputs_unchanged\":" << (inputs_ok ? "true" : "false") << ",\"wrong_outputs\":" << wrong
                      << ",\"first_wrong_index\":" << first_wrong;
            if (first_wrong >= 0) std::cout << ",\"first_wrong_value\":" << table[first_wrong] << ",\"first_wrong_expected\":" << reference[first_wrong];
            std::cout << ",\"outputs\":[";
            for (std::size_t i = 0; i < picks.size(); ++i) {
                const float value = table[picks[i]];
                std::cout << (i ? "," : "");
                if (std::isfinite(value)) std::cout << value; else std::cout << "null";
            }
            std::cout << "]}\n";
        } else if (a.mode == "profile") {
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            std::cout << "{\"profile_launches\":1}\n";
        } else {
            time_launches(launch, stream, a.warmups, a.samples);  // each launch clears and recomputes the table
        }
        check_cuda(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
