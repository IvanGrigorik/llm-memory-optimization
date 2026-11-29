// Immutable benchmark driver. Only kernel.cuh is editable by memopt.
// CSR sparse matrix x dense vector: y = A * x, float32, on four sparsity patterns with different structure:
// power-law rows (graph-like), a narrow band (FEM/stencil-like), uniform random columns, and very short local rows
// (road-network-like). Same interface and kernel name as benchmarks/memory/spmv.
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

namespace spmv_driver {
constexpr int MAX_ROW = 65536;  // longest row; keeps every partial sum exact in float32
constexpr int BAND_HALF = 64;   // banded: columns within [r - 64, r + 64]
constexpr int BAND_ROW = 32;    // banded: entries per row
constexpr int ROAD_HALF = 4096; // road: columns within [r - 4096, r + 4096]
enum class Kind { power_law, one, uniform, long_rows, banded, road };
struct Shape { int rows, cols; Kind kind; int max_uniform; };

// --size selects one workload from this fixed table.
static Shape shape_for_case(std::size_t size) {
    switch (size) {
        // Timed patterns (each ~117M-136M nonzeros, 0.9-1.3 GB of matrix data).
        case 16777216: return {16777216, 16777216, Kind::power_law, 0};  // graph-like: Pareto row lengths, mean ~8
        case 4194304: return {4194304, 4194304, Kind::banded, 0};        // FEM-like: 32 per row in a +-64 band
        case 8388608: return {8388608, 8388608, Kind::uniform, 32};      // uniform random columns, 0-32 per row
        case 33554432: return {33554432, 33554432, Kind::road, 0};       // road-like: 2-5 per row, local columns
        // Correctness-only cases.
        case 1: return {1, 1, Kind::one, 0};
        case 3: return {3, 1000000, Kind::long_rows, 0};
        case 1000: return {1000, 777, Kind::uniform, 20};
        case 10007: return {10007, 10007, Kind::banded, 0};
        case 50021: return {50021, 50021, Kind::road, 0};
        case 65536: return {65536, 4194304, Kind::uniform, 128};
        case 100003: return {100003, 100003, Kind::power_law, 0};
        default:
            throw std::runtime_error(
                "spmv_patterns supports --size 1, 3, 1000, 10007, 50021, 65536, 100003, 4194304, 8388608, 16777216 or 33554432");
    }
}

static int row_length(const Shape& s, std::uint32_t seed, int r) {
    switch (s.kind) {
        case Kind::one: return 1;
        case Kind::long_rows: { const int lengths[3] = {0, MAX_ROW, 5}; return lengths[r]; }
        case Kind::uniform: return int(drv::rnd(seed, 0, r) % std::uint32_t(s.max_uniform + 1));
        case Kind::banded: return std::min(BAND_ROW, s.cols);
        case Kind::road: return std::min(2 + int(drv::rnd(seed, 0, r) % 4u), s.cols);
        default: {
            // Pareto tail: mean ~8, a few thousand rows above 1000, a handful at MAX_ROW.
            const double u = ((drv::rnd(seed, 0, r) >> 8) + 0.5) / 16777216.0;
            const double d = std::floor(2.5 * std::pow(u, -0.75)) - 1.0;
            return int(std::min<double>(d, std::min(MAX_ROW, s.cols)));
        }
    }
}

static int column(const Shape& s, std::uint32_t seed, int r, long long e) {
    const std::uint32_t h = drv::rnd(seed, 1, std::uint64_t(e));
    long long c;
    switch (s.kind) {
        case Kind::banded: c = (long long)r - BAND_HALF + (long long)(h % std::uint32_t(2 * BAND_HALF + 1)); break;
        case Kind::road: c = (long long)r - ROAD_HALF + (long long)(h % std::uint32_t(2 * ROAD_HALF + 1)); break;
        default: return int(h % std::uint32_t(s.cols));
    }
    return int(std::min<long long>(std::max<long long>(c, 0), s.cols - 1));
}

static const char* kind_name(Kind k) {
    switch (k) {
        case Kind::power_law: return "power_law";
        case Kind::banded: return "banded";
        case Kind::uniform: return "uniform";
        case Kind::road: return "road";
        case Kind::long_rows: return "long_rows";
        default: return "one";
    }
}
}  // namespace spmv_driver

int main(int argc, char** argv) {
    try {
        using namespace drv;
        using namespace spmv_driver;
        const Args a = parse(argc, argv);
        const Shape s = shape_for_case(a.size);

        // Values are multiples of 1/8 in [-1, 0.875], x is multiples of 1/16 in [-1, 1], rows have at most 65536 entries.
        // Every partial sum is a multiple of 2^-7 below 2^16, so float32 is exact in any order.
        std::vector<int> row_ptr(std::size_t(s.rows) + 1), length(s.rows);
#pragma omp parallel for
        for (int r = 0; r < s.rows; ++r) length[r] = row_length(s, a.seed, r);
        long long nnz = 0;
        int longest = 0;
        for (int r = 0; r < s.rows; ++r) { row_ptr[r] = int(nnz); nnz += length[r]; longest = std::max(longest, length[r]); }
        if (nnz > INT_MAX) throw std::runtime_error("nnz does not fit int32");
        row_ptr[s.rows] = int(nnz);
        std::vector<int> col(nnz);
        std::vector<float> val(nnz), x(s.cols);
#pragma omp parallel for schedule(dynamic, 4096)
        for (int r = 0; r < s.rows; ++r) {
            for (long long e = row_ptr[r]; e < row_ptr[r + 1]; ++e) {
                col[e] = column(s, a.seed, r, e);
                val[e] = float(int(rnd(a.seed, 2, e) % 16u) - 8) / 8.0f;
            }
            std::sort(col.begin() + row_ptr[r], col.begin() + row_ptr[r + 1]);  // sorted columns, duplicates allowed
        }
#pragma omp parallel for
        for (int j = 0; j < s.cols; ++j) x[j] = float(int(rnd(a.seed, 3, j) % 33u) - 16) / 16.0f;

        DeviceBuffer drp(row_ptr.size() * sizeof(int)), dcol(col.size() * sizeof(int)), dval(val.size() * sizeof(float)),
            dx(x.size() * sizeof(float)), dy(std::size_t(s.rows) * sizeof(float));
        const int* d_row_ptr = upload(drp, row_ptr);
        const int* d_col = upload(dcol, col);
        const float* d_val = upload(dval, val);
        const float* d_x = upload(dx, x);
        auto* d_y = static_cast<float*>(dy.data);
        cudaStream_t stream;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto launch = [&]() {
            launch_spmv(d_row_ptr, d_col, d_val, d_x, d_y, s.rows, s.cols, nnz, stream);
            check_cuda(cudaGetLastError());
        };

        if (a.mode == "check") {
            check_cuda(cudaMemset(d_y, 0xff, std::size_t(s.rows) * sizeof(float)));  // NaN-fill exposes unwritten rows
            check_cuda(cudaDeviceSynchronize());
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            const std::vector<float> y = download(d_y, s.rows);
            std::vector<float> reference(s.rows);
#pragma omp parallel for schedule(dynamic, 4096)
            for (int r = 0; r < s.rows; ++r) {
                double sum = 0.0;
                for (long long e = row_ptr[r]; e < row_ptr[r + 1]; ++e) sum += double(val[e]) * double(x[col[e]]);
                reference[r] = float(sum);
            }
            long long wrong = 0, first_wrong = -1;
            for (int r = 0; r < s.rows; ++r)
                if (!(y[r] == reference[r])) { if (first_wrong < 0) first_wrong = r; ++wrong; }
            const bool inputs_ok = download(d_row_ptr, row_ptr.size()) == row_ptr && download(d_col, col.size()) == col &&
                                   download(d_val, val.size()) == val && download(d_x, x.size()) == x;
            const bool correct = inputs_ok && wrong == 0;
            const auto picks = sample_positions(s.rows);
            std::cout << std::setprecision(9) << "{\"correct\":" << (correct ? "true" : "false") << ",\"pattern\":\""
                      << kind_name(s.kind) << "\",\"rows\":" << s.rows << ",\"cols\":" << s.cols << ",\"nnz\":" << nnz
                      << ",\"longest_row\":" << longest << ",\"inputs_unchanged\":" << (inputs_ok ? "true" : "false")
                      << ",\"wrong_rows\":" << wrong << ",\"first_wrong_row\":" << first_wrong;
            if (first_wrong >= 0) std::cout << ",\"first_wrong_value\":" << y[first_wrong] << ",\"first_wrong_expected\":" << reference[first_wrong];
            std::cout << ",\"outputs\":[";
            for (std::size_t i = 0; i < picks.size(); ++i) {
                const float v = y[picks[i]];
                std::cout << (i ? "," : "");
                if (std::isfinite(v)) std::cout << v; else std::cout << "null";
            }
            std::cout << "]}\n";
        } else if (a.mode == "profile") {
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            std::cout << "{\"profile_launches\":1}\n";
        } else {
            time_launches(launch, stream, a.warmups, a.samples);  // inputs are immutable and y is fully overwritten
        }
        check_cuda(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
