// Immutable benchmark driver. Only kernel.cuh is editable by memopt.
// CSR sparse matrix x dense matrix: C = A * B, float32 (GNN-style neighbour aggregation).
// A is rows x cols in CSR with power-law row lengths; B is cols x n row-major; C is rows x n row-major.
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

namespace spmm_driver {
constexpr int MAX_ROW = 4096;  // longest row (highest degree); keeps every partial sum exact in float32
enum class Kind { power_law, one, uniform, long_rows };
struct Shape { int rows, cols, n; Kind kind; int max_uniform; };

// --size selects one workload from this fixed table.
static Shape shape_for_case(std::size_t size) {
    switch (size) {
        case 2097152: return {2097152, 2097152, 64, Kind::power_law, 0};  // canonical: ~16M nonzeros, B and C 512 MiB each
        case 1: return {1, 1, 1, Kind::one, 0};
        case 3: return {3, 100000, 7, Kind::long_rows, 0};
        case 1000: return {1000, 777, 64, Kind::uniform, 20};
        case 4096: return {4096, 4096, 129, Kind::uniform, 64};
        case 100003: return {100003, 100003, 32, Kind::power_law, 0};
        default: throw std::runtime_error("SpMM supports --size 1, 3, 1000, 4096, 100003 or 2097152");
    }
}

static int row_length(const Shape& s, std::uint32_t seed, int r) {
    switch (s.kind) {
        case Kind::one: return 1;
        case Kind::long_rows: { const int lengths[3] = {0, MAX_ROW, 5}; return lengths[r]; }
        case Kind::uniform: return int(drv::rnd(seed, 0, r) % std::uint32_t(s.max_uniform + 1));
        default: {
            // Pareto tail (graph degrees): mean ~8, a few rows at MAX_ROW.
            const double u = ((drv::rnd(seed, 0, r) >> 8) + 0.5) / 16777216.0;
            const double d = std::floor(2.5 * std::pow(u, -0.75)) - 1.0;
            return int(std::min<double>(d, std::min(MAX_ROW, s.cols)));
        }
    }
}
}  // namespace spmm_driver

int main(int argc, char** argv) {
    try {
        using namespace drv;
        using namespace spmm_driver;
        const Args a = parse(argc, argv);
        const Shape s = shape_for_case(a.size);
        const std::size_t c_elems = std::size_t(s.rows) * s.n, b_elems = std::size_t(s.cols) * s.n;

        // A values are multiples of 1/8 in [-1, 0.875], B values are multiples of 1/16 in [-1, 1], rows have at most
        // 4096 entries. Every partial sum is a multiple of 2^-7 below 2^12, so float32 is exact in any order.
        std::vector<int> row_ptr(std::size_t(s.rows) + 1), length(s.rows);
#pragma omp parallel for
        for (int r = 0; r < s.rows; ++r) length[r] = row_length(s, a.seed, r);
        long long nnz = 0;
        int longest = 0;
        for (int r = 0; r < s.rows; ++r) { row_ptr[r] = int(nnz); nnz += length[r]; longest = std::max(longest, length[r]); }
        if (nnz > INT_MAX) throw std::runtime_error("nnz does not fit int32");
        row_ptr[s.rows] = int(nnz);
        std::vector<int> col(nnz);
        std::vector<float> val(nnz), b(b_elems);
#pragma omp parallel for schedule(dynamic, 4096)
        for (int r = 0; r < s.rows; ++r) {
            for (long long e = row_ptr[r]; e < row_ptr[r + 1]; ++e) {
                col[e] = int(rnd(a.seed, 1, e) % std::uint32_t(s.cols));
                val[e] = float(int(rnd(a.seed, 2, e) % 16u) - 8) / 8.0f;
            }
            std::sort(col.begin() + row_ptr[r], col.begin() + row_ptr[r + 1]);  // sorted columns, duplicates allowed
        }
#pragma omp parallel for
        for (long long i = 0; i < (long long)b_elems; ++i) b[i] = float(int(rnd(a.seed, 3, i) % 33u) - 16) / 16.0f;

        DeviceBuffer drp(row_ptr.size() * sizeof(int)), dcol(col.size() * sizeof(int)), dval(val.size() * sizeof(float)),
            db(b_elems * sizeof(float)), dc(c_elems * sizeof(float));
        const int* d_row_ptr = upload(drp, row_ptr);
        const int* d_col = upload(dcol, col);
        const float* d_val = upload(dval, val);
        const float* d_b = upload(db, b);
        auto* d_c = static_cast<float*>(dc.data);
        cudaStream_t stream;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto launch = [&]() {
            launch_spmm(d_row_ptr, d_col, d_val, d_b, d_c, s.rows, s.cols, s.n, nnz, stream);
            check_cuda(cudaGetLastError());
        };

        if (a.mode == "check") {
            check_cuda(cudaMemset(d_c, 0xff, c_elems * sizeof(float)));  // NaN-fill exposes unwritten outputs
            check_cuda(cudaDeviceSynchronize());
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            const std::vector<float> c = download(d_c, c_elems);
            long long wrong = 0, first_wrong = -1;
            float first_value = 0, first_expected = 0;
#pragma omp parallel
            {
                std::vector<double> acc(s.n);
                long long local_wrong = 0, local_first = -1;
                float lv = 0, le = 0;
#pragma omp for schedule(dynamic, 1024)
                for (int r = 0; r < s.rows; ++r) {
                    std::fill(acc.begin(), acc.end(), 0.0);
                    for (long long e = row_ptr[r]; e < row_ptr[r + 1]; ++e) {
                        const double v = val[e];
                        const float* brow = &b[std::size_t(col[e]) * s.n];
                        for (int j = 0; j < s.n; ++j) acc[j] += v * double(brow[j]);
                    }
                    for (int j = 0; j < s.n; ++j) {
                        const std::size_t idx = std::size_t(r) * s.n + j;
                        if (!(c[idx] == float(acc[j]))) {
                            if (local_first < 0 || (long long)idx < local_first) { local_first = idx; lv = c[idx]; le = float(acc[j]); }
                            ++local_wrong;
                        }
                    }
                }
#pragma omp critical
                {
                    wrong += local_wrong;
                    if (local_first >= 0 && (first_wrong < 0 || local_first < first_wrong)) { first_wrong = local_first; first_value = lv; first_expected = le; }
                }
            }
            const bool inputs_ok = download(d_row_ptr, row_ptr.size()) == row_ptr && download(d_col, col.size()) == col &&
                                   download(d_val, val.size()) == val && download(d_b, b_elems) == b;
            const bool correct = inputs_ok && wrong == 0;
            const auto picks = sample_positions(c_elems);
            std::cout << std::setprecision(9) << "{\"correct\":" << (correct ? "true" : "false") << ",\"rows\":" << s.rows
                      << ",\"cols\":" << s.cols << ",\"n\":" << s.n << ",\"nnz\":" << nnz << ",\"longest_row\":" << longest
                      << ",\"inputs_unchanged\":" << (inputs_ok ? "true" : "false") << ",\"wrong_outputs\":" << wrong
                      << ",\"first_wrong_index\":" << first_wrong;
            if (first_wrong >= 0) std::cout << ",\"first_wrong_value\":" << first_value << ",\"first_wrong_expected\":" << first_expected;
            std::cout << ",\"outputs\":[";
            for (std::size_t i = 0; i < picks.size(); ++i) {
                const float v = c[picks[i]];
                std::cout << (i ? "," : "");
                if (std::isfinite(v)) std::cout << v; else std::cout << "null";
            }
            std::cout << "]}\n";
        } else if (a.mode == "profile") {
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            std::cout << "{\"profile_launches\":1}\n";
        } else {
            time_launches(launch, stream, a.warmups, a.samples);  // inputs are immutable and C is fully overwritten
        }
        check_cuda(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
