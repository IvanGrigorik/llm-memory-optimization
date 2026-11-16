// Immutable benchmark driver. Only kernel.cuh is editable by memopt.
// Decode GEMV with 4-bit weights: y[m][n] = sum_k x[m][k] * (q[n][k] - 8) * scale[n][k / 128], FP16 x, FP32 y.
#include "kernel.cuh"
#include <cuda_fp16.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

namespace gemv_driver {
constexpr int GROUP = 128;  // weights per scale along k
struct Shape { int m, n, k; };

// --size selects one workload from this fixed table.
static Shape shape_for_case(std::size_t size) {
    switch (size) {
        case 57344: return {4, 57344, 16384};  // canonical: 448 MiB of packed weights
        case 1: return {1, 1, 128};
        case 1000: return {3, 1000, 384};
        case 4096: return {16, 4096, 4096};
        case 28672: return {1, 28672, 8192};
        case 3001: return {2, 3001, 1024};
        default: throw std::runtime_error("W4A16 GEMV supports --size 1, 1000, 3001, 4096, 28672 or 57344");
    }
}
}  // namespace gemv_driver

int main(int argc, char** argv) {
    try {
        using namespace drv;
        using namespace gemv_driver;
        const Args a = parse(argc, argv);
        const Shape s = shape_for_case(a.size);
        const std::size_t nx = std::size_t(s.m) * s.k, nw = std::size_t(s.n) * (s.k / 8), ns = std::size_t(s.n) * (s.k / GROUP),
                          ny = std::size_t(s.m) * s.n;

        // x is multiples of 1/16 in [-1, 1]; weights are integers in [-8, 7] times a power-of-two scale in
        // {1, 1/2, 1/4, 1/8}. Every partial sum is a multiple of 2^-7 below 2^17, so float32 is exact in any order.
        std::vector<__half> x(nx), scales(ns);
        std::vector<unsigned int> qweight(nw);
#pragma omp parallel for
        for (long long i = 0; i < (long long)nx; ++i) x[i] = __float2half(float(int(rnd(a.seed, 0, i) % 33u) - 16) / 16.0f);
#pragma omp parallel for
        for (long long i = 0; i < (long long)nw; ++i) qweight[i] = rnd(a.seed, 1, i);
#pragma omp parallel for
        for (long long i = 0; i < (long long)ns; ++i) scales[i] = __float2half(std::ldexp(1.0f, -int(rnd(a.seed, 2, i) % 4u)));

        DeviceBuffer dx(nx * 2), dw(nw * 4), ds(ns * 2), dy(ny * 4);
        const __half* d_x = upload(dx, x);
        const unsigned int* d_w = upload(dw, qweight);
        const __half* d_s = upload(ds, scales);
        auto* d_y = static_cast<float*>(dy.data);
        cudaStream_t stream;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto launch = [&]() {
            launch_w4a16_gemv(d_x, d_w, d_s, d_y, s.m, s.n, s.k, stream);
            check_cuda(cudaGetLastError());
        };

        if (a.mode == "check") {
            check_cuda(cudaMemset(d_y, 0xff, ny * 4));  // NaN-fill exposes unwritten outputs
            check_cuda(cudaDeviceSynchronize());
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            const std::vector<float> y = download(d_y, ny);
            std::vector<float> xf(nx);
            for (std::size_t i = 0; i < nx; ++i) xf[i] = __half2float(x[i]);
            std::vector<double> reference(ny);
#pragma omp parallel
            {
                std::vector<double> w(s.k);
#pragma omp for schedule(static)
                for (int col = 0; col < s.n; ++col) {
                    for (int kk = 0; kk < s.k; ++kk) {
                        const unsigned int word = qweight[std::size_t(col) * (s.k / 8) + kk / 8];
                        const int q = int((word >> (4 * (kk % 8))) & 15u) - 8;
                        w[kk] = double(q) * double(__half2float(scales[std::size_t(col) * (s.k / GROUP) + kk / GROUP]));
                    }
                    for (int row = 0; row < s.m; ++row) {
                        double sum = 0.0;
                        const float* xr = &xf[std::size_t(row) * s.k];
                        for (int kk = 0; kk < s.k; ++kk) sum += double(xr[kk]) * w[kk];
                        reference[std::size_t(row) * s.n + col] = sum;
                    }
                }
            }
            long long wrong = 0, first_wrong = -1;
            for (std::size_t i = 0; i < ny; ++i)
                if (!(double(y[i]) == reference[i])) { if (first_wrong < 0) first_wrong = (long long)i; ++wrong; }
            auto same = [](const auto& device_copy, const auto& host) {
                return std::memcmp(device_copy.data(), host.data(), host.size() * sizeof(host[0])) == 0;
            };
            const bool inputs_ok = same(download(d_x, nx), x) && download(d_w, nw) == qweight && same(download(d_s, ns), scales);
            const bool correct = inputs_ok && wrong == 0;
            const auto picks = sample_positions(ny);
            std::cout << std::setprecision(9) << "{\"correct\":" << (correct ? "true" : "false") << ",\"m\":" << s.m
                      << ",\"n\":" << s.n << ",\"k\":" << s.k << ",\"inputs_unchanged\":" << (inputs_ok ? "true" : "false")
                      << ",\"wrong_outputs\":" << wrong << ",\"first_wrong_index\":" << first_wrong;
            if (first_wrong >= 0) std::cout << ",\"first_wrong_value\":" << y[first_wrong] << ",\"first_wrong_expected\":" << reference[first_wrong];
            std::cout << ",\"outputs\":[";
            for (std::size_t i = 0; i < picks.size(); ++i) {
                const float value = y[picks[i]];
                std::cout << (i ? "," : "");
                if (std::isfinite(value)) std::cout << value; else std::cout << "null";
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
