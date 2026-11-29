// Immutable benchmark driver. Only kernel.cuh is editable by memopt.
// Device-wide inclusive prefix sum of uint32 values (wrapping modulo 2^32).
#include "kernel.cuh"
#include <omp.h>
#include <algorithm>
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

namespace scan_driver {
// --size is n. 268435456 is canonical (1 GiB in, 1 GiB out).
static long long n_for_case(std::size_t size) {
    switch (size) {
        case 268435456: case 1: case 1000: case 1048583: case 33554431: case 3000001: return (long long)size;
        default: throw std::runtime_error("Scan supports --size 1, 1000, 1048583, 3000001, 33554431 or 268435456");
    }
}
}  // namespace scan_driver

int main(int argc, char** argv) {
    try {
        using namespace drv;
        using namespace scan_driver;
        const Args a = parse(argc, argv);
        const long long n = n_for_case(a.size);
        // Full-range random values: almost every prefix wraps around 2^32 many times.
        std::vector<unsigned int> in(n);
#pragma omp parallel for
        for (long long i = 0; i < n; ++i) in[i] = rnd(a.seed, 0, i);

        DeviceBuffer din(n * 4), dout(n * 4);
        const unsigned int* d_in = upload(din, in);
        auto* d_out = static_cast<unsigned int*>(dout.data);
        cudaStream_t stream;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto launch = [&]() {
            launch_scan(d_in, d_out, n, stream);
            check_cuda(cudaGetLastError());
        };

        if (a.mode == "check") {
            check_cuda(cudaMemset(d_out, 0xab, n * 4));  // garbage-fill exposes unwritten outputs
            check_cuda(cudaDeviceSynchronize());
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            const std::vector<unsigned int> out = download(d_out, n);
            long long wrong = 0, first_wrong = -1;
            unsigned int prefix = 0, expected_first_wrong = 0;
            for (long long i = 0; i < n; ++i) {
                prefix += in[i];
                if (out[i] != prefix) {
                    if (first_wrong < 0) { first_wrong = i; expected_first_wrong = prefix; }
                    ++wrong;
                }
            }
            const bool inputs_ok = download(d_in, n) == in;
            const bool correct = inputs_ok && wrong == 0;
            const auto picks = sample_positions(n);
            std::cout << "{\"correct\":" << (correct ? "true" : "false") << ",\"n\":" << n
                      << ",\"inputs_unchanged\":" << (inputs_ok ? "true" : "false") << ",\"wrong_outputs\":" << wrong
                      << ",\"first_wrong_index\":" << first_wrong;
            if (first_wrong >= 0) std::cout << ",\"first_wrong_value\":" << out[first_wrong] << ",\"first_wrong_expected\":" << expected_first_wrong;
            std::cout << ",\"outputs\":[";
            for (std::size_t i = 0; i < picks.size(); ++i) std::cout << (i ? "," : "") << out[picks[i]];
            std::cout << "]}\n";
        } else if (a.mode == "profile") {
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            std::cout << "{\"profile_launches\":1}\n";
        } else {
            time_launches(launch, stream, a.warmups, a.samples);  // input is immutable and out is fully overwritten
        }
        check_cuda(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
