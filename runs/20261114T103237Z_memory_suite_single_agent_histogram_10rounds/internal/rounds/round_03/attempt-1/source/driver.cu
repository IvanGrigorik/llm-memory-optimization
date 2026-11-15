// Immutable benchmark driver. Only kernel.cuh is editable by memopt.
#include "kernel.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct DeviceBuffer {
    void* data = nullptr;
    explicit DeviceBuffer(std::size_t bytes) { check_cuda(cudaMalloc(&data, bytes)); }
    ~DeviceBuffer() { if (data) cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
};

enum class Distribution { uniform, gaussian, constant };
struct Shape { long long n; int bins; Distribution distribution; };

// --size selects one workload from this fixed table.
static Shape shape_for_case(std::size_t size) {
    switch (size) {
        case 256: return {67108864, 256, Distribution::gaussian};  // canonical: 256 MiB of int32 input
        case 1: return {1, 1, Distribution::uniform};
        case 1000: return {1000, 7, Distribution::uniform};
        case 100003: return {100003, 256, Distribution::constant};
        case 65536: return {1000003, 65536, Distribution::uniform};
        case 4096: return {3000001, 4096, Distribution::gaussian};
        default: throw std::runtime_error("Histogram supports --size 1, 256, 1000, 4096, 65536 or 100003");
    }
}

static std::uint32_t next(std::uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static float uniform(std::uint32_t& state) {
    return (static_cast<float>(next(state) >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

int main(int argc, char** argv) {
    try {
        std::string mode = "check";
        std::size_t size = 4096;
        std::uint32_t seed = 7;
        int warmups = 10, samples = 20;
        for (int i = 1; i < argc; i += 2) {
            if (i + 1 >= argc) throw std::runtime_error("Arguments must be flag/value pairs");
            const std::string flag = argv[i], value = argv[i + 1];
            if (flag == "--mode") mode = value;
            else if (flag == "--size") size = std::stoull(value);
            else if (flag == "--seed") seed = static_cast<std::uint32_t>(std::stoull(value));
            else if (flag == "--warmups") warmups = std::stoi(value);
            else if (flag == "--samples") samples = std::stoi(value);
            else throw std::runtime_error("Unknown argument: " + flag);
        }
        if (warmups < 0 || samples < 1) throw std::runtime_error("Invalid warmups or samples");
        if (mode != "check" && mode != "time" && mode != "profile")
            throw std::runtime_error("Mode must be check, time or profile");
        const Shape s = shape_for_case(size);
        const std::size_t n = std::size_t(s.n);
        std::vector<int> data(n);
        std::uint32_t state = seed ^ 0x9e3779b9u;
        if (state == 0) state = 1;
        const int constant = int(seed % std::uint32_t(s.bins));
        for (std::size_t i = 0; i < n; ++i) {
            if (s.distribution == Distribution::uniform) {
                data[i] = int(next(state) % std::uint32_t(s.bins));
            } else if (s.distribution == Distribution::constant) {
                data[i] = constant;
            } else {
                // Box-Muller normal around the middle bin, standard deviation bins/16, clamped.
                const float u = uniform(state), v = uniform(state);
                const float z = std::sqrt(-2.0f * std::log(u)) * std::cos(6.2831853f * v);
                const int bin = int(std::floor(s.bins * 0.5f + z * s.bins / 16.0f));
                data[i] = std::min(std::max(bin, 0), s.bins - 1);
            }
        }
        std::vector<unsigned int> reference(s.bins, 0u);
        for (int value : data) ++reference[value];

        DeviceBuffer dd(n * sizeof(int)), dh(std::size_t(s.bins) * sizeof(unsigned int));
        auto* d_data = static_cast<int*>(dd.data);
        auto* d_hist = static_cast<unsigned int*>(dh.data);
        check_cuda(cudaMemcpy(d_data, data.data(), n * sizeof(int), cudaMemcpyHostToDevice));
        // Garbage-fill: the launch must clear the histogram itself.
        check_cuda(cudaMemset(d_hist, 0xab, std::size_t(s.bins) * sizeof(unsigned int)));
        cudaStream_t stream;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto launch = [&]() {
            launch_histogram(d_data, d_hist, s.n, s.bins, stream);
            check_cuda(cudaGetLastError());
        };

        if (mode == "check") {
            // Two launches: the second must not accumulate on top of the first.
            launch();
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            std::vector<unsigned int> hist(s.bins);
            std::vector<int> after(n);
            check_cuda(cudaMemcpy(hist.data(), d_hist, hist.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost));
            check_cuda(cudaMemcpy(after.data(), d_data, n * sizeof(int), cudaMemcpyDeviceToHost));
            bool correct = after == data;
            std::size_t wrong = 0;
            for (int bin = 0; bin < s.bins; ++bin) wrong += hist[bin] != reference[bin];
            correct = correct && wrong == 0;
            const std::size_t bins = std::size_t(s.bins), reported = std::min<std::size_t>(bins, 2048);
            std::cout << "{\"correct\":" << (correct ? "true" : "false") << ",\"n\":" << s.n << ",\"bins\":" << s.bins
                      << ",\"wrong_bins\":" << wrong << ",\"reported_bins\":" << reported << ",\"outputs\":[";
            for (std::size_t sample = 0; sample < reported; ++sample) {
                const auto index = reported == 1 ? 0 : sample * (bins - 1) / (reported - 1);
                if (sample) std::cout << ',';
                std::cout << hist[index];
            }
            std::cout << "]}\n";
        } else if (mode == "profile") {
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            std::cout << "{\"profile_launches\":1}\n";
        } else {
            // Input is immutable; each launch clears and recomputes the whole histogram.
            for (int i = 0; i < warmups; ++i) launch();
            check_cuda(cudaStreamSynchronize(stream));
            cudaEvent_t start, stop;
            check_cuda(cudaEventCreate(&start));
            check_cuda(cudaEventCreate(&stop));
            std::vector<float> times;
            for (int i = 0; i < samples; ++i) {
                check_cuda(cudaEventRecord(start, stream));
                launch();
                check_cuda(cudaEventRecord(stop, stream));
                check_cuda(cudaEventSynchronize(stop));
                float ms = 0;
                check_cuda(cudaEventElapsedTime(&ms, start, stop));
                times.push_back(ms);
            }
            check_cuda(cudaEventDestroy(start));
            check_cuda(cudaEventDestroy(stop));
            std::cout << "{\"samples_ms\":[" << std::setprecision(9);
            for (std::size_t i = 0; i < times.size(); ++i) {
                if (i) std::cout << ',';
                std::cout << times[i];
            }
            std::cout << "]}\n";
        }
        check_cuda(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
