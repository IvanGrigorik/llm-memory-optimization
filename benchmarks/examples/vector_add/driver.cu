// Trusted driver: only kernel.cuh is editable by the optimizer.
#include "kernel.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct DeviceBuffer {
    float* data = nullptr;
    explicit DeviceBuffer(std::size_t bytes) { check_cuda(cudaMalloc(&data, bytes)); }
    ~DeviceBuffer() { if (data) cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
};

int main(int argc, char** argv) {
    try {
        std::string mode = "check";
        std::size_t n = 257;
        std::uint32_t seed = 0;
        int warmups = 10, samples = 20;
        for (int i = 1; i < argc; i += 2) {
            if (i + 1 >= argc) throw std::runtime_error("Arguments must be flag/value pairs");
            const std::string flag = argv[i], value = argv[i + 1];
            if (flag == "--mode") mode = value;
            else if (flag == "--size") n = std::stoull(value);
            else if (flag == "--seed") seed = static_cast<std::uint32_t>(std::stoull(value));
            else if (flag == "--warmups") warmups = std::stoi(value);
            else if (flag == "--samples") samples = std::stoi(value);
            else throw std::runtime_error("Unknown argument: " + flag);
        }
        if (n < 1 || n > 16777216 || warmups < 0 || samples < 1)
            throw std::runtime_error("Invalid size, warmups or samples");
        if (mode != "check" && mode != "time" && mode != "profile")
            throw std::runtime_error("Mode must be check, time or profile");

        std::vector<float> a(n), b(n), output(n), reference(n);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = static_cast<float>((i * 17 + seed) % 1009) / 1009.0f;
            b[i] = static_cast<float>((i * 31 + seed * 7u) % 997) / 997.0f;
            reference[i] = a[i] + b[i];
        }
        const auto bytes = n * sizeof(float);
        DeviceBuffer da(bytes), db(bytes), dout(bytes);
        check_cuda(cudaMemcpy(da.data, a.data(), bytes, cudaMemcpyHostToDevice));
        check_cuda(cudaMemcpy(db.data, b.data(), bytes, cudaMemcpyHostToDevice));
        check_cuda(cudaMemset(dout.data, 0, bytes));
        auto launch = [&]() {
            launch_vector_add(da.data, db.data, dout.data, n);
            check_cuda(cudaGetLastError());
        };

        if (mode == "check") {
            launch();
            check_cuda(cudaDeviceSynchronize());
            check_cuda(cudaMemcpy(output.data(), dout.data, bytes, cudaMemcpyDeviceToHost));
            bool correct = true;
            for (std::size_t i = 0; i < n; ++i)
                correct = correct && std::isfinite(output[i]) &&
                    std::fabs(output[i] - reference[i]) <= 1e-6f + 1e-5f * std::fabs(reference[i]);
            std::cout << "{\"correct\":" << (correct ? "true" : "false") << ",\"outputs\":[";
            std::cout << std::setprecision(9);
            for (std::size_t i = 0; i < n; ++i) {
                if (i) std::cout << ',';
                if (std::isfinite(output[i])) std::cout << output[i];
                else std::cout << "null";
            }
            std::cout << "]}\n";
        } else if (mode == "profile") {
            // Exactly one target launch: profiler selection never catches warmups.
            launch();
            check_cuda(cudaDeviceSynchronize());
            std::cout << "{\"profile_launches\":1}\n";
        } else {
            // Inputs are immutable and out is overwritten: no per-launch reset needed.
            for (int i = 0; i < warmups; ++i) launch();
            check_cuda(cudaDeviceSynchronize());
            cudaEvent_t start, stop;
            check_cuda(cudaEventCreate(&start));
            check_cuda(cudaEventCreate(&stop));
            std::vector<float> times;
            for (int i = 0; i < samples; ++i) {
                check_cuda(cudaEventRecord(start));
                launch();
                check_cuda(cudaEventRecord(stop));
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
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
