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

struct Shape { int rows, cols; };

// --size selects one shape from this fixed table.
static Shape shape_for_case(std::size_t size) {
    switch (size) {
        case 8192: return {8192, 8192};   // canonical: 256 MiB in and out, above the 96 MiB L2
        case 1: return {1, 1};
        case 33: return {7, 33};
        case 4097: return {33, 4097};
        case 5000: return {3000, 5000};
        case 1003: return {1000, 1003};
        default: throw std::runtime_error("Transpose supports --size 1, 33, 1003, 4097, 5000 or 8192");
    }
}

static float uniform(std::uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
}

int main(int argc, char** argv) {
    try {
        std::string mode = "check";
        std::size_t size = 1003;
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
        const Shape shape = shape_for_case(size);
        const std::size_t n = std::size_t(shape.rows) * shape.cols, bytes = n * sizeof(float);
        std::vector<float> input(n);
        std::uint32_t state = seed ^ 0x9e3779b9u;
        if (state == 0) state = 1;
        for (auto& value : input) value = 200.0f * uniform(state) - 100.0f;

        DeviceBuffer din(bytes), dout(bytes);
        auto* in = static_cast<float*>(din.data);
        auto* out = static_cast<float*>(dout.data);
        check_cuda(cudaMemcpy(in, input.data(), bytes, cudaMemcpyHostToDevice));
        // NaN-fill exposes an incomplete output write.
        check_cuda(cudaMemset(out, 0xff, bytes));
        cudaStream_t stream;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto launch = [&]() {
            launch_transpose(in, out, shape.rows, shape.cols, stream);
            check_cuda(cudaGetLastError());
        };

        if (mode == "check") {
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            std::vector<float> output(n), after(n);
            check_cuda(cudaMemcpy(output.data(), out, bytes, cudaMemcpyDeviceToHost));
            check_cuda(cudaMemcpy(after.data(), in, bytes, cudaMemcpyDeviceToHost));
            // Exact: a transpose only moves bits. output is cols x rows.
            bool correct = std::memcmp(after.data(), input.data(), bytes) == 0;
            std::size_t wrong = 0;
            for (int r = 0; r < shape.rows; ++r)
                for (int c = 0; c < shape.cols; ++c) {
                    const float got = output[std::size_t(c) * shape.rows + r];
                    const float want = input[std::size_t(r) * shape.cols + c];
                    if (std::memcmp(&got, &want, sizeof(float)) != 0) ++wrong;
                }
            correct = correct && wrong == 0;
            const std::size_t reported = std::min<std::size_t>(n, 2048);
            std::cout << std::scientific << std::setprecision(9) << "{\"correct\":" << (correct ? "true" : "false")
                      << ",\"rows\":" << shape.rows << ",\"cols\":" << shape.cols
                      << ",\"wrong_elements\":" << wrong << ",\"reported_output_cells\":" << reported << ",\"outputs\":[";
            for (std::size_t sample = 0; sample < reported; ++sample) {
                const auto index = reported == 1 ? 0 : sample * (n - 1) / (reported - 1);
                if (sample) std::cout << ',';
                if (std::isfinite(output[index])) std::cout << output[index];
                else std::cout << "null";
            }
            std::cout << "]}\n";
        } else if (mode == "profile") {
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            std::cout << "{\"profile_launches\":1}\n";
        } else {
            // Input is immutable and output is fully overwritten: no reset between launches.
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
