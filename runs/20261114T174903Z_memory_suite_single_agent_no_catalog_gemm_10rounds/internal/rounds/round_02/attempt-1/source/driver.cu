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

struct Shape { int m, n, k; };

// --size selects one shape from this fixed table.
static Shape shape_for_case(std::size_t size) {
    switch (size) {
        case 4096: return {4096, 4096, 4096};  // canonical
        case 1: return {1, 1, 1};
        case 65: return {17, 33, 65};
        case 4097: return {1031, 4097, 2049};
        case 1000: return {1000, 1000, 1000};
        case 300: return {130, 260, 300};
        default: throw std::runtime_error("GEMM supports --size 1, 65, 300, 1000, 4096 or 4097");
    }
}

static float uniform(std::uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
}

// Error allowed for an FP32-accumulated result: scales with sum_k |a||b|.
static bool close(float got, double want, double magnitude) {
    return std::isfinite(got) && std::fabs(double(got) - want) <= 1e-4 + 2e-5 * magnitude;
}

int main(int argc, char** argv) {
    try {
        std::string mode = "check";
        std::size_t size = 300;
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
        const std::size_t na = std::size_t(s.m) * s.k, nb = std::size_t(s.k) * s.n, nc = std::size_t(s.m) * s.n;
        std::vector<__half> a(na), b(nb);
        std::vector<float> af(na), bt(nb);  // exact float copies; B transposed for the CPU reference
        std::uint32_t state = seed ^ 0x9e3779b9u;
        if (state == 0) state = 1;
        for (std::size_t i = 0; i < na; ++i) {
            a[i] = __float2half(2.0f * uniform(state) - 1.0f);
            af[i] = __half2float(a[i]);
        }
        for (int r = 0; r < s.k; ++r)
            for (int c = 0; c < s.n; ++c) {
                const std::size_t i = std::size_t(r) * s.n + c;
                b[i] = __float2half(2.0f * uniform(state) - 1.0f);
                bt[std::size_t(c) * s.k + r] = __half2float(b[i]);
            }

        DeviceBuffer da(na * sizeof(__half)), db(nb * sizeof(__half)), dc(nc * sizeof(float));
        auto* A = static_cast<__half*>(da.data);
        auto* B = static_cast<__half*>(db.data);
        auto* C = static_cast<float*>(dc.data);
        check_cuda(cudaMemcpy(A, a.data(), na * sizeof(__half), cudaMemcpyHostToDevice));
        check_cuda(cudaMemcpy(B, b.data(), nb * sizeof(__half), cudaMemcpyHostToDevice));
        check_cuda(cudaMemset(C, 0xff, nc * sizeof(float)));  // NaN-fill exposes unwritten outputs
        cudaStream_t stream;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto launch = [&]() {
            launch_gemm(A, B, C, s.m, s.n, s.k, stream);
            check_cuda(cudaGetLastError());
        };

        if (mode == "check") {
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            std::vector<float> c(nc);
            std::vector<__half> a_after(na), b_after(nb);
            check_cuda(cudaMemcpy(c.data(), C, nc * sizeof(float), cudaMemcpyDeviceToHost));
            check_cuda(cudaMemcpy(a_after.data(), A, na * sizeof(__half), cudaMemcpyDeviceToHost));
            check_cuda(cudaMemcpy(b_after.data(), B, nb * sizeof(__half), cudaMemcpyDeviceToHost));
            bool correct = std::memcmp(a_after.data(), a.data(), na * sizeof(__half)) == 0 &&
                           std::memcmp(b_after.data(), b.data(), nb * sizeof(__half)) == 0;
            for (float value : c) correct = correct && std::isfinite(value);  // every output written
            std::size_t checked = 0, wrong = 0;
            double max_error = 0.0;
            auto verify = [&](int r, int col) {
                double sum = 0.0, magnitude = 0.0;
                const float* x = &af[std::size_t(r) * s.k];
                const float* y = &bt[std::size_t(col) * s.k];
                for (int k = 0; k < s.k; ++k) {
                    const double p = double(x[k]) * double(y[k]);
                    sum += p;
                    magnitude += std::fabs(p);
                }
                const float got = c[std::size_t(r) * s.n + col];
                ++checked;
                if (std::isfinite(got)) max_error = std::max(max_error, std::fabs(double(got) - sum));
                if (!close(got, sum, magnitude)) ++wrong;
            };
            if (double(s.m) * s.n * s.k <= 2.2e9) {
                for (int r = 0; r < s.m; ++r)
                    for (int col = 0; col < s.n; ++col) verify(r, col);
            } else {
                // Large shapes: the first and last rows and columns in full, plus 32768 random outputs.
                for (int col = 0; col < s.n; ++col) { verify(0, col); verify(s.m - 1, col); }
                for (int r = 0; r < s.m; ++r) { verify(r, 0); verify(r, s.n - 1); }
                std::uint32_t pick = seed * 2654435761u + 1u;
                for (int i = 0; i < 32768; ++i) {
                    pick ^= pick << 13; pick ^= pick >> 17; pick ^= pick << 5;
                    const int r = int(pick % unsigned(s.m));
                    pick ^= pick << 13; pick ^= pick >> 17; pick ^= pick << 5;
                    verify(r, int(pick % unsigned(s.n)));
                }
            }
            correct = correct && wrong == 0;
            const std::size_t reported = std::min<std::size_t>(nc, 2048);
            std::cout << std::scientific << std::setprecision(9) << "{\"correct\":" << (correct ? "true" : "false")
                      << ",\"m\":" << s.m << ",\"n\":" << s.n << ",\"k\":" << s.k
                      << ",\"checked_outputs\":" << checked << ",\"wrong_outputs\":" << wrong
                      << ",\"max_abs_error\":" << max_error << ",\"reported_output_cells\":" << reported << ",\"outputs\":[";
            for (std::size_t sample = 0; sample < reported; ++sample) {
                const auto index = reported == 1 ? 0 : sample * (nc - 1) / (reported - 1);
                if (sample) std::cout << ',';
                if (std::isfinite(c[index])) std::cout << c[index];
                else std::cout << "null";
            }
            std::cout << "]}\n";
        } else if (mode == "profile") {
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            std::cout << "{\"profile_launches\":1}\n";
        } else {
            // A and B are immutable and C is fully overwritten: no reset between launches.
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
