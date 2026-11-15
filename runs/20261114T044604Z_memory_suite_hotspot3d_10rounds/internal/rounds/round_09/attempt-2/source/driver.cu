// Immutable benchmark driver. Only kernel.cuh is editable by memopt.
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

struct Shape { int nx, ny, nz; };

// Rodinia's supplied run script uses 512 rows/columns and eight layers.
static Shape shape_for_case(std::size_t size) {
    if (size != 512)
        throw std::runtime_error("Hotspot3D supports only --size 512 (512x512x8)");
    return {512, 512, 8};
}

struct Coefficients { float sdc, ce, cw, cn, cs, ct, cb, cc; };

static Coefficients coefficients(std::uint32_t seed) {
    // Stable thermal coefficients exercise all seven neighbors. They obey the
    // same symmetry and center-coefficient relation as Rodinia's host wrapper.
    const float ce = 0.05f + 0.01f * (seed % 4u);
    const float cn = 0.06f + 0.01f * ((seed / 4u) % 3u);
    const float ct = 0.04f + 0.01f * ((seed / 12u) % 3u);
    return {0.01f + 0.005f * ((seed / 36u) % 4u), ce, ce, cn, cn, ct, ct,
            1.0f - (2.0f * ce + 2.0f * cn + 3.0f * ct)};
}

static float uniform(std::uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
}

// Independent CPU reference: explicit x/y/z indexing, clamped boundaries,
// and double-precision intermediate state. GPU source is never reused here.
static void cpu_step(const std::vector<float>& power, const std::vector<double>& input,
                     std::vector<double>& output, Shape shape, Coefficients a) {
    const int plane = shape.nx * shape.ny;
    for (int z = 0; z < shape.nz; ++z) {
        for (int y = 0; y < shape.ny; ++y) {
            for (int x = 0; x < shape.nx; ++x) {
                const int c = x + y * shape.nx + z * plane;
                const int west = x == 0 ? c : c - 1;
                const int east = x + 1 == shape.nx ? c : c + 1;
                const int north = y == 0 ? c : c - shape.nx;
                const int south = y + 1 == shape.ny ? c : c + shape.nx;
                const int bottom = z == 0 ? c : c - plane;
                const int top = z + 1 == shape.nz ? c : c + plane;
                output[c] = double(a.cc) * input[c] + double(a.cw) * input[west]
                    + double(a.ce) * input[east] + double(a.cs) * input[south]
                    + double(a.cn) * input[north] + double(a.cb) * input[bottom]
                    + double(a.ct) * input[top] + double(a.sdc) * power[c] + double(a.ct) * 80.0;
            }
        }
    }
}

int main(int argc, char** argv) {
    try {
        std::string mode = "check";
        std::size_t size = 512;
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
        if (mode != "check" && mode != "verify" && mode != "time" && mode != "profile")
            throw std::runtime_error("Mode must be check, verify, time or profile");
        const Shape shape = shape_for_case(size);
        const auto n = std::size_t(shape.nx) * shape.ny * shape.nz;
        const auto bytes = n * sizeof(float);
        const auto a = coefficients(seed);
        std::vector<float> power(n), initial(n);
        std::uint32_t random_state = seed ^ 0x9e3779b9u;
        if (random_state == 0) random_state = 1;
        for (std::size_t i = 0; i < n; ++i) {
            power[i] = 10.0f * uniform(random_state);
            initial[i] = 20.0f + 100.0f * uniform(random_state);
        }
        DeviceBuffer dp(bytes), dt(bytes), dout(bytes);
        check_cuda(cudaMemcpy(dp.data, power.data(), bytes, cudaMemcpyHostToDevice));
        check_cuda(cudaMemcpy(dt.data, initial.data(), bytes, cudaMemcpyHostToDevice));
        // NaN-fill exposes an incomplete output write during correctness checks.
        check_cuda(cudaMemset(dout.data, 0xff, bytes));
        auto launch = [&](float* input, float* output) {
            launch_hotspot3d(dp.data, input, output, a.sdc, shape.nx, shape.ny, shape.nz,
                             a.ce, a.cw, a.cn, a.cs, a.ct, a.cb, a.cc);
            check_cuda(cudaGetLastError());
        };

        if (mode == "check" || mode == "verify") {
            std::vector<float> output(n), scratch(n);
            std::vector<double> reference(initial.begin(), initial.end()), next(n);
            float* current = dt.data;
            float* destination = dout.data;
            bool correct = true;
            double max_error = 0.0;
            for (int step = 0; step < 5; ++step) {
                check_cuda(cudaMemset(destination, 0xff, bytes));
                launch(current, destination);
                check_cuda(cudaDeviceSynchronize());
                check_cuda(cudaMemcpy(output.data(), destination, bytes, cudaMemcpyDeviceToHost));
                cpu_step(power, reference, next, shape, a);
                for (std::size_t i = 0; i < n; ++i) {
                    const double error = std::fabs(double(output[i]) - next[i]);
                    correct = correct && std::isfinite(output[i]) && error <= 2e-5 + 2e-6 * std::fabs(next[i]);
                    if (std::isfinite(error)) max_error = std::max(max_error, error);
                }
                if (step == 0) {
                    check_cuda(cudaMemcpy(scratch.data(), current, bytes, cudaMemcpyDeviceToHost));
                    correct = correct && scratch == initial;
                }
                std::swap(current, destination);
                reference.swap(next);
            }
            check_cuda(cudaMemcpy(scratch.data(), dp.data, bytes, cudaMemcpyDeviceToHost));
            correct = correct && scratch == power;
            // Always encode outputs as JSON floats, including exact integers.
            std::cout << std::scientific << std::setprecision(9) << "{\"correct\":" << (correct ? "true" : "false")
                      << ",\"nx\":" << shape.nx << ",\"ny\":" << shape.ny << ",\"nz\":" << shape.nz
                      << ",\"timesteps_checked\":5,\"checked_cells_per_timestep\":" << n
                      << ",\"max_abs_error\":" << max_error;
            if (mode == "check") {
                // Every cell was independently checked above. Report a bounded,
                // deterministic sample for the controller's additional original-
                // versus-candidate comparison, avoiding multi-megabyte stdout.
                const std::size_t reported = std::min<std::size_t>(n, 2048);
                std::cout << ",\"reported_output_cells\":" << reported;
                std::cout << ",\"outputs\":[";
                for (std::size_t sample = 0; sample < reported; ++sample) {
                    const auto index = reported == 1 ? 0 : sample * (n - 1) / (reported - 1);
                    if (sample) std::cout << ',';
                    if (std::isfinite(output[index])) std::cout << output[index];
                    else std::cout << "null";
                }
                std::cout << ']';
            }
            std::cout << "}\n";
        } else if (mode == "profile") {
            launch(dt.data, dout.data);
            check_cuda(cudaDeviceSynchronize());
            std::cout << "{\"profile_launches\":1}\n";
        } else {
            // Single-step steady state: power/input are immutable; output is overwritten.
            for (int i = 0; i < warmups; ++i) launch(dt.data, dout.data);
            check_cuda(cudaDeviceSynchronize());
            cudaEvent_t start, stop;
            check_cuda(cudaEventCreate(&start));
            check_cuda(cudaEventCreate(&stop));
            std::vector<float> times;
            for (int i = 0; i < samples; ++i) {
                check_cuda(cudaEventRecord(start));
                launch(dt.data, dout.data);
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
