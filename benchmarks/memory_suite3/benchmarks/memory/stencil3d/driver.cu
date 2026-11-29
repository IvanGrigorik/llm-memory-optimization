// Immutable benchmark driver. Only kernel.cuh is editable by memopt.
// Multi-step 3D 7-point Jacobi stencil, float32: `steps` sweeps over an nx x ny x nz grid with fixed boundary cells.
// Each sweep streams the whole grid, so fusing sweeps (temporal blocking) can beat the one-sweep-per-pass DRAM bound.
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

namespace stencil_driver {
struct Shape { int nx, ny, nz, steps; };

// --size selects one workload from this fixed table.
static Shape shape_for_case(std::size_t size) {
    switch (size) {
        case 512: return {512, 512, 512, 8};        // canonical: 128M cells, 512 MiB per grid, 8 sweeps
        case 1: return {1, 1, 1, 3};                // a single (boundary) cell
        case 60: return {3, 4, 5, 2};               // one interior column
        case 4096: return {16, 16, 16, 0};          // zero sweeps: output is a copy of the input
        case 32768: return {64, 32, 16, 5};         // odd number of sweeps
        case 276705: return {129, 65, 33, 7};       // dimensions not multiples of 2, 4 or 32
        default: throw std::runtime_error("stencil3d supports --size 1, 60, 4096, 32768, 276705 or 512");
    }
}

// Double-precision reference sweep: boundary cells are copied, interior cells get 0.5*u + (sum of 6 neighbours)/12.
static void reference_sweep(const std::vector<double>& u, std::vector<double>& v, int nx, int ny, int nz) {
    const std::size_t sx = 1, sy = std::size_t(nx), sz = std::size_t(nx) * ny;
#pragma omp parallel for collapse(2) schedule(static)
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                const std::size_t p = i * sx + j * sy + k * sz;
                if (i == 0 || j == 0 || k == 0 || i == nx - 1 || j == ny - 1 || k == nz - 1) { v[p] = u[p]; continue; }
                v[p] = 0.5 * u[p] + (u[p - sx] + u[p + sx] + u[p - sy] + u[p + sy] + u[p - sz] + u[p + sz]) / 12.0;
            }
}
}  // namespace stencil_driver

int main(int argc, char** argv) {
    try {
        using namespace drv;
        using namespace stencil_driver;
        const Args a = parse(argc, argv);
        const Shape s = shape_for_case(a.size);
        const std::size_t n = std::size_t(s.nx) * s.ny * s.nz;

        // Input values are multiples of 1/1024 in [-1, 1]. Every sweep is an average, so values stay in [-1, 1].
        std::vector<float> in(n);
#pragma omp parallel for
        for (long long i = 0; i < (long long)n; ++i) in[i] = float(int(rnd(a.seed, 0, i) % 2049u) - 1024) / 1024.0f;

        DeviceBuffer din(n * sizeof(float)), dout(n * sizeof(float)), dscratch(n * sizeof(float));
        const float* d_in = upload(din, in);
        auto* d_out = static_cast<float*>(dout.data);
        auto* d_scratch = static_cast<float*>(dscratch.data);
        cudaStream_t stream;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto launch = [&]() {
            launch_stencil3d(d_in, d_out, d_scratch, s.nx, s.ny, s.nz, s.steps, stream);
            check_cuda(cudaGetLastError());
        };

        if (a.mode == "check") {
            check_cuda(cudaMemset(d_out, 0xff, n * sizeof(float)));      // NaN-fill exposes unwritten cells
            check_cuda(cudaMemset(d_scratch, 0xff, n * sizeof(float)));  // scratch content must not leak into results
            check_cuda(cudaDeviceSynchronize());
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            const std::vector<float> out = download(d_out, n);
            std::vector<double> u(in.begin(), in.end()), v(n);
            for (int t = 0; t < s.steps; ++t) { reference_sweep(u, v, s.nx, s.ny, s.nz); u.swap(v); }
            // float32 arithmetic in any order (and with FMA) stays within this bound of the double reference.
            const double atol = 1e-5, rtol = 1e-5;
            long long wrong = 0, first_wrong = -1;
            double max_err = 0;
            for (std::size_t p = 0; p < n; ++p) {
                const double err = std::fabs(double(out[p]) - u[p]);
                if (!(err <= atol + rtol * std::fabs(u[p]))) { if (first_wrong < 0) first_wrong = (long long)p; ++wrong; }
                if (std::isfinite(err)) max_err = std::max(max_err, err);
            }
            const bool inputs_ok = download(d_in, n) == in;
            const bool correct = inputs_ok && wrong == 0;
            const auto picks = sample_positions(n);
            std::cout << std::setprecision(9) << "{\"correct\":" << (correct ? "true" : "false") << ",\"nx\":" << s.nx
                      << ",\"ny\":" << s.ny << ",\"nz\":" << s.nz << ",\"steps\":" << s.steps
                      << ",\"inputs_unchanged\":" << (inputs_ok ? "true" : "false") << ",\"wrong_cells\":" << wrong
                      << ",\"max_abs_error\":" << max_err << ",\"first_wrong_cell\":" << first_wrong;
            if (first_wrong >= 0) std::cout << ",\"first_wrong_value\":" << out[first_wrong] << ",\"first_wrong_expected\":" << u[first_wrong];
            std::cout << ",\"outputs\":[";
            for (std::size_t i = 0; i < picks.size(); ++i) {
                const float val = out[picks[i]];
                std::cout << (i ? "," : "");
                if (std::isfinite(val)) std::cout << val; else std::cout << "null";
            }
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
