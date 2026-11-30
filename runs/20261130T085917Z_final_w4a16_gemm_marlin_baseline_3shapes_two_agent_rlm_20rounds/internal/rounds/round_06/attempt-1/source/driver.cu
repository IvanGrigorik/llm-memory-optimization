// Immutable benchmark driver. Only kernel.cuh is editable by memopt.
// GEMM with 4-bit weights: y[m][n] = sum_k x[m][k] * (q[n][k] - 8) * scale[n][k / 128], FP16 x, FP16 y.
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
struct Args { std::string mode = "check"; std::size_t size = 0; std::uint32_t seed = 7; int warmups = 2, samples = 20; };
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
// Every launch (warmup or timed) starts with a cold L2: a buffer twice the L2 size is overwritten on the same
// stream first. Only the launch itself is inside the CUDA-event pair.
template <class F> void time_launches(F&& launch, cudaStream_t stream, int warmups, int samples) {
    int l2_bytes = 0;
    check_cuda(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0));
    const std::size_t flush_bytes = std::max<std::size_t>(2 * std::size_t(l2_bytes), 1 << 20);
    DeviceBuffer flush(flush_bytes);
    // Lines a kernel marked as persisting (L2 access-policy window) would survive the overwrite, so unmark them first.
    auto clear_l2 = [&]() {
        check_cuda(cudaStreamSynchronize(stream));
        check_cuda(cudaCtxResetPersistingL2Cache());
        check_cuda(cudaMemsetAsync(flush.data, 0, flush_bytes, stream));
    };
    for (int i = 0; i < warmups; ++i) { clear_l2(); launch(); }
    check_cuda(cudaStreamSynchronize(stream));
    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start));
    check_cuda(cudaEventCreate(&stop));
    std::cout << "{\"samples_ms\":[" << std::setprecision(9);
    for (int i = 0; i < samples; ++i) {
        clear_l2();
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

namespace gemm_driver {
constexpr int GROUP = 128;  // weights per scale along k
// An output passes if it equals the exact sum (computed in double) rounded once to FP16, or if
// |y - exact| <= L1_TOL * sum_k |x * w|.
// The second rule allows a few FP16 roundings of partial sums (for example when partial results of a split k loop
// are combined in FP16), but not FP16 accumulation along k.
constexpr double L1_TOL = 1.0 / 1024;
struct Shape { int m, n, k; };

// --size selects one workload from this fixed table.
static Shape shape_for_case(std::size_t size) {
    switch (size) {
        case 11001: return {1, 11008, 4096};
        case 11016: return {16, 11008, 4096};
        case 11064: return {64, 11008, 4096};
        case 1: return {1, 256, 128};
        case 3: return {3, 512, 256};
        case 16: return {16, 768, 1024};
        case 33: return {33, 1024, 512};
        case 64: return {64, 2048, 4096};
        default: throw std::runtime_error("W4A16 GEMM supports --size 1, 3, 16, 33, 64, 11001, 11016 or 11064");
    }
}
}  // namespace gemm_driver

int main(int argc, char** argv) {
    try {
        using namespace drv;
        using namespace gemm_driver;
        const Args a = parse(argc, argv);
        const Shape s = shape_for_case(a.size);
        const std::size_t nx = std::size_t(s.m) * s.k, nw = std::size_t(s.n) * (s.k / 8), ns = std::size_t(s.n) * (s.k / GROUP),
                          ny = std::size_t(s.m) * s.n;

        // Random FP16 values with a full mantissa: scales uniform in [1/128, 1/64), weights random 4-bit values, and
        // x uniform in [-1, 1) times a power of two chosen per row (1/16 to 8).
        // One k position (`hot`) holds a large activation, 4096 times the row's scale, and its weight is zero in
        // every column, so it adds exactly 0 to every output.
        // Floating-point kernels are unaffected by the row scales and the hot value. A kernel that turns activations
        // into fixed-point integers is not: a fixed scale overflows or underflows on the scaled rows, and a scale
        // taken from the row's largest value loses the ordinary values.
        auto unit = [](std::uint32_t r) { return float(r >> 8) * (1.0f / 16777216.0f); };  // [0, 1)
        const int hot = int(rnd(a.seed, 4, 0) % std::uint32_t(s.k));
        std::vector<__half> x(nx), scales(ns);
        std::vector<unsigned int> qweight(nw);
#pragma omp parallel for
        for (long long i = 0; i < (long long)nx; ++i) {
            const float row_scale = std::ldexp(1.0f, int(rnd(a.seed, 3, i / s.k) % 8u) - 4);
            const std::uint32_t r = rnd(a.seed, 0, i);
            const float value = int(i % s.k) == hot ? ((r & 1u) ? 4096.0f : -4096.0f) : 2.0f * unit(r) - 1.0f;
            x[i] = __float2half(value * row_scale);
        }
#pragma omp parallel for
        for (long long i = 0; i < (long long)nw; ++i) qweight[i] = rnd(a.seed, 1, i);
        for (int col = 0; col < s.n; ++col) {  // nibble value 8 is weight 0
            unsigned int& word = qweight[std::size_t(col) * (s.k / 8) + hot / 8];
            word = (word & ~(15u << (4 * (hot % 8)))) | (8u << (4 * (hot % 8)));
        }
#pragma omp parallel for
        for (long long i = 0; i < (long long)ns; ++i) scales[i] = __float2half((1.0f + unit(rnd(a.seed, 2, i))) / 128.0f);

        DeviceBuffer dx(nx * 2), dw(nw * 4), ds(ns * 2), dpw(nw * 4), dps(ns * 2), dy(ny * 2);
        const __half* d_x = upload(dx, x);
        const unsigned int* d_w = upload(dw, qweight);
        const __half* d_s = upload(ds, scales);
        auto* d_pw = static_cast<unsigned int*>(dpw.data);
        auto* d_ps = static_cast<__half*>(dps.data);
        auto* d_y = static_cast<__half*>(dy.data);
        cudaStream_t stream;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        // One untimed weight preparation per process; it sees only the weights and scales, never x.
        prepare_w4a16_weights(d_w, d_s, d_pw, d_ps, s.n, s.k, stream);
        check_cuda(cudaGetLastError());
        check_cuda(cudaStreamSynchronize(stream));
        auto launch = [&]() {
            launch_w4a16_gemm(d_x, d_pw, d_ps, d_y, s.m, s.n, s.k, stream);
            check_cuda(cudaGetLastError());
        };

        if (a.mode == "check") {
            check_cuda(cudaMemset(d_y, 0xff, ny * 2));  // NaN-fill exposes unwritten outputs
            check_cuda(cudaDeviceSynchronize());
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            const std::vector<__half> y = download(d_y, ny);
            std::vector<float> xf(nx);
            for (std::size_t i = 0; i < nx; ++i) xf[i] = __half2float(x[i]);
            std::vector<double> reference(ny), magnitude(ny);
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
                        double sum = 0.0, l1 = 0.0;
                        const float* xr = &xf[std::size_t(row) * s.k];
                        for (int kk = 0; kk < s.k; ++kk) {
                            sum += double(xr[kk]) * w[kk];
                            l1 += std::fabs(double(xr[kk]) * w[kk]);
                        }
                        reference[std::size_t(row) * s.n + col] = sum;
                        magnitude[std::size_t(row) * s.n + col] = l1;
                    }
                }
            }
            long long wrong = 0, first_wrong = -1;
            double max_error = 0.0;
            for (std::size_t i = 0; i < ny; ++i) {
                // The exact sum rounded once to FP16 always passes, whatever the tolerance.
                const double rounded = double(__half2float(__float2half_rn(float(reference[i]))));
                const double value = double(__half2float(y[i]));
                const double error = std::fabs(value - reference[i]);
                const bool ok = std::isfinite(value) &&
                                (value == rounded || error <= L1_TOL * magnitude[i]);
                if (std::isfinite(value)) max_error = std::max(max_error, error);
                if (!ok) { if (first_wrong < 0) first_wrong = (long long)i; ++wrong; }
            }
            auto same = [](const auto& device_copy, const auto& host) {
                return std::memcmp(device_copy.data(), host.data(), host.size() * sizeof(host[0])) == 0;
            };
            const bool inputs_ok = same(download(d_x, nx), x) && download(d_w, nw) == qweight && same(download(d_s, ns), scales);
            const bool correct = inputs_ok && wrong == 0;
            const auto picks = sample_positions(ny);
            std::cout << std::setprecision(9) << "{\"correct\":" << (correct ? "true" : "false") << ",\"m\":" << s.m
                      << ",\"n\":" << s.n << ",\"k\":" << s.k << ",\"inputs_unchanged\":" << (inputs_ok ? "true" : "false")
                      << ",\"wrong_outputs\":" << wrong << ",\"max_abs_error\":" << max_error
                      << ",\"first_wrong_index\":" << first_wrong;
            if (first_wrong >= 0) {
                // NaN (an unwritten output) and infinity are not valid JSON numbers; report them as strings.
                const float value = __half2float(y[first_wrong]);
                std::cout << ",\"first_wrong_value\":";
                if (std::isfinite(value)) std::cout << value;
                else std::cout << (std::isnan(value) ? "\"NaN (not written or invalid)\"" : "\"infinite\"");
                std::cout << ",\"first_wrong_expected\":" << reference[first_wrong];
            }
            std::cout << ",\"outputs\":[";
            for (std::size_t i = 0; i < picks.size(); ++i) {
                const float value = __half2float(y[picks[i]]);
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
