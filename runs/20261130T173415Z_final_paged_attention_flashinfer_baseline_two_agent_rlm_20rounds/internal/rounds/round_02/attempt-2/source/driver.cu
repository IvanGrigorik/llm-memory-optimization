// Immutable benchmark driver. Only kernel.cuh is editable by memopt.
// Decode attention over a paged KV cache: one query token per sequence, grouped-query heads, FP16 inputs, FP32 output.
#include "kernel.cuh"
#include <cuda_fp16.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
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

namespace pa_driver {
constexpr int PAGE = 16, DIM = 128;
struct Shape { int batch, q_heads, kv_heads, max_pages; std::vector<int> lens; };

// --size selects one workload from this fixed table. Random lengths depend on the seed.
static Shape shape_for_case(std::size_t size, std::uint32_t seed) {
    auto random_lens = [&](int batch, int max_len) {
        std::vector<int> lens(batch);
        for (int b = 0; b < batch; ++b) lens[b] = 1 + int(drv::rnd(seed, 10, b) % std::uint32_t(max_len));
        return lens;
    };
    switch (size) {
        case 64: return {64, 32, 8, 1024, random_lens(64, 16384)};  // canonical: ~2 GiB of K and V
        case 1: return {1, 1, 1, 1, {1}};
        case 3: return {3, 4, 4, 3, {17, 1, 33}};
        case 2: return {2, 16, 1, 1024, {16384, 5}};
        case 65536: return {1, 8, 2, 4096, {65536}};
        case 8: return {8, 8, 2, 128, random_lens(8, 2048)};
        default: throw std::runtime_error("Paged attention supports --size 1, 2, 3, 8, 64 or 65536");
    }
}
inline float uniform_pm1(std::uint32_t h) { return float(h >> 8) * (2.0f / 16777216.0f) - 1.0f; }
}  // namespace pa_driver

int main(int argc, char** argv) {
    try {
        using namespace drv;
        using namespace pa_driver;
        const Args a = parse(argc, argv);
        const Shape s = shape_for_case(a.size, a.seed);
        const int B = s.batch, HQ = s.q_heads, HKV = s.kv_heads, MP = s.max_pages;
        const float scale = 1.0f / std::sqrt(float(DIM));

        // Page pool: every sequence's pages plus B spare pages, shuffled, so logical order != physical order.
        int used = 0;
        for (int b = 0; b < B; ++b) used += (s.lens[b] + PAGE - 1) / PAGE;
        const int pool = used + B;
        std::vector<int> perm(pool);
        std::iota(perm.begin(), perm.end(), 0);
        for (int i = pool - 1; i > 0; --i) std::swap(perm[i], perm[rnd(a.seed, 11, i) % std::uint32_t(i + 1)]);
        std::vector<int> table(std::size_t(B) * MP, -1), valid(pool, 0);  // entries past a sequence's last page are -1
        for (int b = 0, next = 0; b < B; ++b)
            for (int p = 0; p * PAGE < s.lens[b]; ++p) {
                const int page = perm[next++];
                table[std::size_t(b) * MP + p] = page;
                valid[page] = std::min(PAGE, s.lens[b] - p * PAGE);
            }

        // q, K and V are uniform in [-1, 1]. Slots past a sequence's length (tail of its last page, spare pages)
        // hold K = 0 and V = 1000, so attending to them shifts the output far beyond the tolerance.
        const std::size_t nq = std::size_t(B) * HQ * DIM, nkv = std::size_t(pool) * PAGE * HKV * DIM;
        std::vector<__half> q(nq), k(nkv), v(nkv);
        std::vector<float> kf(nkv), vf(nkv), qf(nq);
#pragma omp parallel for
        for (long long i = 0; i < (long long)nq; ++i) { q[i] = __float2half(uniform_pm1(rnd(a.seed, 12, i))); qf[i] = __half2float(q[i]); }
#pragma omp parallel for
        for (long long i = 0; i < (long long)nkv; ++i) {
            const int page = int(i / (std::size_t(PAGE) * HKV * DIM)), slot = int(i / (std::size_t(HKV) * DIM) % PAGE);
            const bool live = slot < valid[page];
            k[i] = __float2half(live ? uniform_pm1(rnd(a.seed, 13, i)) : 0.0f);
            v[i] = __float2half(live ? uniform_pm1(rnd(a.seed, 14, i)) : 1000.0f);
            kf[i] = __half2float(k[i]);
            vf[i] = __half2float(v[i]);
        }

        DeviceBuffer dq(nq * 2), dk(nkv * 2), dv(nkv * 2), dt(table.size() * 4), dl(s.lens.size() * 4), dout(nq * 4);
        const __half* d_q = upload(dq, q);
        const __half* d_k = upload(dk, k);
        const __half* d_v = upload(dv, v);
        const int* d_table = upload(dt, table);
        const int* d_lens = upload(dl, s.lens);
        auto* d_out = static_cast<float*>(dout.data);
        cudaStream_t stream;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto launch = [&]() {
            launch_paged_attention(d_q, d_k, d_v, d_table, d_lens, d_out, B, HQ, HKV, MP, scale, stream);
            check_cuda(cudaGetLastError());
        };

        if (a.mode == "check") {
            check_cuda(cudaMemset(d_out, 0xff, nq * 4));  // NaN-fill exposes unwritten outputs
            check_cuda(cudaDeviceSynchronize());
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            const std::vector<float> out = download(d_out, nq);

            // Double-precision two-pass softmax reference.
            std::vector<double> reference(nq);
#pragma omp parallel for collapse(2) schedule(dynamic)
            for (int b = 0; b < B; ++b)
                for (int h = 0; h < HQ; ++h) {
                    const int kvh = h / (HQ / HKV), len = s.lens[b];
                    const float* qh = &qf[(std::size_t(b) * HQ + h) * DIM];
                    std::vector<double> score(len), acc(DIM, 0.0);
                    double m = -INFINITY, sum = 0.0;
                    auto base = [&](int t) {
                        const std::size_t page = std::size_t(table[std::size_t(b) * MP + t / PAGE]);
                        return ((page * PAGE + t % PAGE) * HKV + kvh) * DIM;
                    };
                    for (int t = 0; t < len; ++t) {
                        const float* kt = &kf[base(t)];
                        double dot = 0.0;
                        for (int d = 0; d < DIM; ++d) dot += double(qh[d]) * kt[d];
                        score[t] = dot * scale;
                        m = std::max(m, score[t]);
                    }
                    for (int t = 0; t < len; ++t) {
                        const double p = std::exp(score[t] - m);
                        const float* vt = &vf[base(t)];
                        sum += p;
                        for (int d = 0; d < DIM; ++d) acc[d] += p * vt[d];
                    }
                    for (int d = 0; d < DIM; ++d) reference[(std::size_t(b) * HQ + h) * DIM + d] = acc[d] / sum;
                }
            long long wrong = 0, first_wrong = -1;
            double max_error = 0.0;
            for (std::size_t i = 0; i < nq; ++i) {
                const double error = std::fabs(double(out[i]) - reference[i]);
                const bool ok = std::isfinite(out[i]) && error <= 3e-5 + 1e-3 * std::fabs(reference[i]);
                if (std::isfinite(out[i])) max_error = std::max(max_error, error);
                if (!ok) { if (first_wrong < 0) first_wrong = (long long)i; ++wrong; }
            }
            auto same = [](const auto& device_copy, const auto& host) {
                return device_copy.size() == host.size() && std::memcmp(device_copy.data(), host.data(), host.size() * sizeof(host[0])) == 0;
            };
            const bool inputs_ok = same(download(d_q, nq), q) && same(download(d_k, nkv), k) && same(download(d_v, nkv), v) &&
                                   download(d_table, table.size()) == table && download(d_lens, s.lens.size()) == s.lens;
            const bool correct = inputs_ok && wrong == 0;
            const auto picks = sample_positions(nq);
            std::cout << std::setprecision(9) << "{\"correct\":" << (correct ? "true" : "false") << ",\"batch\":" << B
                      << ",\"q_heads\":" << HQ << ",\"kv_heads\":" << HKV << ",\"tokens\":" << std::accumulate(s.lens.begin(), s.lens.end(), 0LL)
                      << ",\"inputs_unchanged\":" << (inputs_ok ? "true" : "false") << ",\"wrong_outputs\":" << wrong
                      << ",\"first_wrong_index\":" << first_wrong << ",\"max_abs_error\":" << max_error << ",\"outputs\":[";
            for (std::size_t i = 0; i < picks.size(); ++i) {
                const float value = out[picks[i]];
                std::cout << (i ? "," : "");
                if (std::isfinite(value)) std::cout << value; else std::cout << "null";
            }
            std::cout << "]}\n";
        } else if (a.mode == "profile") {
            launch();
            check_cuda(cudaStreamSynchronize(stream));
            std::cout << "{\"profile_launches\":1}\n";
        } else {
            time_launches(launch, stream, a.warmups, a.samples);  // inputs are immutable and out is fully overwritten
        }
        check_cuda(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
