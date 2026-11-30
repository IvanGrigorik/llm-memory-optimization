// Immutable benchmark driver. Only kernel.cuh is editable by memopt.
// Shape-specific FP16 x FP16 -> FP32 GEMM: C[M,N] = A[M,K] * B[K,N], all row-major.
// Generated from benchmarks/memory/gemm_shapes/driver_template.cu; only the shape line differs per folder.
#include "kernel.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace driver_shape {
constexpr long long M = @M@, N = @N@, K = @K@;  // the only shape this benchmark runs
constexpr int SIZE = @SIZE@;                     // the --size value of every case
constexpr int TILE = 32;                         // reference kernel tile
static_assert(N % TILE == 0 && K % TILE == 0, "reference kernel needs N and K in multiples of 32");
}  // namespace driver_shape

static void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct DeviceBuffer {
    void* data = nullptr;
    explicit DeviceBuffer(std::size_t bytes) { check_cuda(cudaMalloc(&data, bytes)); }
    ~DeviceBuffer() { if (data) cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
};

// ---- Inputs: element i of a matrix is a pure function of (seed, matrix, i), so the CPU can
// recompute any element for spot checks. The distribution is chosen by seed % 4:
//   0: uniform [-1, 1]   1: uniform [0, 1] (no cancellation)   2: uniform [-64, 64]
//   3: sparse: 1 in 64 elements uniform [-8, 8], the rest exactly 0.
__host__ __device__ inline std::uint32_t mix(std::uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return static_cast<std::uint32_t>(x);
}

__host__ __device__ inline __half input_value(std::uint32_t seed, int matrix, std::uint64_t i) {
    const std::uint32_t h = mix((std::uint64_t(seed) << 32 | std::uint32_t(matrix) << 30) ^ (i * 0x9e3779b97f4a7c15ULL));
    const float u = static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
    float v;
    switch (seed % 4) {
        case 0: v = 2.0f * u - 1.0f; break;
        case 1: v = u; break;
        case 2: v = 128.0f * u - 64.0f; break;
        default: v = (h & 63u) == 0 ? 16.0f * u - 8.0f : 0.0f; break;
    }
    return __float2half(v);
}

__global__ void fill_inputs(__half* x, std::uint64_t n, std::uint32_t seed, int matrix) {
    for (std::uint64_t i = blockIdx.x * std::uint64_t(blockDim.x) + threadIdx.x; i < n; i += std::uint64_t(gridDim.x) * blockDim.x)
        x[i] = input_value(seed, matrix, i);
}

__global__ void count_changed(const __half* x, std::uint64_t n, std::uint32_t seed, int matrix, unsigned long long* changed) {
    unsigned long long local = 0;
    for (std::uint64_t i = blockIdx.x * std::uint64_t(blockDim.x) + threadIdx.x; i < n; i += std::uint64_t(gridDim.x) * blockDim.x)
        local += __half_as_ushort(x[i]) != __half_as_ushort(input_value(seed, matrix, i));
    if (local) atomicAdd(changed, local);
}

// Allowed error per output: s * (1e-4 + 2e-5 * sum_k |a*b|) with s = sqrt(K / 4096) for long sums,
// plus K * 2^-24 * |C|. The second term covers tensor-core FP32 accumulation, which does not round to
// nearest: with no cancellation (all-positive inputs) its error grows about 0.2 * K * 2^-24 * |C|.
__host__ __device__ inline double tolerance(double magnitude, double value) {
    const double s = driver_shape::K > 4096 ? sqrt(double(driver_shape::K) / 4096.0) : 1.0;
    return s * (1e-4 + 2e-5 * magnitude) + double(driver_shape::K) * 0x1p-24 * fabs(value);
}

struct Verdict {
    unsigned long long wrong;          // outputs outside tolerance or not finite
    unsigned long long max_error_bits; // max |C - reference| as double bits (nonnegative doubles order like integers)
    unsigned long long max_ratio_bits; // max |C - reference| / tolerance
    unsigned long long first_wrong;    // smallest wrong index, or ~0
};

// Reference: textbook 32x32 shared-memory tiling, one thread per output. Every product of two
// FP16 values is exact in FP32; each 32-term tile partial is summed in FP32 and the partials in
// double. The kernel compares its value with C in place, so no reference matrix is stored.
// Selected rows/columns (row_pick/col_pick >= 0) also save the reference for the CPU spot check.
__global__ void __launch_bounds__(1024) reference_check(const __half* __restrict__ A, const __half* __restrict__ B,
                                                        const float* __restrict__ C, const int* row_pick,
                                                        const int* col_pick, int picks, double* spot, Verdict* verdict) {
    using namespace driver_shape;
    __shared__ float As[TILE][TILE + 1];
    __shared__ float Bs[TILE][TILE + 1];
    const long long row = blockIdx.y * TILE + threadIdx.y, col = blockIdx.x * TILE + threadIdx.x;
    double sum = 0.0, magnitude = 0.0;
    for (long long k0 = 0; k0 < K; k0 += TILE) {
        As[threadIdx.y][threadIdx.x] = row < M ? __half2float(A[row * K + k0 + threadIdx.x]) : 0.0f;  // rows past M only load B
        Bs[threadIdx.y][threadIdx.x] = __half2float(B[(k0 + threadIdx.y) * N + col]);
        __syncthreads();
        float part = 0.0f, part_magnitude = 0.0f;
        for (int k = 0; k < TILE; ++k) {
            const float p = As[threadIdx.y][k] * Bs[k][threadIdx.x];
            part += p;
            part_magnitude += fabsf(p);
        }
        sum += part;
        magnitude += part_magnitude;
        __syncthreads();
    }
    if (row >= M) return;
    const long long index = row * N + col;
    const float got = C[index];
    const double error = fabs(double(got) - sum), allowed = tolerance(magnitude, sum);
    if (!isfinite(got) || !(error <= allowed)) {
        atomicAdd(&verdict->wrong, 1ULL);
        atomicMin(&verdict->first_wrong, static_cast<unsigned long long>(index));
    }
    if (isfinite(got)) {
        atomicMax(&verdict->max_error_bits, static_cast<unsigned long long>(__double_as_longlong(error)));
        atomicMax(&verdict->max_ratio_bits, static_cast<unsigned long long>(__double_as_longlong(error / allowed)));
    }
    const int r = row_pick[row], c = col_pick[col];
    if (r >= 0 && c >= 0) spot[r * picks + c] = sum;
}

__global__ void gather(const float* C, const unsigned long long* index, int count, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = C[index[i]];
}

static double from_bits(unsigned long long bits) {
    double value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

int main(int argc, char** argv) {
    using namespace driver_shape;
    try {
        std::string mode = "check";
        long long size = SIZE;
        std::uint32_t seed = 7;
        int warmups = 10, samples = 20;
        for (int i = 1; i < argc; i += 2) {
            if (i + 1 >= argc) throw std::runtime_error("Arguments must be flag/value pairs");
            const std::string flag = argv[i], value = argv[i + 1];
            if (flag == "--mode") mode = value;
            else if (flag == "--size") size = std::stoll(value);
            else if (flag == "--seed") seed = static_cast<std::uint32_t>(std::stoull(value));
            else if (flag == "--warmups") warmups = std::stoi(value);
            else if (flag == "--samples") samples = std::stoi(value);
            else throw std::runtime_error("Unknown argument: " + flag);
        }
        if (warmups < 0 || samples < 1) throw std::runtime_error("Invalid warmups or samples");
        if (mode != "check" && mode != "time" && mode != "profile")
            throw std::runtime_error("Mode must be check, time or profile");
        if (size != SIZE) throw std::runtime_error("This benchmark only supports --size " + std::to_string(SIZE));

        const std::uint64_t na = std::uint64_t(M) * K, nb = std::uint64_t(K) * N, nc = std::uint64_t(M) * N;
        DeviceBuffer da(na * sizeof(__half)), db(nb * sizeof(__half)), dc(nc * sizeof(float));
        auto* A = static_cast<__half*>(da.data);
        auto* B = static_cast<__half*>(db.data);
        auto* C = static_cast<float*>(dc.data);
        fill_inputs<<<4096, 256>>>(A, na, seed, 0);
        fill_inputs<<<4096, 256>>>(B, nb, seed, 1);
        check_cuda(cudaGetLastError());
        check_cuda(cudaDeviceSynchronize());
        cudaStream_t stream;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        auto launch = [&]() {
            launch_gemm(A, B, C, stream);
            check_cuda(cudaGetLastError());
        };

        if (mode == "check") {
            check_cuda(cudaMemset(C, 0xff, nc * sizeof(float)));  // NaN-fill exposes unwritten outputs
            check_cuda(cudaDeviceSynchronize());
            launch();
            check_cuda(cudaStreamSynchronize(stream));

            // Inputs unchanged.
            DeviceBuffer dchanged(2 * sizeof(unsigned long long));
            auto* changed = static_cast<unsigned long long*>(dchanged.data);
            check_cuda(cudaMemset(changed, 0, 2 * sizeof(unsigned long long)));
            count_changed<<<4096, 256>>>(A, na, seed, 0, changed);
            count_changed<<<4096, 256>>>(B, nb, seed, 1, changed + 1);
            check_cuda(cudaGetLastError());
            unsigned long long changed_host[2];
            check_cuda(cudaMemcpy(changed_host, changed, sizeof changed_host, cudaMemcpyDeviceToHost));

            // Spot-check positions: 32 rows x 32 columns, always including the first and last.
            constexpr int PICKS = 32;
            std::vector<int> row_pick(M, -1), col_pick(N, -1), rows, cols;
            std::uint32_t pick = seed * 2654435761u + 12345u;
            auto choose = [&](long long extent, std::vector<int>& marks, std::vector<int>& chosen) {
                auto take = [&](long long i) { if (marks[i] < 0) { marks[i] = int(chosen.size()); chosen.push_back(int(i)); } };
                take(0);
                take(extent - 1);
                while (chosen.size() < std::size_t(std::min<long long>(PICKS, extent))) {
                    pick ^= pick << 13; pick ^= pick >> 17; pick ^= pick << 5;
                    take(pick % std::uint64_t(extent));
                }
            };
            choose(M, row_pick, rows);
            choose(N, col_pick, cols);
            DeviceBuffer drow(M * sizeof(int)), dcol(N * sizeof(int)), dspot(PICKS * PICKS * sizeof(double)), dverdict(sizeof(Verdict));
            check_cuda(cudaMemcpy(drow.data, row_pick.data(), M * sizeof(int), cudaMemcpyHostToDevice));
            check_cuda(cudaMemcpy(dcol.data, col_pick.data(), N * sizeof(int), cudaMemcpyHostToDevice));
            // Under compute-sanitizer the full-output reference kernel is skipped: instrumenting it costs
            // minutes to hours, and it checks the driver, not the candidate. Every uninstrumented check
            // run still compares all outputs; sanitizer runs keep the CPU spot check and the input check.
            const bool sanitized = std::getenv("NV_SANITIZER_INJECTION_PORT_BASE") != nullptr;
            Verdict verdict{0, 0, 0, ~0ULL};
            std::vector<double> spot(PICKS * PICKS, 0.0);
            if (!sanitized) {
                check_cuda(cudaMemcpy(dverdict.data, &verdict, sizeof verdict, cudaMemcpyHostToDevice));
                reference_check<<<dim3(N / TILE, (M + TILE - 1) / TILE), dim3(TILE, TILE)>>>(
                    A, B, C, static_cast<int*>(drow.data), static_cast<int*>(dcol.data), PICKS,
                    static_cast<double*>(dspot.data), static_cast<Verdict*>(dverdict.data));
                check_cuda(cudaGetLastError());
                check_cuda(cudaDeviceSynchronize());
                check_cuda(cudaMemcpy(&verdict, dverdict.data, sizeof verdict, cudaMemcpyDeviceToHost));
                check_cuda(cudaMemcpy(spot.data(), dspot.data, spot.size() * sizeof(double), cudaMemcpyDeviceToHost));
            }

            // CPU spot check in double: verifies the GPU reference itself and the candidate at those outputs.
            std::size_t spot_wrong = 0;
            double reference_error = 0.0;
            std::vector<unsigned long long> spot_index;
            for (int r : rows) for (int c : cols) spot_index.push_back(std::uint64_t(r) * N + c);
            std::vector<float> spot_got(spot_index.size());
            {
                DeviceBuffer di(spot_index.size() * sizeof(unsigned long long)), dout(spot_index.size() * sizeof(float));
                check_cuda(cudaMemcpy(di.data, spot_index.data(), spot_index.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
                gather<<<int((spot_index.size() + 255) / 256), 256>>>(C, static_cast<unsigned long long*>(di.data), int(spot_index.size()), static_cast<float*>(dout.data));
                check_cuda(cudaGetLastError());
                check_cuda(cudaMemcpy(spot_got.data(), dout.data, spot_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            }
            std::vector<float> a_row(K), b_cols(cols.size() * K);  // B columns stored contiguously
            for (std::size_t ci = 0; ci < cols.size(); ++ci)
                for (long long k = 0; k < K; ++k) b_cols[ci * K + k] = __half2float(input_value(seed, 1, std::uint64_t(k) * N + cols[ci]));
            for (std::size_t ri = 0; ri < rows.size(); ++ri) {
                for (long long k = 0; k < K; ++k) a_row[k] = __half2float(input_value(seed, 0, std::uint64_t(rows[ri]) * K + k));
                for (std::size_t ci = 0; ci < cols.size(); ++ci) {
                    double sum = 0.0, magnitude = 0.0;
                    for (long long k = 0; k < K; ++k) {
                        const double p = double(a_row[k]) * double(b_cols[ci * K + k]);
                        sum += p;
                        magnitude += std::fabs(p);
                    }
                    const std::size_t at = ri * cols.size() + ci;
                    if (!sanitized) reference_error = std::max(reference_error, std::fabs(spot[row_pick[rows[ri]] * PICKS + col_pick[cols[ci]]] - sum) / (1e-12 + magnitude));
                    const float got = spot_got[at];
                    if (!std::isfinite(got) || !(std::fabs(double(got) - sum) <= tolerance(magnitude, sum))) ++spot_wrong;
                }
            }
            const bool reference_ok = reference_error <= 1e-5;  // GPU reference vs exact CPU sum, relative to sum|a*b|
            const bool correct = changed_host[0] == 0 && changed_host[1] == 0 && verdict.wrong == 0 && spot_wrong == 0 && reference_ok;

            // Bounded output sample for the controller's comparison with the original kernel.
            const std::size_t reported = 2048;
            std::vector<unsigned long long> sample_index(reported);
            for (std::size_t i = 0; i < reported; ++i) sample_index[i] = i * (nc - 1) / (reported - 1);
            std::vector<float> sample(reported);
            {
                DeviceBuffer di(reported * sizeof(unsigned long long)), dout(reported * sizeof(float));
                check_cuda(cudaMemcpy(di.data, sample_index.data(), reported * sizeof(unsigned long long), cudaMemcpyHostToDevice));
                gather<<<int((reported + 255) / 256), 256>>>(C, static_cast<unsigned long long*>(di.data), int(reported), static_cast<float*>(dout.data));
                check_cuda(cudaGetLastError());
                check_cuda(cudaMemcpy(sample.data(), dout.data, reported * sizeof(float), cudaMemcpyDeviceToHost));
            }
            std::cout << std::scientific << std::setprecision(9) << "{\"correct\":" << (correct ? "true" : "false")
                      << ",\"m\":" << M << ",\"n\":" << N << ",\"k\":" << K << ",\"distribution\":" << seed % 4
                      << ",\"inputs_changed\":" << changed_host[0] + changed_host[1]
                      << ",\"sanitizer_run\":" << (sanitized ? "true" : "false")
                      << ",\"checked_outputs\":" << (sanitized ? 0 : nc) << ",\"wrong_outputs\":" << verdict.wrong
                      << ",\"first_wrong_index\":" << (verdict.wrong ? (long long)verdict.first_wrong : -1LL)
                      << ",\"max_abs_error\":" << from_bits(verdict.max_error_bits)
                      << ",\"max_error_over_tolerance\":" << from_bits(verdict.max_ratio_bits)
                      << ",\"cpu_spot_outputs\":" << spot_index.size() << ",\"cpu_spot_wrong\":" << spot_wrong
                      << ",\"reference_vs_cpu_max_rel_error\":" << reference_error
                      << ",\"reported_output_cells\":" << reported << ",\"outputs\":[";
            // Samples are reported divided by the expected output scale (value range^2 * sqrt(K)), so one
            // manifest tolerance fits every input distribution.
            const double range = seed % 4 == 2 ? 64.0 : seed % 4 == 3 ? 8.0 : 1.0;
            const double scale = range * range * std::sqrt(double(K));
            for (std::size_t i = 0; i < reported; ++i) {
                if (i) std::cout << ',';
                if (std::isfinite(sample[i])) std::cout << sample[i] / scale;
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
