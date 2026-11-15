// Immutable C ABI bridge. The agent edits kernel.cuh only.
#include "kernel.cuh"
#include <cstdint>

extern "C" int memopt_rmsnorm(const void* input, void* output, int batch, int features,
                              long long inner, float eps, std::uint64_t stream) {
    try {
        launch_rmsnorm(static_cast<const float*>(input), static_cast<float*>(output),
                       batch, features, inner, eps, reinterpret_cast<cudaStream_t>(stream));
        return static_cast<int>(cudaGetLastError());
    } catch (...) {
        return static_cast<int>(cudaErrorUnknown);
    }
}
