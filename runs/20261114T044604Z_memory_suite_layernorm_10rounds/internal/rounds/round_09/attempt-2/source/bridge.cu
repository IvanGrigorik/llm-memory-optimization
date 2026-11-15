// Immutable C ABI bridge. The agent edits kernel.cuh only.
#include "kernel.cuh"
#include <cstdint>

extern "C" int memopt_layernorm(const void* input, const void* weight, const void* bias, void* output,
                                int rows, long long cols, float eps, std::uint64_t stream) {
    try {
        launch_layernorm(static_cast<const float*>(input), static_cast<const float*>(weight),
                         static_cast<const float*>(bias), static_cast<float*>(output),
                         rows, cols, eps, reinterpret_cast<cudaStream_t>(stream));
        return static_cast<int>(cudaGetLastError());
    } catch (...) {
        return static_cast<int>(cudaErrorUnknown);
    }
}
