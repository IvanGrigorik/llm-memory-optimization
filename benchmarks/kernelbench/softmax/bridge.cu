// Immutable C ABI bridge. The agent edits kernel.cuh only.
#include "kernel.cuh"
#include <cstdint>

extern "C" int memopt_softmax(const void* input, void* output, int rows, int cols,
                              std::uint64_t stream) {
    try {
        launch_softmax(static_cast<const float*>(input), static_cast<float*>(output),
                       rows, cols, reinterpret_cast<cudaStream_t>(stream));
        return static_cast<int>(cudaGetLastError());
    } catch (...) {
        return static_cast<int>(cudaErrorUnknown);
    }
}
