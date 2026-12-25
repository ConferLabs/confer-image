#pragma once

#include <cuda_runtime.h>
#include <stdexcept>

namespace gbpe {

class DeviceError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;

    explicit DeviceError(cudaError_t error) : std::runtime_error(cudaGetErrorString(error)) {}
};

inline void check_cuda(cudaError_t result) {
    if (result != cudaSuccess)
        throw DeviceError(result);
}

} // namespace gbpe
