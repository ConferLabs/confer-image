#pragma once

#include "cuda_check.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace gbpe {

// A graph or vocabulary owns its allocations as a group. Kernels borrow raw
// addresses, which stay stable until the owner is destroyed, even on failure.
class DeviceBuffers {
    struct Release {
        void operator()(void* ptr) const noexcept { cudaFree(ptr); }
    };

    using Allocation = std::unique_ptr<void, Release>;
    std::vector<Allocation> storage;

  public:
    template <typename T> void allocate(T*& destination, size_t count) {
        if (count > SIZE_MAX / sizeof(T))
            throw std::length_error("Device buffer too large");

        T* pointer = nullptr;
        check_cuda(cudaMalloc(&pointer, count * sizeof(T)));
        storage.push_back(Allocation(pointer));
        destination = pointer;
    }

    template <typename T> void allocate_zeroed(T*& destination, size_t count) {
        allocate(destination, count);
        check_cuda(cudaMemset(destination, 0, count * sizeof(T)));
    }

    template <typename T> void upload(T*& destination, const std::vector<T>& source) {
        if (source.empty())
            return;

        allocate(destination, source.size());
        check_cuda(cudaMemcpy(destination, source.data(), source.size() * sizeof(T),
                              cudaMemcpyHostToDevice));
    }
};

} // namespace gbpe
