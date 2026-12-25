#pragma once

#include "cuda_check.h"

namespace gbpe {

// CUDA writes the handle through an output parameter. Keep it owned even
// when a later allocation or graph operation fails during construction.
template <typename T, auto release> class CudaHandle {
  public:
    CudaHandle() = default;
    CudaHandle(const CudaHandle&) = delete;
    CudaHandle& operator=(const CudaHandle&) = delete;

    ~CudaHandle() {
        if (handle)
            release(handle);
    }

    T get() const { return handle; }

    T* out() {
        if (handle)
            throw std::logic_error("CUDA handle already initialized");

        return &handle;
    }

  private:
    T handle = nullptr;
};

using Stream = CudaHandle<cudaStream_t, cudaStreamDestroy>;
using Event = CudaHandle<cudaEvent_t, cudaEventDestroy>;
using Graph = CudaHandle<cudaGraph_t, cudaGraphDestroy>;

template <typename T> using PinnedBuffer = CudaHandle<T*, cudaFreeHost>;

class ExecutableGraph {
  public:
    template <typename Launch> void capture(cudaStream_t stream, Launch launch) {
        Graph graph;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try {
            launch();
            check_cuda(cudaGetLastError());
        } catch (...) {
            // End even an invalidated capture, preserving the original launch failure.
            cudaStreamEndCapture(stream, graph.out());
            throw;
        }

        check_cuda(cudaStreamEndCapture(stream, graph.out()));
        check_cuda(cudaGraphInstantiate(executable.out(), graph.get()));
    }

    void replay(cudaStream_t stream) const {
        check_cuda(cudaGraphLaunch(executable.get(), stream));
    }

  private:
    CudaHandle<cudaGraphExec_t, cudaGraphExecDestroy> executable;
};

// A side stream and its completion event live only until capture finishes.
class CaptureBranch {
  public:
    CaptureBranch() {
        check_cuda(cudaStreamCreateWithFlags(stream.out(), cudaStreamNonBlocking));
        check_cuda(cudaEventCreateWithFlags(done.out(), cudaEventDisableTiming));
    }

    cudaStream_t after(cudaEvent_t start) const {
        check_cuda(cudaStreamWaitEvent(stream.get(), start, 0));
        return stream.get();
    }

    void join(cudaStream_t main) const {
        check_cuda(cudaEventRecord(done.get(), stream.get()));
        check_cuda(cudaStreamWaitEvent(main, done.get(), 0));
    }

  private:
    Stream stream;
    Event done;
};

} // namespace gbpe
