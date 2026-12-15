#ifndef JETSTREAM_RUNTIME_CONTEXT_NATIVE_CUDA_HH
#define JETSTREAM_RUNTIME_CONTEXT_NATIVE_CUDA_HH

#include "jetstream/runtime.hh"
#include "jetstream/runtime_context.hh"
#include "jetstream/samurai.hh"

#include <cuda_runtime.h>
#include <unordered_map>
#include <vector>

namespace Jetstream {

struct NativeCudaRuntimeContext : Runtime::Context {
 public:
    NativeCudaRuntimeContext();
    ~NativeCudaRuntimeContext();

    Result createKernel(const std::string& name,
                        const std::string& source,
                        const std::unordered_map<std::string, std::string>& pieces = {},
                        const std::vector<std::string>& headers = {});
    Result createKernelFromPtx(const std::string& name,
                               const std::string& ptx,
                               const std::string& kernelName);
    Result createKernelFromSamurai(const std::string& name,
                                   const std::string& source,
                                   const Samurai::SpecMap& specs = {});
    Result createKernelFromSamurai(const std::string& name,
                                   const std::string& source,
                                   const Samurai::SpecMap& specs,
                                   Samurai::Artifact& artifact);
    Result createKernelFromSamurai(const std::string& name,
                                   const std::string& source,
                                   const Samurai::SpecMap& specs,
                                   Samurai::Artifact& artifact,
                                   Samurai::Diagnostic& diagnostic);
    Result scheduleKernel(const std::string& name,
                          const cudaStream_t& stream,
                          const Extent3D<U64>& grid,
                          const Extent3D<U64>& block,
                          void** arguments);
    Result destroyKernel(const std::string& name);

    virtual Result computeInitialize();
    virtual Result computeSubmit(const cudaStream_t& stream);
    virtual Result submitPlan(const cudaStream_t& stream);
    virtual Result computeDeinitialize();

 private:
    struct Impl;
    std::unique_ptr<Impl> pimpl;
};

}  // namespace Jetstream

#endif  // JETSTREAM_RUNTIME_CONTEXT_NATIVE_CUDA_HH
