#ifndef JETSTREAM_RUNTIME_CONTEXT_NATIVE_METAL_HH
#define JETSTREAM_RUNTIME_CONTEXT_NATIVE_METAL_HH

#include "jetstream/backend/devices/metal/base.hh"
#include "jetstream/memory/tensor.hh"
#include "jetstream/runtime.hh"
#include "jetstream/runtime_context.hh"
#include "jetstream/samurai.hh"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Jetstream {

struct JETSTREAM_API NativeMetalRuntimeContext : Runtime::Context {
 public:
    struct BufferBinding {
        MTL::Buffer* buffer = nullptr;
        U64 offset = 0;
        bool empty = false;
    };

    NativeMetalRuntimeContext();
    ~NativeMetalRuntimeContext();

    Result createKernelFromMsl(const std::string& name,
                               const std::string& msl,
                               const std::string& entryPoint,
                               const std::vector<Samurai::ParamLayout>& params,
                               const Extent3D<U32>& workgroupSize,
                               U32 pushConstantBytes,
                               bool usesSubgroupOps = false,
                               std::optional<U32> scalarBinding = std::nullopt);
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
                          MTL::CommandBuffer* const& commandBuffer,
                          const Extent3D<U64>& grid,
                          const std::vector<BufferBinding>& buffers,
                          const void* pushConstants = nullptr,
                          U32 pushConstantBytes = 0);
    Result destroyKernel(const std::string& name);

    static BufferBinding makeBufferBinding(const Tensor& tensor, bool ignoreOffset = false);

    virtual Result computeInitialize();
    virtual Result computeSubmit(MTL::CommandBuffer* const& commandBuffer);
    virtual Result submitPlan(MTL::CommandBuffer* const& commandBuffer);
    virtual Result computeDeinitialize();

 private:
    struct Impl;
    std::unique_ptr<Impl> pimpl;
};

}  // namespace Jetstream

#endif  // JETSTREAM_RUNTIME_CONTEXT_NATIVE_METAL_HH
