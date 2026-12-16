#ifndef JETSTREAM_RUNTIME_CONTEXT_NATIVE_VULKAN_HH
#define JETSTREAM_RUNTIME_CONTEXT_NATIVE_VULKAN_HH

#include "jetstream/memory/tensor.hh"
#include "jetstream/runtime.hh"
#include "jetstream/runtime_context.hh"
#include "jetstream/samurai.hh"

#include <vulkan/vulkan.h>
#include <string>
#include <vector>

namespace Jetstream {

struct JETSTREAM_API NativeVulkanRuntimeContext : Runtime::Context {
 public:
    struct BufferBinding {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceSize range = VK_WHOLE_SIZE;
        bool empty = false;
    };

    NativeVulkanRuntimeContext();
    ~NativeVulkanRuntimeContext();

    Result createKernelFromSpirv(const std::string& name,
                                 const std::vector<U32>& spirv,
                                 const std::string& entryPoint,
                                 const std::vector<Samurai::ParamLayout>& params,
                                 U32 pushConstantBytes);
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
                          const VkCommandBuffer& commandBuffer,
                          const Extent3D<U64>& grid,
                          const std::vector<BufferBinding>& buffers,
                          const void* pushConstants = nullptr,
                          U32 pushConstantBytes = 0);
    Result destroyKernel(const std::string& name);
    void resetDescriptorPools();

    static BufferBinding makeBufferBinding(const Tensor& tensor, bool ignoreOffset = false);

    virtual Result computeInitialize();
    virtual Result computeSubmit(const VkCommandBuffer& commandBuffer);
    virtual Result submitPlan(const VkCommandBuffer& commandBuffer);
    virtual Result computeDeinitialize();

 private:
    struct Impl;
    std::unique_ptr<Impl> pimpl;
};

}  // namespace Jetstream

#endif  // JETSTREAM_RUNTIME_CONTEXT_NATIVE_VULKAN_HH
