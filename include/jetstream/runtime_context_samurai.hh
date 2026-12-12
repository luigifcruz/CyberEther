#ifndef JETSTREAM_RUNTIME_CONTEXT_SAMURAI_HH
#define JETSTREAM_RUNTIME_CONTEXT_SAMURAI_HH

#include "jetstream/config.hh"
#include "jetstream/memory/tensor.hh"
#include "jetstream/samurai.hh"

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE
#include "jetstream/runtime_context_native_cuda.hh"
#endif

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
#include "jetstream/runtime_context_native_vulkan.hh"
#endif

#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE
#include "jetstream/runtime_context_native_metal.hh"
#endif

#include <memory>
#include <string>
#include <vector>

namespace Jetstream {

template<DeviceType D>
struct SamuraiRuntimeContext;

#ifdef JETSTREAM_BACKEND_CUDA_AVAILABLE

template<>
struct JETSTREAM_API SamuraiRuntimeContext<DeviceType::CUDA> : public NativeCudaRuntimeContext {
 public:
    using Handle = cudaStream_t;

    SamuraiRuntimeContext();
    ~SamuraiRuntimeContext();

    Result createKernel(const std::string& name,
                        const std::string& source,
                        const Samurai::SpecMap& specs = {});
    Result createKernel(const std::string& name,
                        const std::string& source,
                        const Samurai::SpecMap& specs,
                        Samurai::Artifact& artifact);
    Result createKernel(const std::string& name,
                        const std::string& source,
                        const Samurai::SpecMap& specs,
                        Samurai::Artifact& artifact,
                        Samurai::Diagnostic& diagnostic);
    Result scheduleKernel(const std::string& name,
                          const Handle& handle,
                          const Extent3D<U64>& grid,
                          const std::vector<const Tensor*>& buffers,
                          const void* scalars = nullptr,
                          U32 scalarBytes = 0);
    Result destroyKernel(const std::string& name);

    Extent3D<U64> maxGridSize() const;
    U64 copyAlignment() const;

 private:
    struct Impl;
    std::unique_ptr<Impl> pimpl;
};

#endif  // JETSTREAM_BACKEND_CUDA_AVAILABLE

#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE

template<>
struct JETSTREAM_API SamuraiRuntimeContext<DeviceType::Vulkan> : public NativeVulkanRuntimeContext {
 public:
    using Handle = VkCommandBuffer;

    SamuraiRuntimeContext();
    ~SamuraiRuntimeContext();

    Result createKernel(const std::string& name,
                        const std::string& source,
                        const Samurai::SpecMap& specs = {});
    Result createKernel(const std::string& name,
                        const std::string& source,
                        const Samurai::SpecMap& specs,
                        Samurai::Artifact& artifact);
    Result createKernel(const std::string& name,
                        const std::string& source,
                        const Samurai::SpecMap& specs,
                        Samurai::Artifact& artifact,
                        Samurai::Diagnostic& diagnostic);
    Result scheduleKernel(const std::string& name,
                          const Handle& handle,
                          const Extent3D<U64>& grid,
                          const std::vector<const Tensor*>& buffers,
                          const void* scalars = nullptr,
                          U32 scalarBytes = 0);
    Result destroyKernel(const std::string& name);

    Extent3D<U64> maxGridSize() const;
    U64 copyAlignment() const;

 private:
    struct Impl;
    std::unique_ptr<Impl> pimpl;
};

#endif  // JETSTREAM_BACKEND_VULKAN_AVAILABLE

#ifdef JETSTREAM_BACKEND_METAL_AVAILABLE

template<>
struct JETSTREAM_API SamuraiRuntimeContext<DeviceType::Metal> : public NativeMetalRuntimeContext {
 public:
    using Handle = MTL::CommandBuffer*;

    SamuraiRuntimeContext();
    ~SamuraiRuntimeContext();

    Result createKernel(const std::string& name,
                        const std::string& source,
                        const Samurai::SpecMap& specs = {});
    Result createKernel(const std::string& name,
                        const std::string& source,
                        const Samurai::SpecMap& specs,
                        Samurai::Artifact& artifact);
    Result createKernel(const std::string& name,
                        const std::string& source,
                        const Samurai::SpecMap& specs,
                        Samurai::Artifact& artifact,
                        Samurai::Diagnostic& diagnostic);
    Result scheduleKernel(const std::string& name,
                          const Handle& handle,
                          const Extent3D<U64>& grid,
                          const std::vector<const Tensor*>& buffers,
                          const void* scalars = nullptr,
                          U32 scalarBytes = 0);
    Result destroyKernel(const std::string& name);

    Extent3D<U64> maxGridSize() const;
    U64 copyAlignment() const;

 private:
    struct Impl;
    std::unique_ptr<Impl> pimpl;
};

#endif  // JETSTREAM_BACKEND_METAL_AVAILABLE

}  // namespace Jetstream

#endif  // JETSTREAM_RUNTIME_CONTEXT_SAMURAI_HH
