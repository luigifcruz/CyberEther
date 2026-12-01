#ifndef JETSTREAM_RUNTIME_CONTEXT_SAMURAI_HH
#define JETSTREAM_RUNTIME_CONTEXT_SAMURAI_HH

#include "jetstream/memory/tensor.hh"
#include "jetstream/runtime.hh"
#include "jetstream/runtime_context.hh"
#include "jetstream/samurai.hh"

#include <memory>
#include <string>
#include <vector>

namespace Jetstream {

struct JETSTREAM_API SamuraiRuntimeContext : Runtime::Context {
 public:
    SamuraiRuntimeContext();
    ~SamuraiRuntimeContext();

    void setTargetDevice(const DeviceType& targetDevice);
    DeviceType targetDevice() const;

    Result createKernel(const std::string& name,
                        const std::string& source,
                        const Samurai::SpecMap& specs = {});
    Result scheduleKernel(const std::string& name,
                          void* submitContext,
                          const Extent3D<U64>& grid,
                          const std::vector<const Tensor*>& buffers,
                          const void* scalars = nullptr,
                          U32 scalarBytes = 0);
    Result destroyKernel(const std::string& name);
    void resetDescriptorPools();

    virtual Result computeInitialize();
    virtual Result computeSubmit(void* submitContext);
    virtual Result computeDeinitialize();

 private:
    struct Impl;
    std::unique_ptr<Impl> pimpl;
};

}  // namespace Jetstream

#endif  // JETSTREAM_RUNTIME_CONTEXT_SAMURAI_HH
