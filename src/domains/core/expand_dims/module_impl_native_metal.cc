#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_metal.hh>
#include <jetstream/scheduler_context.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct ExpandDimsImplNativeMetal : public ExpandDimsImpl,
                                   public NativeMetalRuntimeContext,
                                   public Scheduler::Context {
 public:
    Result computeSubmit(MTL::CommandBuffer* const&) override;
};

Result ExpandDimsImplNativeMetal::computeSubmit(MTL::CommandBuffer* const&) {
    return Result::SUCCESS;
}

JST_REGISTER_MODULE(ExpandDimsImplNativeMetal, DeviceType::Metal, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
