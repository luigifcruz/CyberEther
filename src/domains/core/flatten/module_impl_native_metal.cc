#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_metal.hh>
#include <jetstream/scheduler_context.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct FlattenImplNativeMetal : public FlattenImpl,
                                public NativeMetalRuntimeContext,
                                public Scheduler::Context {
 public:
    Result computeSubmit(MTL::CommandBuffer* const&) override;
};

Result FlattenImplNativeMetal::computeSubmit(MTL::CommandBuffer* const&) {
    return Result::SUCCESS;
}

JST_REGISTER_MODULE(FlattenImplNativeMetal, DeviceType::Metal, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
