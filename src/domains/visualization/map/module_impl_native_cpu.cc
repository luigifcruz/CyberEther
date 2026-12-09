#include <jetstream/runtime_context_native_cpu.hh>
#include <jetstream/scheduler_context.hh>
#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct MapImplNativeCpu : public MapImpl,
                          public NativeCpuRuntimeContext,
                          public Scheduler::Context {
 public:
    Result presentInitialize() override;
    Result presentCapture() override;
    Result presentSubmit() override;
    Result computeSubmit() override;
};

Result MapImplNativeCpu::presentInitialize() {
    return createPresent();
}

Result MapImplNativeCpu::presentCapture() {
    return capture();
}

Result MapImplNativeCpu::presentSubmit() {
    return present();
}

Result MapImplNativeCpu::computeSubmit() {
    return Result::SUCCESS;
}

JST_REGISTER_MODULE(MapImplNativeCpu, DeviceType::CPU, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
