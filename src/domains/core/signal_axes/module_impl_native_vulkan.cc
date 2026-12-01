#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_vulkan.hh>
#include <jetstream/scheduler_context.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct SignalAxesImplNativeVulkan : public SignalAxesImpl,
                                    public NativeVulkanRuntimeContext,
                                    public Scheduler::Context {
 public:
    Result computeSubmit(const VkCommandBuffer&) override;
};

Result SignalAxesImplNativeVulkan::computeSubmit(const VkCommandBuffer&) {
    return Result::SUCCESS;
}

JST_REGISTER_MODULE(SignalAxesImplNativeVulkan, DeviceType::Vulkan, RuntimeType::NATIVE, "samurai");

}  // namespace Jetstream::Modules
