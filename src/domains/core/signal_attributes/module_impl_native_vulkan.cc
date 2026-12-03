#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_vulkan.hh>
#include <jetstream/scheduler_context.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct SignalAttributesImplNativeVulkan : public SignalAttributesImpl,
                                          public NativeVulkanRuntimeContext,
                                          public Scheduler::Context {
 public:
    Result computeSubmit(const VkCommandBuffer&) override;
};

Result SignalAttributesImplNativeVulkan::computeSubmit(const VkCommandBuffer&) {
    return Result::SUCCESS;
}

JST_REGISTER_MODULE(SignalAttributesImplNativeVulkan, DeviceType::Vulkan, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
