#include <jetstream/module_context.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_native_vulkan.hh>
#include <jetstream/scheduler_context.hh>

#include "module_impl.hh"

namespace Jetstream::Modules {

struct PermutationImplNativeVulkan : public PermutationImpl,
                                     public NativeVulkanRuntimeContext,
                                     public Scheduler::Context {
 public:
    Result computeSubmit(const VkCommandBuffer&) override;
};

Result PermutationImplNativeVulkan::computeSubmit(const VkCommandBuffer&) {
    return Result::SUCCESS;
}

JST_REGISTER_MODULE(PermutationImplNativeVulkan, DeviceType::Vulkan, RuntimeType::NATIVE, "generic");

}  // namespace Jetstream::Modules
