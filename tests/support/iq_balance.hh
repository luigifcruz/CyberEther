#ifndef JETSTREAM_TESTS_SUPPORT_IQ_BALANCE_HH
#define JETSTREAM_TESTS_SUPPORT_IQ_BALANCE_HH

#include <vector>

#include "jetstream/backend/base.hh"
#include "jetstream/registry.hh"

namespace TestSupport {

inline bool SupportsIqBalance(const auto& target) {
    if (target.device != Jetstream::DeviceType::Vulkan || target.provider != "samurai") {
        return true;
    }
#ifdef JETSTREAM_BACKEND_VULKAN_AVAILABLE
    constexpr Jetstream::U32 kThreadsPerBlock = 256;
    constexpr Jetstream::U32 kSharedBytes = 10 * 1024;
    const auto& vulkan = Jetstream::Backend::State<Jetstream::DeviceType::Vulkan>();
    const auto& limits = vulkan->getPhysicalDeviceProperties().limits;
    return vulkan->supportsShaderInt64() && vulkan->supportsShaderFloat64() &&
           limits.maxComputeWorkGroupInvocations >= kThreadsPerBlock &&
           limits.maxComputeWorkGroupSize[0] >= kThreadsPerBlock &&
           limits.maxComputeSharedMemorySize >= kSharedBytes;
#else
    return false;
#endif
}

inline std::vector<Jetstream::Registry::ModuleRegistration> ListUsableIqBalanceModules() {
    auto implementations = Jetstream::Registry::ListAvailableModules("iq_balance");
    std::erase_if(implementations, [](const auto& impl) { return !SupportsIqBalance(impl); });
    return implementations;
}

}  // namespace TestSupport

#endif  // JETSTREAM_TESTS_SUPPORT_IQ_BALANCE_HH
