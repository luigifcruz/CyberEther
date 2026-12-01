#include <jetstream/backend/base.hh>
#include <jetstream/backend/devices/vulkan/base.hh>
#include <jetstream/backend/devices/vulkan/helpers.hh>
#include <jetstream/detail/runtime_impl.hh>
#include <jetstream/module.hh>
#include <jetstream/module_context.hh>
#include <jetstream/runtime_context_native_vulkan.hh>
#include <jetstream/runtime_context_samurai.hh>
#include <jetstream/scheduler_context.hh>

#include <chrono>
#include <mutex>

namespace Jetstream {

struct NativeVulkanRuntime : public Runtime::Impl {
 public:
    virtual ~NativeVulkanRuntime() {
        (void)destroy();
    }

    Result create(const Runtime::Modules& modules) override;
    Result destroy() override;

    Result compute(const std::vector<std::string>& modules,
                   std::unordered_set<std::string>& skippedModules,
                   std::unordered_set<std::string>& stalledModules,
                   std::unordered_set<std::string>& failedModules) override;

 private:
    static inline std::shared_ptr<NativeVulkanRuntimeContext> getRuntimeContext(const std::shared_ptr<Module>& module) {
        if (!module || !module->context()) {
            return nullptr;
        }
        return std::dynamic_pointer_cast<NativeVulkanRuntimeContext>(module->context()->runtime());
    }

    static inline std::shared_ptr<SamuraiRuntimeContext> getSamuraiContext(const std::shared_ptr<Module>& module) {
        if (!module || !module->context()) {
            return nullptr;
        }
        return std::dynamic_pointer_cast<SamuraiRuntimeContext>(module->context()->runtime());
    }

    static inline Result initializeModule(const std::shared_ptr<Module>& module) {
        if (auto samurai = getSamuraiContext(module)) {
            samurai->setTargetDevice(DeviceType::Vulkan);
            return samurai->computeInitialize();
        }
        auto ctx = getRuntimeContext(module);
        if (!ctx) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Module is missing NativeVulkanRuntimeContext.");
            return Result::ERROR;
        }
        return ctx->computeInitialize();
    }

    static inline Result submitModule(const std::shared_ptr<Module>& module,
                                      const VkCommandBuffer& cmd) {
        if (auto samurai = getSamuraiContext(module)) {
            return samurai->computeSubmit(static_cast<void*>(cmd));
        }
        auto ctx = getRuntimeContext(module);
        if (!ctx) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Module is missing NativeVulkanRuntimeContext.");
            return Result::ERROR;
        }
        return ctx->computeSubmit(cmd);
    }

    static inline Result deinitializeModule(const std::shared_ptr<Module>& module) {
        if (auto samurai = getSamuraiContext(module)) {
            return samurai->computeDeinitialize();
        }
        auto ctx = getRuntimeContext(module);
        if (!ctx) {
            return Result::SUCCESS;
        }
        return ctx->computeDeinitialize();
    }

    static VkResult waitForFenceHybrid(VkDevice device, VkFence fence) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(200);
        for (;;) {
            const VkResult status = vkGetFenceStatus(device, fence);
            if (status != VK_NOT_READY) {
                return status;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                break;
            }
        }
        return vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
    }

    void resetPendingTouchedContexts() {
        for (const auto& ctx : pendingTouchedContexts) {
            ctx->resetDescriptorPools();
        }
        pendingTouchedContexts.clear();
        for (const auto& samurai : pendingTouchedSamuraiContexts) {
            samurai->resetDescriptorPools();
        }
        pendingTouchedSamuraiContexts.clear();
    }

    Runtime::Modules modulesMap;
    std::vector<std::string> moduleNames;
    std::vector<std::shared_ptr<NativeVulkanRuntimeContext>> pendingTouchedContexts;
    std::vector<std::shared_ptr<SamuraiRuntimeContext>> pendingTouchedSamuraiContexts;

    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool submissionPending = false;
};

Result NativeVulkanRuntime::create(const Runtime::Modules& modules) {
    if (commandPool != VK_NULL_HANDLE || fence != VK_NULL_HANDLE) {
        JST_CHECK(destroy());
    }

    const auto& state = Backend::State<DeviceType::Vulkan>();
    if (!state->isAvailable()) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Vulkan backend is not available.");
        return Result::ERROR;
    }

    VkDevice vkDevice = state->getDevice();

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.queueFamilyIndex = state->getComputeQueueFamily();
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool createdPool = VK_NULL_HANDLE;
    if (vkCreateCommandPool(vkDevice, &poolInfo, nullptr, &createdPool) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to create command pool.");
        return Result::ERROR;
    }

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = createdPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    VkCommandBuffer allocatedCmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(vkDevice, &allocInfo, &allocatedCmd) != VK_SUCCESS) {
        vkDestroyCommandPool(vkDevice, createdPool, nullptr);
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to allocate command buffer.");
        return Result::ERROR;
    }

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence createdFence = VK_NULL_HANDLE;
    if (vkCreateFence(vkDevice, &fenceInfo, nullptr, &createdFence) != VK_SUCCESS) {
        vkDestroyCommandPool(vkDevice, createdPool, nullptr);
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to create fence.");
        return Result::ERROR;
    }

    commandPool = createdPool;
    commandBuffer = allocatedCmd;
    fence = createdFence;

    modulesMap.clear();
    moduleNames.clear();

    const auto cleanupModule = [&](const std::string& modName,
                                   const std::shared_ptr<Module>& module) {
        const auto res = deinitializeModule(module);
        if (res != Result::SUCCESS && res != Result::RELOAD) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to clean up module '{}' while creating runtime '{}'.",
                      modName, this->name);
        }
    };

    const auto cleanupRuntime = [&]() {
        const auto res = destroy();
        if (res != Result::SUCCESS && res != Result::RELOAD) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to clean up partially created runtime '{}'.",
                      this->name);
        }
    };

    for (const auto& [modName, module] : modules) {
        if (!module || module->device() != DeviceType::Vulkan ||
            module->runtime() != RuntimeType::NATIVE ||
            (!getRuntimeContext(module) && !getSamuraiContext(module))) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Module '{}' is incompatible with NativeVulkanRuntime.",
                      modName);
            cleanupRuntime();
            return Result::ERROR;
        }

        try {
            const auto res = initializeModule(module);
            if (res != Result::SUCCESS && res != Result::RELOAD) {
                cleanupModule(modName, module);
                cleanupRuntime();
                return res;
            }
        } catch (...) {
            cleanupModule(modName, module);
            cleanupRuntime();
            throw;
        }

        Module::Timing timing;
        timing.runtime = this->name;
        timing.device = GetDevicePrettyName(device);
        timing.backend = GetRuntimePrettyName(backend);
        module->timing(timing);

        modulesMap[modName] = module;
        moduleNames.push_back(modName);
    }

    return Result::SUCCESS;
}

Result NativeVulkanRuntime::destroy() {
    if (commandPool == VK_NULL_HANDLE && fence == VK_NULL_HANDLE &&
        moduleNames.empty() && !submissionPending) {
        return Result::SUCCESS;
    }

    const auto& state = Backend::State<DeviceType::Vulkan>();
    Result result = Result::SUCCESS;
    bool queueIdle = true;

    if (state->isAvailable() && (submissionPending || commandPool != VK_NULL_HANDLE || fence != VK_NULL_HANDLE)) {
        VkDevice device = state->getDevice();
        if (submissionPending && fence != VK_NULL_HANDLE) {
            const VkResult waitRes = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
            if (waitRes == VK_SUCCESS || waitRes == VK_ERROR_DEVICE_LOST) {
                submissionPending = false;
                if (waitRes == VK_ERROR_DEVICE_LOST) {
                    result = Result::ERROR;
                }
            } else {
                result = Result::ERROR;
            }
        }
        {
            std::lock_guard<std::mutex> queueLock(state->getQueueMutex());
            const VkResult idleRes = vkQueueWaitIdle(state->getComputeQueue());
            if (idleRes == VK_SUCCESS || idleRes == VK_ERROR_DEVICE_LOST) {
                submissionPending = false;
                queueIdle = true;
                if (idleRes == VK_ERROR_DEVICE_LOST) {
                    result = Result::ERROR;
                }
            } else {
                queueIdle = false;
                result = Result::ERROR;
            }
        }
    }

    if (queueIdle) {
        for (auto it = moduleNames.rbegin(); it != moduleNames.rend(); ++it) {
            const auto& modName = *it;
            const auto& module = modulesMap.at(modName);
            const auto deinitRes = deinitializeModule(module);
            if (result == Result::SUCCESS && deinitRes != Result::SUCCESS && deinitRes != Result::RELOAD) {
                result = deinitRes;
            }
        }

        if (state->isAvailable()) {
            VkDevice device = state->getDevice();
            if (fence != VK_NULL_HANDLE) {
                vkDestroyFence(device, fence, nullptr);
                fence = VK_NULL_HANDLE;
            }
            if (commandPool != VK_NULL_HANDLE) {
                vkDestroyCommandPool(device, commandPool, nullptr);
                commandPool = VK_NULL_HANDLE;
                commandBuffer = VK_NULL_HANDLE;
            }
        }

        modulesMap.clear();
        moduleNames.clear();
        pendingTouchedContexts.clear();
        pendingTouchedSamuraiContexts.clear();
    }

    return result;
}

Result NativeVulkanRuntime::compute(const std::vector<std::string>& modules,
                                    std::unordered_set<std::string>& skippedModules,
                                    std::unordered_set<std::string>& stalledModules,
                                    std::unordered_set<std::string>& failedModules) {
    if (commandBuffer == VK_NULL_HANDLE || fence == VK_NULL_HANDLE) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Runtime is not initialized.");
        return Result::ERROR;
    }

    const auto& state = Backend::State<DeviceType::Vulkan>();
    if (!state->isAvailable()) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Vulkan backend is not available.");
        return Result::ERROR;
    }

    VkDevice device = state->getDevice();
    VkQueue queue = state->getComputeQueue();

    if (submissionPending) {
        if (vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Previous compute submission is still pending.");
            return Result::ERROR;
        }
        submissionPending = false;
        resetPendingTouchedContexts();
    }

    if (vkResetCommandBuffer(commandBuffer, 0) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to reset command buffer.");
        return Result::ERROR;
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to begin command buffer.");
        return Result::ERROR;
    }

    const auto& targetNames = modules.empty() ? moduleNames : modules;
    std::vector<std::string> executedModules;

    const auto t0 = std::chrono::steady_clock::now();

    for (const auto& modName : targetNames) {
        if (!modulesMap.contains(modName)) {
            failedModules.insert(modName);
            JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Context for module '{}' not found.", modName);
            vkEndCommandBuffer(commandBuffer);
            resetPendingTouchedContexts();
            return Result::ERROR;
        }

        const auto& module = modulesMap.at(modName);

        if (skippedModules.contains(modName) || stalledModules.contains(modName)) {
            continue;
        }

        if (hasSkippedInputs(module, skippedModules, stalledModules)) {
            stalledModules.insert(modName);
            continue;
        }

        if (auto samurai = getSamuraiContext(module)) {
            pendingTouchedSamuraiContexts.push_back(std::move(samurai));
        } else if (auto ctx = getRuntimeContext(module)) {
            pendingTouchedContexts.push_back(std::move(ctx));
        }

        const auto res = submitModule(module, commandBuffer);
        if (res == Result::YIELD || res == Result::TIMEOUT) {
            stalledModules.insert(modName);
            continue;
        }

        if (res != Result::SUCCESS && res != Result::RELOAD && res != Result::SKIP) {
            failedModules.insert(modName);
            vkEndCommandBuffer(commandBuffer);
            resetPendingTouchedContexts();
            return res;
        }

        executedModules.push_back(modName);
        if (res == Result::SKIP) {
            skippedModules.insert(modName);
        }
    }

    // Ensure GPU compute and transfer writes are visible to subsequent host reads / transfers.
    VkMemoryBarrier hostBarrier{};
    hostBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    hostBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    hostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(commandBuffer,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0,
                         1, &hostBarrier,
                         0, nullptr,
                         0, nullptr);

    if (vkEndCommandBuffer(commandBuffer) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to end command buffer.");
        resetPendingTouchedContexts();
        return Result::ERROR;
    }

    if (vkResetFences(device, 1, &fence) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to reset fence.");
        resetPendingTouchedContexts();
        return Result::ERROR;
    }

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;

    VkResult submitRes = VK_SUCCESS;
    {
        std::lock_guard<std::mutex> queueLock(state->getQueueMutex());
        submitRes = vkQueueSubmit(queue, 1, &submitInfo, fence);
    }
    if (submitRes != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed to submit compute command buffer.");
        if (submitRes == VK_ERROR_DEVICE_LOST) {
            submissionPending = true;
        } else {
            resetPendingTouchedContexts();
        }
        return Result::ERROR;
    }
    submissionPending = true;

    if (waitForFenceHybrid(device, fence) != VK_SUCCESS) {
        JST_ERROR("[RUNTIME_IMPL_NATIVE_VULKAN] Failed while waiting for compute fence.");
        return Result::ERROR;
    }
    submissionPending = false;

    resetPendingTouchedContexts();

    const auto t1 = std::chrono::steady_clock::now();
    const F32 elapsedMs = std::chrono::duration<F32, std::milli>(t1 - t0).count();
    const F32 perModuleMs = executedModules.empty() ? 0.0f : (elapsedMs / static_cast<F32>(executedModules.size()));

    for (const auto& modName : executedModules) {
        modulesMap.at(modName)->recordCycle(perModuleMs, skippedModules.contains(modName));
    }

    return Result::SUCCESS;
}

std::shared_ptr<Runtime::Impl> NativeVulkanRuntimeFactory() {
    return std::make_shared<NativeVulkanRuntime>();
}

}  // namespace Jetstream
